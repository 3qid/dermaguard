import copy
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from dermaguard.config import ROOT, load_config, resolve_path
from dermaguard.deep import (
    LesionDataset,
    build_model,
    build_transforms,
    compute_class_weights,
    evaluate,
    freeze_features,
    get_device,
    label_mappings,
    load_checkpoint,
    model_size_mb,
    peak_memory_gb,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    trainable_parameters,
    unfreeze_last_blocks,
)
from dermaguard.deep import load_stage4_config


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def next_run_dir(base, prefix):
    base.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        candidate = base / f"{prefix}_run{number:02d}"
        if not candidate.exists():
            return candidate
        number += 1


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(value) + "\n")


def metrics_text(metrics):
    keys = [
        "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1", "melanoma_recall",
    ]
    return {key: f"{float(metrics[key]):.4f}" for key in keys}


def markdown_table(rows):
    frame = pd.DataFrame(rows)
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def is_better(candidate, best):
    if best is None:
        return True
    return (
        candidate["macro_f1"], candidate["melanoma_recall"], candidate["balanced_accuracy"]
    ) > (
        best["macro_f1"], best["melanoma_recall"], best["balanced_accuracy"]
    )


def load_stage3_baselines(path):
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    header = None
    columns = []
    for line in lines:
        if line.startswith("| model | accuracy |"):
            header = line
            columns = [cell.strip() for cell in line.strip("|").split("|")]
            break
    if header is None:
        return []
    rows = []
    for line in lines:
        if line.startswith("| 0 majority-class") or line.startswith("| A SIFT BoVW"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            row = {"model": cells[0]}
            for name, value in zip(columns[1:], cells[1:]):
                try:
                    row[name] = float(value)
                except ValueError:
                    row[name] = value
            rows.append(row)
    return rows


def main():
    project = load_config()
    stage4 = load_stage4_config()
    seed = int(project["project"]["seed"])
    set_seed(seed)
    device = get_device()
    amp = bool(stage4["training"]["amp"] and device.type == "cuda")
    batch_size = int(
        stage4["training"]["gpu_batch_size"] if device.type == "cuda" else stage4["training"]["cpu_batch_size"]
    )
    num_workers = int(stage4["training"]["num_workers"])
    image_size = int(stage4["model"]["image_size"])
    num_classes = len(project["project"]["class_order"])
    if int(stage4["model"]["num_classes"]) != num_classes:
        raise ValueError("Configured class count does not match label map")

    splits_dir = resolve_path(project, "splits")
    image_dir = resolve_path(project, "raw_images")
    train_manifest = pd.read_csv(splits_dir / "train.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    validation_manifest = pd.read_csv(splits_dir / "validation.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    if set(train_manifest["split"]) != {"train"} or set(validation_manifest["split"]) != {"validation"}:
        raise ValueError("Unexpected split names in training or validation manifest")

    label_to_index, index_to_label = label_mappings(project)
    checkpoints_base = ROOT / stage4["paths"]["checkpoints"]
    run_dir = next_run_dir(checkpoints_base, f"b0_s{seed}_{image_size}")
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history_path = run_dir / "history.json"
    log_path = run_dir / "train_log.jsonl"

    from torchvision.models import EfficientNet_B0_Weights
    weights_url = EfficientNet_B0_Weights.DEFAULT.url
    weights_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights_url).name
    weights_cached_before = weights_path.exists()

    started_overall = time.perf_counter()
    model = build_model(num_classes, weights=stage4["model"]["pretrained"]).to(device)
    weights_cached_after = weights_path.exists()
    if not weights_cached_after:
        raise RuntimeError("Pretrained weights were not found after model construction")

    train_transform = build_transforms(stage4, train=True)
    validation_transform = build_transforms(stage4, train=False)
    train_dataset = LesionDataset(train_manifest, image_dir, label_to_index, train_transform)
    validation_dataset = LesionDataset(validation_manifest, image_dir, label_to_index, validation_transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=device.type == "cuda", generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    y_train_indices = [label_to_index[label] for label in train_manifest["label"]]
    class_weights, class_counts = compute_class_weights(y_train_indices, num_classes)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    scaler = torch.amp.GradScaler(device=device.type, enabled=amp)
    history = []
    best_metrics = None
    best_epoch = None
    best_phase = None
    total_epochs = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def run_phase(phase_name, epochs, learning_rate, early_stop):
        nonlocal best_metrics, best_epoch, best_phase, total_epochs
        optimizer = torch.optim.AdamW(
            trainable_parameters(model), lr=float(learning_rate),
            weight_decay=float(stage4["training"]["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(epochs))
        patience_counter = 0
        for epoch_in_phase in range(1, int(epochs) + 1):
            epoch_started = time.perf_counter()
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, amp,
                float(stage4["training"]["gradient_clip"]),
            )
            metrics, _, _, _ = evaluate(
                model, validation_loader, criterion, device, index_to_label, amp
            )
            scheduler.step()
            elapsed = time.perf_counter() - epoch_started
            total_epochs += 1
            record = {
                "phase": phase_name,
                "epoch_in_phase": epoch_in_phase,
                "global_epoch": total_epochs,
                "train_loss": train_loss,
                "validation": metrics,
                "seconds": elapsed,
                "peak_gpu_memory_gb": peak_memory_gb(),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            append_jsonl(log_path, record)
            print(
                f"{phase_name} epoch {epoch_in_phase}/{epochs} "
                f"loss={train_loss:.4f} val_macro_f1={metrics['macro_f1']:.4f} "
                f"val_mel_recall={metrics['melanoma_recall']:.4f} "
                f"val_bal_acc={metrics['balanced_accuracy']:.4f} "
                f"gpu_gb={record['peak_gpu_memory_gb']:.2f}", flush=True,
            )
            if is_better(metrics, best_metrics):
                best_metrics = copy.deepcopy(metrics)
                best_epoch = total_epochs
                best_phase = phase_name
                save_checkpoint(
                    best_path, model, optimizer, scheduler, scaler,
                    {
                        "num_classes": num_classes,
                        "class_order": project["project"]["class_order"],
                        "label_map": project["project"]["label_map"],
                        "epoch": total_epochs,
                        "phase": phase_name,
                        "metrics": metrics,
                        "seed": seed,
                        "image_size": image_size,
                        "architecture": stage4["model"]["architecture"],
                        "pretrained": stage4["model"]["pretrained"],
                    },
                )
                patience_counter = 0
            elif early_stop:
                patience_counter += 1
                if patience_counter >= int(stage4["training"]["early_stopping_patience"]):
                    print(f"early stopping {phase_name} after {epoch_in_phase} epochs", flush=True)
                    break

    freeze_features(model)
    run_phase(
        "classifier_head",
        stage4["training"]["phase1_epochs"],
        stage4["training"]["phase1_lr"],
        False,
    )
    unfreeze_last_blocks(model, stage4["training"]["unfreeze_last_blocks"])
    run_phase(
        "last_blocks_finetune",
        stage4["training"]["phase2_epochs"],
        stage4["training"]["phase2_lr"],
        True,
    )
    save_checkpoint(
        last_path, model, None, None, None,
        {
            "num_classes": num_classes,
            "class_order": project["project"]["class_order"],
            "label_map": project["project"]["label_map"],
            "epoch": total_epochs,
            "seed": seed,
            "image_size": image_size,
            "architecture": stage4["model"]["architecture"],
            "pretrained": stage4["model"]["pretrained"],
        },
    )

    reloaded_model, reloaded_checkpoint = load_checkpoint(best_path, device)
    reloaded_metrics, _, _, _ = evaluate(
        reloaded_model, validation_loader, criterion, device, index_to_label, amp
    )
    reloaded_agrees = abs(reloaded_metrics["macro_f1"] - best_metrics["macro_f1"]) < 1e-6
    total_seconds = time.perf_counter() - started_overall

    run_config = {
        "seed": seed,
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp": amp,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "project_config": project["project"],
        "stage4": stage4,
        "train_manifest": str((splits_dir / "train.csv").relative_to(ROOT)).replace("\\", "/"),
        "validation_manifest": str((splits_dir / "validation.csv").relative_to(ROOT)).replace("\\", "/"),
        "train_manifest_sha256": sha256_file(splits_dir / "train.csv"),
        "validation_manifest_sha256": sha256_file(splits_dir / "validation.csv"),
        "weights_url": weights_url,
        "weights_cached_before": weights_cached_before,
        "weights_cached_after": weights_cached_after,
        "test_manifest_loaded": False,
    }
    summary = {
        "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "best_checkpoint": str(best_path.relative_to(ROOT)).replace("\\", "/"),
        "best_epoch": best_epoch,
        "best_phase": best_phase,
        "selection_metric": stage4["training"]["selection_metric"],
        "best_validation_metrics": best_metrics,
        "reloaded_checkpoint_metrics": reloaded_metrics,
        "reloaded_checkpoint_agrees": reloaded_agrees,
        "epochs_completed": total_epochs,
        "train_seconds": total_seconds,
        "peak_gpu_memory_gb": peak_memory_gb(),
        "model_size_mb": model_size_mb(model),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "class_counts_train": {index_to_label[index]: int(value) for index, value in enumerate(class_counts)},
        "class_weights": {index_to_label[index]: float(value) for index, value in enumerate(class_weights.cpu())},
        "device": device.type,
        "amp": amp,
        "batch_size": batch_size,
        "weights_cached_before": weights_cached_before,
    }
    write_json(run_dir / "config.json", run_config)
    write_json(history_path, {"history": history, "summary": summary})
    write_json(
        ROOT / "reports" / "stage4_results.json",
        {"summary": summary, "history": history},
    )

    baselines = load_stage3_baselines(ROOT / "reports" / "stage3_baselines.md")
    comparison_rows = []
    for row in baselines:
        comparison_rows.append({
            "model": row["model"],
            "accuracy": f"{float(row['accuracy']):.4f}",
            "balanced_accuracy": f"{float(row['balanced_accuracy']):.4f}",
            "macro_f1": f"{float(row['macro_f1']):.4f}",
            "melanoma_recall": f"{float(row['melanoma_recall']):.4f}",
        })
    comparison_rows.append({
        "model": "EfficientNet-B0 best checkpoint",
        "accuracy": f"{best_metrics['accuracy']:.4f}",
        "balanced_accuracy": f"{best_metrics['balanced_accuracy']:.4f}",
        "macro_f1": f"{best_metrics['macro_f1']:.4f}",
        "melanoma_recall": f"{best_metrics['melanoma_recall']:.4f}",
    })

    confusion_array = np.asarray(best_metrics["confusion_matrix"])
    best_confusion = pd.DataFrame(
        confusion_array,
        index=[f"true {name}" for name in project["project"]["class_order"]],
        columns=[f"pred {name}" for name in project["project"]["class_order"]],
    ).reset_index().rename(columns={"index": "actual"})

    per_class_rows = []
    for index, name in enumerate(project["project"]["class_order"]):
        row = confusion_array[index]
        support = int(row.sum())
        predicted = int(confusion_array[:, index].sum())
        true_positive = int(row[index])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class_rows.append({
            "class": name, "precision": f"{precision:.4f}", "recall": f"{recall:.4f}",
            "f1": f"{f1:.4f}", "support": support,
        })

    report_lines = [
        "# Stage 4: EfficientNet-B0 transfer learning",
        "",
        "Status: MEASURED. Only train and validation manifests were loaded. The test set was not loaded, evaluated, or used for model selection.",
        "",
        "## Commands used",
        "",
        "```powershell",
        "python -m scripts.stage4_train",
        "python -m pytest -q",
        "```",
        "",
        "## Run setup",
        "",
        f"- Run directory: `{summary['run_dir']}`; config: `{summary['run_dir']}/config.json`; history: `{summary['run_dir']}/history.json`; per-epoch log: `{summary['run_dir']}/train_log.jsonl`.",
        f"- Device: `{device.type}`" + (f" ({summary['gpu_name']})" if device.type == "cuda" else "") + f"; AMP: `{amp}`; batch size: `{batch_size}`; workers: `{num_workers}`; seed: `{seed}`.",
        f"- Image size: `{image_size}x{image_size}`; architecture: EfficientNet-B0 with a `{num_classes}`-class head.",
        f"- ImageNet weights: `{weights_url}`; cached before run: `{weights_cached_before}`; available after run: `{weights_cached_after}`. This is a pretrained model download, not dataset download.",
        f"- Training time: `{total_seconds:.2f}s`; completed epochs: `{total_epochs}`; peak GPU memory: `{summary['peak_gpu_memory_gb']:.2f} GB`; model size: `{summary['model_size_mb']:.2f} MB`; parameters: `{summary['parameter_count']}`.",
        "- Preprocessing: resize to 224x224, convert to tensor, normalize with ImageNet mean/std, identically for train and validation.",
        "- Training-only augmentation: horizontal flip p=0.5, vertical flip p=0.5, rotation ±10 degrees with gray fill, mild color jitter (brightness/contrast/saturation 0.1, hue 0.02). No test-time augmentation.",
        f"- Class imbalance: CrossEntropyLoss with inverse-frequency weights from the training split only (class_weighting: `{stage4['training']['class_weighting']}`).",
        "- Phase 1: frozen ImageNet feature extractor, classifier head trained with AdamW lr=0.001.",
        f"- Phase 2: unfrozen last `{stage4['training']['unfreeze_last_blocks']}` feature blocks with lower lr=0.0001; CosineAnnealingLR scheduler; early stopping patience `{stage4['training']['early_stopping_patience']}`.",
        f"- Best checkpoint selected on validation macro-F1, with melanoma recall then balanced accuracy as tie-breakers: `{summary['selection_metric']}`.",
        f"- Best epoch: `{best_epoch}` in phase `{best_phase}`; checkpoint: `{summary['best_checkpoint']}`.",
        "",
        "Class weights computed from training counts:",
        "",
        markdown_table([
            {"class": name, "train_images": summary["class_counts_train"][name], "weight": f"{summary['class_weights'][name]:.4f}"}
            for name in project["project"]["class_order"]
        ]),
        "",
        "## MEASURED validation metrics for the best checkpoint",
        "",
        markdown_table([{"model": "EfficientNet-B0 best", **metrics_text(best_metrics)}]),
        "",
        f"Reloaded checkpoint check: macro-F1 `{reloaded_metrics['macro_f1']:.4f}`; agrees with saved best metrics: `{reloaded_agrees}`.",
        "",
        "Per-class metrics:",
        "",
        markdown_table(per_class_rows),
        "",
        "Confusion matrix:",
        "",
        markdown_table(best_confusion.to_dict(orient="records")),
        "",
        "## MEASURED comparison on the same validation split",
        "",
        markdown_table(comparison_rows),
        "",
        "Baseline rows are read from `reports/stage3_baselines.md`; EfficientNet-B0 row is this run's best checkpoint. No test metrics are shown.",
        "",
        "## Limitations and unresolved issues",
        "",
        f"- This run completed {total_epochs} epochs as configured; it is a measured experiment, not a promise of a final test score.",
        "- The test split remains untouched and will be evaluated exactly once only after the final model is chosen.",
        "- One-vs-rest macro ROC-AUC, bootstrap confidence intervals, Grad-CAM, calibration, and latency are PLANNED for Stage 6.",
        "- EfficientNet-B3, ensemble, and TTA are PLANNED for Stage 5 and will only be kept if validation improves.",
        "- DF and VASC validation support is small, so their per-class metrics are noisy.",
        "- Automated checks are listed in the terminal output from `python -m pytest -q`.",
        "",
        "## Next stage",
        "",
        "Stage 5 will try one justified improvement and compare it on validation only.",
    ]
    report_path = ROOT / "reports" / "stage4_transfer_learning.md"
    if report_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing report: {report_path}")
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8", newline="")
    print(f"wrote {report_path}")

    log_file = ROOT / "docs" / "experiment_log.md"
    marker = "## Run 004 - Stage 4 EfficientNet-B0 (MEASURED)"
    existing = log_file.read_text(encoding="utf-8")
    if marker not in existing:
        entry = [
            "",
            marker,
            "",
            "- Hypothesis: ImageNet-pretrained EfficientNet-B0 with class-weighted loss will improve validation macro-F1 and melanoma recall over the Stage 3 baselines.",
            "- Command: `python -m scripts.stage4_train`.",
            f"- Result: best epoch {best_epoch} ({best_phase}); validation accuracy {best_metrics['accuracy']:.4f}, balanced accuracy {best_metrics['balanced_accuracy']:.4f}, macro-F1 {best_metrics['macro_f1']:.4f}, melanoma recall {best_metrics['melanoma_recall']:.4f}.",
            f"- Setup: {device.type}, AMP {amp}, batch {batch_size}, {total_epochs} epochs, {total_seconds:.2f}s, peak GPU memory {summary['peak_gpu_memory_gb']:.2f} GB.",
            "- Test set used: no.",
            "- Conclusion: ",
            "",
        ]
        with log_file.open("a", encoding="utf-8", newline="") as handle:
            handle.write("\n".join(entry))
        print(f"appended experiment log entry to {log_file}")

    print(f"best epoch {best_epoch} {best_phase}: {metrics_text(best_metrics)}")
    print(f"reloaded checkpoint agrees: {reloaded_agrees}")


if __name__ == "__main__":
    main()
