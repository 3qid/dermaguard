import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(ROOT_PATH / "src"))

from dermaguard.config import ROOT, load_config
from dermaguard.deep import load_stage4_config
from scripts.stage4_train import load_stage3_baselines, markdown_table, metrics_text


def main():
    project = load_config()
    stage4 = load_stage4_config()
    results = json.loads((ROOT / "reports" / "stage4_results.json").read_text(encoding="utf-8"))
    summary = results["summary"]
    run_config = json.loads((ROOT / summary["run_dir"] / "config.json").read_text(encoding="utf-8"))
    best_metrics = summary["best_validation_metrics"]
    reloaded_metrics = summary["reloaded_checkpoint_metrics"]
    image_size = int(stage4["model"]["image_size"])
    num_workers = int(stage4["training"]["num_workers"])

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
    confusion_rows = pd.DataFrame(
        confusion_array,
        index=[f"true {name}" for name in project["project"]["class_order"]],
        columns=[f"pred {name}" for name in project["project"]["class_order"]],
    ).reset_index().rename(columns={"index": "actual"}).to_dict(orient="records")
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

    lines = [
        "# Stage 4: EfficientNet-B0 transfer learning",
        "",
        "Status: MEASURED. Only train and validation manifests were loaded. The test set was not loaded, evaluated, or used for model selection.",
        "",
        "## Commands used",
        "",
        "```powershell",
        "python -m scripts.stage4_train",
        "python -m scripts.stage4_report",
        "python -m pytest -q",
        "```",
        "",
        "## Run setup",
        "",
        f"- Run directory: `{summary['run_dir']}`; config: `{summary['run_dir']}/config.json`; history: `{summary['run_dir']}/history.json`; per-epoch log: `{summary['run_dir']}/train_log.jsonl`.",
        f"- Device: `{summary['device']}` ({summary.get('gpu_name')}); AMP: `{summary['amp']}`; batch size: `{summary['batch_size']}`; workers: `{num_workers}`; seed: `{summary.get('seed', project['project']['seed'])}`.",
        f"- Image size: `{image_size}x{image_size}`; architecture: EfficientNet-B0 with a 7-class head.",
        f"- ImageNet weights: `{run_config['weights_url']}`; cached before run: `{run_config['weights_cached_before']}`; available after run: `{run_config['weights_cached_after']}`. This was a pretrained model download, not a dataset download.",
        f"- Training time: `{summary['train_seconds']:.2f}s`; completed epochs: `{summary['epochs_completed']}`; peak GPU memory (`torch.cuda.max_memory_allocated`): `{summary['peak_gpu_memory_gb']:.3f} GB`; model size: `{summary['model_size_mb']:.2f} MB`; parameters: `{summary['parameter_count']}`.",
        "- Preprocessing: resize to 224x224, tensor conversion, ImageNet mean/std normalization, identically for train and validation.",
        "- Training-only augmentation: horizontal flip p=0.5, vertical flip p=0.5, rotation ±10 degrees with gray fill, mild color jitter (brightness/contrast/saturation 0.1, hue 0.02). No test-time augmentation.",
        f"- Class imbalance: CrossEntropyLoss with inverse-frequency weights from the training split only (`{stage4['training']['class_weighting']}`).",
        "- Phase 1: frozen ImageNet feature extractor, classifier head trained with AdamW lr=0.001.",
        f"- Phase 2: unfrozen last `{stage4['training']['unfreeze_last_blocks']}` feature blocks with lower lr=0.0001; CosineAnnealingLR scheduler; early stopping patience `{stage4['training']['early_stopping_patience']}`.",
        f"- Best checkpoint selected on validation macro-F1, with melanoma recall then balanced accuracy as tie-breakers (`{summary['selection_metric']}`).",
        f"- Best epoch: `{summary['best_epoch']}` in phase `{summary['best_phase']}`; checkpoint: `{summary['best_checkpoint']}`.",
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
        f"Reloaded checkpoint check: macro-F1 `{reloaded_metrics['macro_f1']:.4f}`; agrees with saved best metrics: `{summary['reloaded_checkpoint_agrees']}`.",
        "",
        "Per-class metrics:",
        "",
        markdown_table(per_class_rows),
        "",
        "Confusion matrix:",
        "",
        markdown_table(confusion_rows),
        "",
        "## MEASURED comparison on the same validation split",
        "",
        markdown_table(comparison_rows),
        "",
        "Baseline rows are read from `reports/stage3_baselines.md`; the EfficientNet-B0 row is this run's best checkpoint. No test metrics are shown.",
        "",
        "## Limitations and unresolved issues",
        "",
        f"- This run completed {summary['epochs_completed']} epochs as configured; it is a measured experiment, not a promise of a final test score.",
        "- The test split remains untouched and will be evaluated exactly once only after the final model is chosen.",
        "- One-vs-rest macro ROC-AUC, bootstrap confidence intervals, Grad-CAM, calibration, and latency are PLANNED for Stage 6.",
        "- EfficientNet-B3, ensembles, and TTA are PLANNED for Stage 5 and will only be kept if validation improves.",
        "- DF and VASC validation support is small, so their per-class metrics are noisy.",
        "",
        "## Next stage",
        "",
        "Stage 5 will try one justified improvement and compare it on validation only.",
    ]
    report_path = ROOT / "reports" / "stage4_transfer_learning.md"
    if report_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing report: {report_path}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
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
            f"- Result: best epoch {summary['best_epoch']} ({summary['best_phase']}); validation accuracy {best_metrics['accuracy']:.4f}, balanced accuracy {best_metrics['balanced_accuracy']:.4f}, macro-F1 {best_metrics['macro_f1']:.4f}, melanoma recall {best_metrics['melanoma_recall']:.4f}.",
            f"- Setup: {summary['device']}, AMP {summary['amp']}, batch {summary['batch_size']}, {summary['epochs_completed']} epochs, {summary['train_seconds']:.2f}s, peak GPU memory {summary['peak_gpu_memory_gb']:.3f} GB.",
            "- Test set used: no.",
            "- Conclusion: ",
            "",
        ]
        with log_file.open("a", encoding="utf-8", newline="") as handle:
            handle.write("\n".join(entry))
        print(f"appended experiment log entry to {log_file}")


if __name__ == "__main__":
    main()
