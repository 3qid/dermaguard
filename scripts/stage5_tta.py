import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH / "src"))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dermaguard.config import ROOT, load_config, resolve_path
from dermaguard.deep import (
    build_transforms,
    get_device,
    label_mappings,
    load_checkpoint,
    load_stage4_config,
    set_seed,
)
from dermaguard.tta import (
    MultiViewLesionDataset,
    build_tta_transforms,
    choose_melanoma_threshold,
    class_precision,
    evaluate_probabilities,
    metrics_from_predictions,
    predict_probabilities,
    predictions_with_melanoma_threshold,
    threshold_tradeoff,
)

CHECKPOINT_PATH = ROOT / "models" / "stage4" / "b0_s42_224_run01" / "best.pt"
REPORT_PATH = ROOT / "reports" / "stage5_tta.md"
RESULTS_PATH = ROOT / "reports" / "stage5_tta_results.json"
LOG_PATH = ROOT / "docs" / "experiment_log.md"
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
TTA_F1_MIN_GAIN = 0.01
TTA_MEL_MIN_GAIN = 0.02
TTA_MAX_OTHER_DROP = 0.01
THRESHOLD_MEL_MIN_GAIN = 0.05
THRESHOLD_MEL_PRECISION_DROP = 0.02
THRESHOLD_F1_DROP = 0.01


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def metrics_text(metrics):
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall")
    return {key: f"{float(metrics[key]):.4f}" for key in keys}


def markdown_table(rows):
    frame = pd.DataFrame(rows)
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider] + body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-result", default="PENDING")
    args = parser.parse_args()
    if REPORT_PATH.exists():
        raise RuntimeError(f"Refusing to overwrite existing report: {REPORT_PATH}")
    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    project = load_config()
    stage4 = load_stage4_config()
    set_seed(project["project"]["seed"])
    device = get_device()
    amp = bool(stage4["training"]["amp"] and device.type == "cuda")
    batch_size = int(stage4["training"]["gpu_batch_size"] if device.type == "cuda" else stage4["training"]["cpu_batch_size"])
    num_workers = int(stage4["training"]["num_workers"])

    splits_dir = resolve_path(project, "splits")
    image_dir = resolve_path(project, "raw_images")
    validation_path = splits_dir / "validation.csv"
    validation = pd.read_csv(validation_path, dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    label_to_index, index_to_label = label_mappings(project)
    class_order = list(project["project"]["class_order"])
    melanoma_index = class_order.index("MEL")

    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    if int(checkpoint["num_classes"]) != len(class_order):
        raise RuntimeError("Checkpoint class count does not match project config")
    if list(checkpoint["class_order"]) != class_order:
        raise RuntimeError("Checkpoint class order does not match project config")

    single_transforms = [("original", build_transforms(stage4, train=False))]
    tta_transforms = build_tta_transforms(stage4)
    if len(tta_transforms) != 5:
        raise RuntimeError("Expected exactly five deterministic TTA views")

    single_dataset = MultiViewLesionDataset(validation, image_dir, label_to_index, single_transforms)
    tta_dataset = MultiViewLesionDataset(validation, image_dir, label_to_index, tta_transforms)
    loader_options = {"batch_size": batch_size, "shuffle": False, "num_workers": num_workers}
    single_loader = DataLoader(single_dataset, **loader_options)
    tta_loader = DataLoader(tta_dataset, **loader_options)

    started = time.perf_counter()
    single_probabilities, labels, single_ids = predict_probabilities(model, single_loader, device, amp)
    tta_probabilities, tta_labels, tta_ids = predict_probabilities(model, tta_loader, device, amp)
    inference_seconds = time.perf_counter() - started
    if single_ids != tta_ids or not (labels == tta_labels).all():
        raise RuntimeError("Single-view and TTA prediction order does not match")

    single_metrics, single_frame = evaluate_probabilities(single_probabilities, labels, index_to_label)
    tta_metrics, tta_frame = evaluate_probabilities(tta_probabilities, labels, index_to_label)

    saved_metrics = json.loads((ROOT / "reports" / "stage4_results.json").read_text(encoding="utf-8"))["summary"]["best_validation_metrics"]
    sanity_keys = ("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall")
    sanity_differences = {key: abs(float(single_metrics[key]) - float(saved_metrics[key])) for key in sanity_keys}
    max_sanity_difference = max(sanity_differences.values())
    if max_sanity_difference > 1e-6:
        raise RuntimeError(f"Single-view checkpoint evaluation differs from Stage 4 report: {sanity_differences}")

    tta_macro_gain = tta_metrics["macro_f1"] - single_metrics["macro_f1"]
    tta_mel_gain = tta_metrics["melanoma_recall"] - single_metrics["melanoma_recall"]
    keep_tta = (
        (tta_macro_gain >= TTA_F1_MIN_GAIN or tta_mel_gain >= TTA_MEL_MIN_GAIN)
        and tta_metrics["macro_f1"] >= single_metrics["macro_f1"] - TTA_MAX_OTHER_DROP
        and tta_metrics["melanoma_recall"] >= single_metrics["melanoma_recall"] - TTA_MAX_OTHER_DROP
    )

    tta_mel_precision = class_precision(tta_metrics, melanoma_index)
    threshold_rows = threshold_tradeoff(
        tta_probabilities, labels, index_to_label, THRESHOLDS, melanoma_index
    )
    chosen_threshold = None
    if keep_tta:
        chosen_threshold = choose_melanoma_threshold(
            threshold_rows,
            tta_metrics,
            tta_mel_precision,
            recall_gain=THRESHOLD_MEL_MIN_GAIN,
            precision_drop=THRESHOLD_MEL_PRECISION_DROP,
            f1_drop=THRESHOLD_F1_DROP,
        )

    if chosen_threshold is not None:
        selected_predictions = predictions_with_melanoma_threshold(
            tta_probabilities, melanoma_index, chosen_threshold["threshold"]
        )
        selected_metrics, selected_frame = metrics_from_predictions(labels, selected_predictions, index_to_label)
        selected_name = f"TTA + MEL threshold {chosen_threshold['threshold']:.2f}"
    elif keep_tta:
        selected_metrics = tta_metrics
        selected_frame = tta_frame
        selected_name = "5-view TTA with argmax"
    else:
        selected_metrics = single_metrics
        selected_frame = single_frame
        selected_name = "single-view EfficientNet-B0"

    comparison_rows = [
        {"model": "single-view EfficientNet-B0", **metrics_text(single_metrics)},
        {"model": "5-view TTA with argmax", **metrics_text(tta_metrics)},
        {"model": selected_name + " (selected)", **metrics_text(selected_metrics)},
    ]
    per_class_rows = []
    for position, name in enumerate(class_order):
        single_recall = float(single_frame.iloc[position]["recall"])
        tta_recall = float(tta_frame.iloc[position]["recall"])
        per_class_rows.append({
            "class": name,
            "support": int(single_frame.iloc[position]["support"]),
            "single_view_recall": f"{single_recall:.4f}",
            "tta_recall": f"{tta_recall:.4f}",
            "delta": f"{tta_recall - single_recall:+.4f}",
        })
    threshold_report_rows = [
        {
            "threshold": f"{row['threshold']:.2f}",
            "accuracy": f"{row['accuracy']:.4f}",
            "macro_f1": f"{row['macro_f1']:.4f}",
            "melanoma_precision": f"{row['melanoma_precision']:.4f}",
            "melanoma_recall": f"{row['melanoma_recall']:.4f}",
        }
        for row in threshold_rows
    ]

    summary = {
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(CHECKPOINT_PATH),
        "validation_manifest": str(validation_path.relative_to(ROOT)).replace("\\", "/"),
        "validation_manifest_sha256": sha256_file(validation_path),
        "validation_images": int(len(validation)),
        "melanoma_support": int((validation["label"] == "MEL").sum()),
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp": amp,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "inference_seconds": inference_seconds,
        "views": list(tta_transforms[i][0] for i in range(len(tta_transforms))),
        "single_view_metrics": single_metrics,
        "tta_metrics": tta_metrics,
        "tta_macro_f1_gain": tta_macro_gain,
        "tta_melanoma_recall_gain": tta_mel_gain,
        "keep_tta": keep_tta,
        "tta_melanoma_precision": tta_mel_precision,
        "threshold_tradeoff": threshold_rows,
        "chosen_threshold": chosen_threshold,
        "selected_model": selected_name,
        "selected_metrics": selected_metrics,
        "stage4_sanity_max_difference": max_sanity_difference,
        "test_manifest_loaded": False,
        "pytest_result": args.pytest_result,
    }
    write_json(RESULTS_PATH, summary)

    lines = [
        "# Stage 5: Deterministic test-time augmentation on EfficientNet-B0",
        "",
        "Status: MEASURED. Stage 5 performed validation-only evaluation of the saved Stage 4 checkpoint. No retraining was done and no test images were loaded by this stage.",
        "",
        "## Commands used",
        "",
        "```powershell",
        f'python -m scripts.stage5_tta --pytest-result "{args.pytest_result}"',
        "python -m pytest -q",
        "```",
        "",
        "## Experiment setup",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`; SHA-256: `{summary['checkpoint_sha256']}`.",
        f"- Validation manifest: `{summary['validation_manifest']}`; SHA-256: `{summary['validation_manifest_sha256']}`; images: `{summary['validation_images']}`; MEL support: `{summary['melanoma_support']}`.",
        f"- Device: `{summary['device']}` ({summary['gpu_name']}); AMP: `{summary['amp']}`; batch size: `{summary['batch_size']}`; workers: `{summary['num_workers']}`; seed: `{project['project']['seed']}`.",
        f"- Total inference time for single-view plus five-view passes: `{summary['inference_seconds']:.2f}s`. No optimizer or training loop was run.",
        "- TTA views, applied after resizing to 224x224 and before tensor conversion/ImageNet normalization:",
        "  1. `original`: unchanged resized image.",
        "  2. `horizontal_flip`: horizontal mirror.",
        "  3. `vertical_flip`: vertical mirror.",
        "  4. `rotate_plus_10`: bilinear rotation by +10 degrees, `expand=False`, gray fill `[127, 127, 127]`.",
        "  5. `rotate_minus_10`: bilinear rotation by -10 degrees, `expand=False`, gray fill `[127, 127, 127]`.",
        "- Averaging rule: softmax probabilities from the five views are averaged with equal weight `1/5`, then the final label is the argmax of the averaged probability vector. No color jitter, random sampling, temperature scaling, or test-time threshold was applied by default.",
        "- Decision rule fixed in code before evaluation: keep TTA only if macro-F1 improves by at least `0.01` OR melanoma recall improves by at least `0.02`, while neither metric falls by more than `0.01`. Threshold adoption requires melanoma recall to improve by at least `0.05` over TTA argmax, MEL precision to drop no more than `0.02`, and macro-F1 to drop no more than `0.01`.",
        f"- Single-view sanity check: the reloaded checkpoint reproduced Stage 4 macro-F1 and melanoma recall with maximum absolute difference `{summary['stage4_sanity_max_difference']:.2e}` on the four checked metrics.",
        "",
        "## MEASURED validation comparison",
        "",
        markdown_table(comparison_rows),
        "",
        f"- TTA macro-F1 change: `{tta_macro_gain:+.4f}`; TTA melanoma recall change: `{tta_mel_gain:+.4f}`.",
        f"- TTA kept: `{keep_tta}`. Selected model: `{selected_name}`.",
        "",
        "## MEASURED per-class recall on validation",
        "",
        markdown_table(per_class_rows),
        "",
        "## MEASURED MEL threshold trade-off on validation",
        "",
        "These thresholds were evaluated only on validation, using TTA probabilities. Rule: predict MEL when `P(MEL) >= threshold`; otherwise predict argmax among the other six classes. This table is diagnostic unless a row satisfies the adoption rule above.",
        "",
        markdown_table(threshold_report_rows),
        "",
        f"- Chosen threshold: `{chosen_threshold['threshold']:.2f}`." if chosen_threshold is not None else "- Chosen threshold: none; the experiment did not justify changing the default argmax rule.",
        "",
        "## Automated checks",
        "",
        f"MEASURED (`python -m pytest -q`): `{args.pytest_result}`. Tests cover TTA output shape, probability normalization, deterministic predictions, and the MEL threshold rule.",
        "",
        "## Limitations and unresolved issues",
        "",
        "- TTA multiplies inference cost by about five; it does not retrain or change model weights.",
        "- DF and VASC validation support is small, so their recall changes are noisy.",
        "- Validation-only threshold search can overfit; no threshold was adopted unless the stated rule was met.",
        "- The test split remains untouched and will be evaluated exactly once only after the final model is chosen.",
        "- Bootstrap confidence intervals, Grad-CAM, latency, and optional calibration are PLANNED for Stage 6.",
        "",
        "## Next stage",
        "",
        "Stage 6 will perform the single final test evaluation only after the final model and decision rule are frozen.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    print(f"wrote {REPORT_PATH}")
    print(f"wrote {RESULTS_PATH}")

    marker = "## Run 005 - Stage 5 TTA on EfficientNet-B0 (MEASURED)"
    log_text = LOG_PATH.read_text(encoding="utf-8")
    if marker in log_text:
        raise RuntimeError(f"Stage 5 log entry already exists: {LOG_PATH}")
    entry = [
        "",
        marker,
        "",
        "- Hypothesis: five deterministic TTA views will improve validation macro-F1 or melanoma recall over the saved single-view EfficientNet-B0 checkpoint, without retraining.",
        f"- Result: single-view macro-F1 {single_metrics['macro_f1']:.4f}, melanoma recall {single_metrics['melanoma_recall']:.4f}; TTA macro-F1 {tta_metrics['macro_f1']:.4f}, melanoma recall {tta_metrics['melanoma_recall']:.4f}.",
        f"- Decision: TTA kept `{keep_tta}`; selected model `{selected_name}`; chosen MEL threshold `{chosen_threshold['threshold']:.2f}`." if chosen_threshold is not None else f"- Decision: TTA kept `{keep_tta}`; selected model `{selected_name}`; no MEL threshold adopted.",
        "- Test set used: no.",
        f"- Automated checks: `python -m pytest -q` -> `{args.pytest_result}`.",
        "- Conclusion: ",
        "",
    ]
    with LOG_PATH.open("a", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(entry))
    print(f"appended experiment log entry to {LOG_PATH}")


if __name__ == "__main__":
    main()
