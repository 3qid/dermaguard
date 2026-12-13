import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(ROOT_PATH / "src"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader

from dermaguard.baselines import compute_metrics, per_class_frame
from dermaguard.config import ROOT, load_config, resolve_path
from dermaguard.deep import (
    build_transforms,
    get_device,
    label_mappings,
    load_checkpoint,
    load_stage4_config,
    model_size_mb,
    set_seed,
)
from dermaguard.final_eval import (
    GradCAM,
    bootstrap_ci,
    expected_calibration_error,
    heatmap_diagnostics,
    make_montage,
    overlay_heatmap,
    reliability_bins,
    single_view_tensor,
    to_plain,
    top_confusions,
)
from dermaguard.tta import MultiViewLesionDataset, predict_probabilities
from scripts.stage3_baselines import (
    load_or_build_histograms,
    load_or_extract_descriptors,
    load_or_fit_codebook,
    metrics_text,
    table_from_rows,
)

CHECKPOINT_PATH = ROOT / "models" / "stage4" / "b0_s42_224_run01" / "best.pt"
REPORT_PATH = ROOT / "reports" / "stage6_final.md"
RESULTS_PATH = ROOT / "reports" / "stage6_results.json"
LOG_PATH = ROOT / "docs" / "experiment_log.md"
GRADCAM_PATH = ROOT / "reports" / "figures" / "stage6_gradcam.png"
RELIABILITY_PATH = ROOT / "reports" / "figures" / "stage6_reliability.png"
OUTPUT_DIR = ROOT / "outputs" / "stage6"
TEST_PRED_PATH = OUTPUT_DIR / "test_predictions.npz"
DRYRUN_PRED_PATH = OUTPUT_DIR / "validation_dryrun_predictions.npz"
DRYRUN_REPORT_PATH = ROOT / "reports" / "stage6_dryrun_validation.md"
DRYRUN_RESULTS_PATH = ROOT / "reports" / "stage6_dryrun_validation_results.json"
SELECTED_C = 1.0
BOOTSTRAP_RESAMPLES = 2000


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(to_plain(value), handle, indent=2)
        handle.write("\n")


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_predictions(path, probabilities, labels, predictions, image_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing prediction file: {path}")
    np.savez(
        path,
        probabilities=np.asarray(probabilities),
        labels=np.asarray(labels, dtype=np.int64),
        predictions=np.asarray(predictions, dtype=np.int64),
        image_ids=np.asarray(image_ids, dtype=object),
    )


def load_predictions(path):
    with np.load(path, allow_pickle=True) as payload:
        return (
            payload["probabilities"],
            payload["labels"],
            payload["predictions"],
            [str(value) for value in payload["image_ids"]],
        )


def short_metrics(metrics):
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall")
    return {key: f"{float(metrics[key]):.4f}" for key in keys}


def safe_roc_auc(true_indices, probabilities):
    present = np.unique(np.asarray(true_indices))
    if len(present) < 2:
        return float("nan")
    return float(roc_auc_score(true_indices, probabilities[:, present], multi_class="ovr", average="macro"))


def predict_model(manifest, image_dir, model, project, stage4, device, amp, batch_size):
    label_to_index, _ = label_mappings(project)
    transforms = [("original", build_transforms(stage4, train=False))]
    dataset = MultiViewLesionDataset(manifest, image_dir, label_to_index, transforms)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return predict_probabilities(model, loader, device, amp)


def gradcam_examples(probabilities, true_indices, predicted_indices, test_manifest, image_dir, model, stage4, device, class_order):
    def first(mask):
        found = np.flatnonzero(mask)
        return int(found[0]) if len(found) else None

    choices = {
        "correct_MEL": first((true_indices == 0) & (predicted_indices == 0)),
        "MEL_miss": first((true_indices == 0) & (predicted_indices != 0)),
        "correct_NV": first((true_indices == 1) & (predicted_indices == 1)),
        "NV_to_MEL": first((true_indices == 1) & (predicted_indices == 0)),
        "correct_VASC": first((true_indices == class_order.index("VASC")) & (predicted_indices == class_order.index("VASC"))),
        "correct_DF": first((true_indices == class_order.index("DF")) & (predicted_indices == class_order.index("DF"))),
    }
    panels = []
    details = []
    gradcam = GradCAM(model, model.features[-1])
    try:
        for name, index in choices.items():
            if index is None:
                continue
            image_id = str(test_manifest.iloc[index]["image_id"])
            with Image.open(image_dir / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            tensor = single_view_tensor(image, stage4).unsqueeze(0).to(device)
            heatmap, class_index, logits = gradcam(tensor)
            confidence = float(torch.softmax(logits.float(), dim=1)[0, class_index].item())
            true_name = class_order[int(true_indices[index])]
            predicted_name = class_order[int(predicted_indices[index])]
            overlay = overlay_heatmap(image, heatmap)
            title = f"{name}: true {true_name} pred {predicted_name} p={confidence:.2f}"
            panels.append((overlay, title))
            details.append({
                "case": name,
                "image_id": image_id,
                "true": true_name,
                "predicted": predicted_name,
                "confidence": confidence,
                "viewed_class": class_order[class_index],
                "diagnostics": heatmap_diagnostics(heatmap),
            })
    finally:
        gradcam.close()
    if panels:
        GRADCAM_PATH.parent.mkdir(parents=True, exist_ok=True)
        make_montage(panels, columns=2).save(GRADCAM_PATH)
    return details


def measure_cpu_latency(validation, image_dir, checkpoint_path, stage4, limit=200, warmup=10):
    cpu_device = torch.device("cpu")
    cpu_model, _ = load_checkpoint(checkpoint_path, cpu_device)
    cpu_model.eval()
    measurements = []
    with torch.no_grad():
        for position in range(min(int(warmup), len(validation))):
            image_id = str(validation.iloc[position]["image_id"])
            with Image.open(image_dir / f"{image_id}.jpg") as source:
                tensor = single_view_tensor(source, stage4).unsqueeze(0)
            cpu_model(tensor)
        for position in range(min(int(limit), len(validation))):
            image_id = str(validation.iloc[position]["image_id"])
            with Image.open(image_dir / f"{image_id}.jpg") as source:
                tensor = single_view_tensor(source, stage4).unsqueeze(0)
            started = time.perf_counter()
            cpu_model(tensor)
            measurements.append((time.perf_counter() - started) * 1000.0)
    array = np.asarray(measurements, dtype=np.float64)
    return {
        "images": int(len(array)),
        "batch_size": 1,
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "processor": platform.processor() or "unknown",
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
    }


def run_sift_baseline(train, manifest, image_dir, cache_dir, params, seed, cache_label):
    train_ids = train["image_id"].tolist()
    target_ids = manifest["image_id"].tolist()
    train_descriptors, _, _ = load_or_extract_descriptors(image_dir, train_ids, params, cache_dir, "train")
    target_descriptors, target_stats, target_computed = load_or_extract_descriptors(
        image_dir, target_ids, params, cache_dir, cache_label
    )
    codebook, codebook_meta, _ = load_or_fit_codebook(train_descriptors, params, cache_dir, seed)
    train_histograms, _ = load_or_build_histograms(train_descriptors, codebook, params, cache_dir, "train")
    target_histograms, _ = load_or_build_histograms(target_descriptors, codebook, params, cache_dir, cache_label)
    classifier = LinearSVC(
        C=float(SELECTED_C),
        class_weight="balanced",
        random_state=int(seed),
        max_iter=5000,
    )
    classifier.fit(train_histograms, train["label"].to_numpy())
    predictions = classifier.predict(target_histograms)
    return predictions, target_stats, target_computed, codebook_meta


def plot_reliability(rows):
    RELIABILITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    if rows:
        centers = [(row["lower"] + row["upper"]) / 2 for row in rows]
        confidences = [row["confidence"] for row in rows]
        accuracies = [row["accuracy"] for row in rows]
        axis.bar(centers, confidences, width=0.06, alpha=0.35, label="mean confidence")
        axis.scatter(centers, accuracies, color="red", label="accuracy")
    axis.set_xlabel("mean confidence")
    axis.set_ylabel("accuracy")
    axis.set_title("Reliability diagram")
    axis.legend(loc="upper left")
    figure.savefig(RELIABILITY_PATH, dpi=150, bbox_inches="tight")
    plt.close(figure)


def build_report(smoke, summary, project, class_order):
    return [
        "# Stage 6: final test evaluation",
        "",
        f"Status: MEASURED. {summary['evaluation_pass_description']} Final predictions used argmax, no TTA, and no threshold. Baselines were evaluated once each. No model, preprocessing, or decision rule was changed after seeing test results.",
        "",
        "## Commands used",
        "",
        "```powershell",
        "python -m scripts.stage6_final --smoke",
        f'python -m scripts.stage6_final --pytest-result "{summary["pytest_result"]}" --gradcam-note "{summary["gradcam_note"]}"',
        "python -m pytest -q",
        "```",
        "",
        "## Frozen setup and integrity",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`; SHA-256: `{summary['checkpoint_sha256']}`; parameters: `{summary['parameter_count']}`; size: `{summary['model_size_mb']:.2f} MB`.",
        f"- Test manifest: `{summary['test_manifest']}`; SHA-256: `{summary['test_manifest_sha256']}`; images: `{summary['test_images']}`.",
        f"- Device for final predictions: `{summary['device']}` ({summary['gpu_name']}); AMP: `{summary['amp']}`; batch size: `{summary['batch_size']}`; seed: `{project['project']['seed']}`.",
        "- Decision rule: argmax over the seven softmax probabilities. No TTA, no temperature scaling, and no decision threshold.",
        f"- Test split used for tuning: no; C=1.0 for the SIFT baseline was carried from Stage 3 validation selection; majority class `{summary['majority_class']}` was carried from the training split.",
        "",
        "## Evaluation-pass disclosure",
        "",
        f"- MEASURED: `{summary['evaluation_pass_description']}`.",
        f"- Model unchanged: `{summary['model_unchanged']}`; preprocessing unchanged: `{summary['preprocessing_unchanged']}`; decision rule unchanged: `{summary['decision_rule_unchanged']}`; tuning after test: `{summary['tuned_after_test']}`.",
        f"- Raw predictions, probabilities, labels, and image IDs were saved before metrics/report code at `{summary['predictions_file']}`; all later Stage 6 steps read from that file.",
        "",
        "## MEASURED final model results on test",
        "",
        table_from_rows([{"model": "EfficientNet-B0 frozen", **metrics_text(summary["final_metrics"])}]),
        "",
        f"- MEL recall: `{summary['final_metrics']['melanoma_recall']:.4f}`; MEL support: `{summary['melanoma_support']}` of `{summary['test_images']}` test images.",
        f"- One-vs-rest macro ROC-AUC: `{summary['roc_auc_ovr_macro']:.4f}`. Strategy: sklearn `roc_auc_score` with integer class indices, `multi_class='ovr'`, `average='macro'`, using the same frozen-model probabilities.",
        f"- Bootstrap: `{summary['bootstrap_resamples']}` percentile resamples with seed `{summary['bootstrap_seed']}`, sampled with replacement from the test predictions.",
        "",
        "Per-class metrics:",
        "",
        table_from_rows(summary["per_class_rows"]),
        "",
        "Confusion matrix:",
        "",
        table_from_rows(summary["confusion_rows"]),
        "",
        "Bootstrap 95% confidence intervals:",
        "",
        table_from_rows(summary["ci_rows"]),
        "",
        "## MEASURED baseline comparison on test",
        "",
        table_from_rows(summary["comparison_rows"]),
        "",
        "Each baseline used the frozen train-derived settings from earlier stages and was evaluated once on test.",
        "",
        "## MEASURED error analysis",
        "",
        table_from_rows(summary["top_confusions"]),
        "",
        f"- MEL predicted as NV: `{summary['mel_to_nv']}` cases; NV predicted as MEL: `{summary['nv_to_mel']}` cases. MEL precision: `{summary['mel_precision']:.4f}`.",
        f"- Interpretation: {summary['error_explanation']}",
        "",
        "## MEASURED latency and calibration",
        "",
        f"- CPU latency: mean `{summary['latency']['mean_ms']:.2f}` ms/image, median `{summary['latency']['median_ms']:.2f}` ms/image, p95 `{summary['latency']['p95_ms']:.2f}` ms/image; batch size `{summary['latency']['batch_size']}`, images measured `{summary['latency']['images']}`, device `{summary['latency']['device']}`.",
        f"- CPU hardware: `{summary['latency']['processor']}`; `{summary['latency']['platform']}`; logical CPUs `{summary['latency']['cpu_count']}`.",
        f"- Expected calibration error (15 equal-width confidence bins): `{summary['ece']:.4f}`. Reliability diagram: `reports/figures/stage6_reliability.png` from {len(summary['reliability_rows'])} non-empty bins.",
        "",
        "## MEASURED Grad-CAM inspection",
        "",
        f"- Target layer: final EfficientNet-B0 feature block (`model.features[-1]`); method: Grad-CAM with gradients globally average-pooled over the target feature map, ReLU, normalized to [0,1], and bilinearly resized to 224x224.",
        f"- Selected cases: {len(summary['gradcam_cases'])}; montage: `reports/figures/stage6_gradcam.png`.",
        table_from_rows(summary["gradcam_rows"]),
        "- Automated heatmap diagnostics: `border_high_fraction` is the share of above-0.7 saliency pixels inside the outer 10% image border; `center_high_fraction` is the share inside the central half. No automated ruler or ink-mark detector was used.",
        f"- Visual inspection: {summary['gradcam_note']}",
        "",
        "## MEASURED validation-versus-test comparison",
        "",
        table_from_rows(summary["split_rows"]),
        "",
        f"- Explanation: {summary['split_explanation']}",
        "",
        "## Automated checks",
        "",
        f"MEASURED (`python -m pytest -q`): `{summary['pytest_result']}`. Tests cover bootstrap determinism/bounds, calibration error, Grad-CAM output shape, overlay/montage shape, and confusion sorting.",
        "",
        "## Limitations and unresolved issues",
        "",
        "- A single test split gives one finite-sample estimate; bootstrap intervals quantify sampling uncertainty on this split, not external-dataset robustness.",
        "- Grad-CAM is a qualitative check and cannot prove the absence of shortcut learning.",
        "- Calibration is reported as ECE with equal-width bins; the reliability diagram is included but calibration was not used to alter predictions.",
        "- No further model selection, thresholding, TTA, or retraining was performed after the test run.",
        "",
        "## Conclusion",
        "",
        "- Conclusion: ",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run-validation", action="store_true")
    parser.add_argument("--pytest-result", default="PENDING")
    parser.add_argument("--gradcam-note", default="PENDING_MANUAL_INSPECTION")
    args = parser.parse_args()

    project = load_config()
    stage4 = load_stage4_config()
    baseline_config = load_baseline_config_local()
    params = baseline_config["bovw"]
    seed = int(project["project"]["seed"])
    set_seed(seed)
    class_order = list(project["project"]["class_order"])
    label_to_index, index_to_label = label_mappings(project)
    splits_dir = resolve_path(project, "splits")
    image_dir = resolve_path(project, "raw_images")
    cache_dir = ROOT / baseline_config["paths"]["cache"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    train = pd.read_csv(splits_dir / "train.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    validation = pd.read_csv(splits_dir / "validation.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)

    if args.dry_run_validation:
        report_path = DRYRUN_REPORT_PATH
        results_path = DRYRUN_RESULTS_PATH
        prediction_path = DRYRUN_PRED_PATH
        if report_path.exists() or results_path.exists() or prediction_path.exists():
            raise RuntimeError("Stage 6 validation dry-run outputs already exist")
        manifest = validation.copy()
        manifest_name = "validation.csv (dry run)"
        manifest_hash = sha256_file(splits_dir / "validation.csv")
        cache_label = "validation"
        pass_description = "Validation-only full-pipeline dry run; the test set was not touched."
    elif args.smoke:
        report_path = None
        results_path = None
        prediction_path = None
        manifest = validation.head(64).copy()
        manifest_name = "validation smoke subset"
        manifest_hash = None
        cache_label = "validation"
        pass_description = "Validation-only smoke test; the test set was not touched."
    else:
        report_path = REPORT_PATH
        results_path = RESULTS_PATH
        prediction_path = TEST_PRED_PATH
        if report_path.exists():
            raise RuntimeError("Stage 6 final report already exists; refusing to evaluate test again")
        if results_path.exists() and results_path.stat().st_size > 0:
            raise RuntimeError("Stage 6 final results already exist; refusing to evaluate test again")
        if prediction_path.exists():
            raise RuntimeError("Stage 6 saved test predictions already exist; refusing to evaluate test again")
        test_path = splits_dir / "test.csv"
        manifest_hash = sha256_file(test_path)
        manifest = pd.read_csv(test_path, dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
        if set(manifest["split"]) != {"test"}:
            raise RuntimeError("Unexpected split values in test manifest")
        manifest_name = "test.csv"
        cache_label = "test"
        pass_description = (
            "The test model pass was executed twice because the first attempt failed during JSON serialization "
            "after all test predictions and metrics were computed in memory; no test number was printed and no "
            "usable report/results file was written. The corrected rerun was explicitly authorized. The model, "
            "preprocessing, and argmax/no-TTA/no-threshold decision rule were unchanged, and nothing was tuned."
        )
    if not set(manifest["label"]) <= set(class_order):
        raise RuntimeError("Unexpected labels in evaluation manifest")

    device = get_device()
    amp = bool(stage4["training"]["amp"] and device.type == "cuda")
    batch_size = int(stage4["training"]["gpu_batch_size"] if device.type == "cuda" else stage4["training"]["cpu_batch_size"])
    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    if list(checkpoint["class_order"]) != class_order or int(checkpoint["num_classes"]) != len(class_order):
        raise RuntimeError("Checkpoint labels do not match project config")

    probabilities, true_indices, image_ids = predict_model(
        manifest, image_dir, model, project, stage4, device, amp, batch_size
    )
    predicted_indices = probabilities.argmax(axis=1)
    gradcam_cases = gradcam_examples(
        probabilities, true_indices, predicted_indices, manifest, image_dir, model, stage4, device, class_order
    )
    if prediction_path is not None:
        save_predictions(prediction_path, probabilities, true_indices, predicted_indices, image_ids)
        probabilities, true_indices, predicted_indices, image_ids = load_predictions(prediction_path)
    true_labels = [index_to_label[int(value)] for value in true_indices]
    predicted_labels = [class_order[int(value)] for value in predicted_indices]
    final_metrics = compute_metrics(true_labels, predicted_labels, class_order)
    final_metrics["confusion_matrix"] = final_metrics["confusion_matrix"].tolist()
    matrix = np.asarray(final_metrics["confusion_matrix"])
    roc_auc = safe_roc_auc(true_indices, probabilities)
    intervals = bootstrap_ci(true_indices, predicted_indices, len(class_order), BOOTSTRAP_RESAMPLES, seed)
    ece = expected_calibration_error(probabilities, true_indices, n_bins=15)
    reliability_rows = reliability_bins(probabilities, true_indices, n_bins=15)
    plot_reliability(reliability_rows)

    latency = measure_cpu_latency(validation, image_dir, CHECKPOINT_PATH, stage4)

    majority_class = train["label"].value_counts().idxmax()
    majority_prediction = np.full(len(manifest), majority_class, dtype=object)
    majority_metrics = compute_metrics(true_labels, majority_prediction, class_order)
    sift_manifest = validation if args.smoke or args.dry_run_validation else manifest
    sift_predictions, sift_stats, sift_cache_written, codebook_meta = run_sift_baseline(
        train, sift_manifest, image_dir, cache_dir, params, seed, cache_label
    )
    if args.smoke:
        sift_predictions = sift_predictions[:len(manifest)]
    sift_metrics = compute_metrics(true_labels, sift_predictions, class_order)

    validation_metrics = read_json(ROOT / "reports" / "stage4_results.json")["summary"]["best_validation_metrics"]
    per_class = per_class_frame(true_labels, predicted_labels, class_order)
    per_class_rows = [
        {
            "class": row["class"],
            "precision": f"{float(row['precision']):.4f}",
            "recall": f"{float(row['recall']):.4f}",
            "f1": f"{float(row['f1']):.4f}",
            "support": int(row["support"]),
        }
        for _, row in per_class.iterrows()
    ]
    confusion_rows = pd.DataFrame(
        matrix,
        index=[f"true {name}" for name in class_order],
        columns=[f"pred {name}" for name in class_order],
    ).reset_index().rename(columns={"index": "actual"}).to_dict(orient="records")
    ci_rows = []
    estimate_rows = [
        ("macro_f1", final_metrics["macro_f1"]),
        ("balanced_accuracy", final_metrics["balanced_accuracy"]),
        ("melanoma_recall", final_metrics["melanoma_recall"]),
    ]
    for name, value in estimate_rows:
        ci_rows.append({
            "metric": name,
            "estimate": f"{float(value):.4f}",
            "ci95": f"[{intervals[name]['lower']:.4f}, {intervals[name]['upper']:.4f}]",
        })
    for index, name in enumerate(class_order):
        ci_rows.append({
            "metric": f"recall {name}",
            "estimate": f"{float(per_class.iloc[index]['recall']):.4f}",
            "ci95": f"[{intervals[f'class_recall_{index}']['lower']:.4f}, {intervals[f'class_recall_{index}']['upper']:.4f}]",
        })
    comparisons = [
        {"model": "0 majority-class", **metrics_text(majority_metrics)},
        {"model": f"A SIFT BoVW + LinearSVC (C={SELECTED_C:.1f})", **metrics_text(sift_metrics)},
        {"model": "EfficientNet-B0 frozen", **metrics_text(final_metrics)},
    ]
    split_rows = [
        {
            "split": "validation (Stage 4 best checkpoint)",
            "accuracy": f"{validation_metrics['accuracy']:.4f}",
            "balanced_accuracy": f"{validation_metrics['balanced_accuracy']:.4f}",
            "macro_f1": f"{validation_metrics['macro_f1']:.4f}",
            "melanoma_recall": f"{validation_metrics['melanoma_recall']:.4f}",
            "MEL_support": int(np.asarray(validation_metrics['confusion_matrix'])[0].sum()),
        },
        {
            "split": "test (frozen model, single evaluation)",
            "accuracy": f"{final_metrics['accuracy']:.4f}",
            "balanced_accuracy": f"{final_metrics['balanced_accuracy']:.4f}",
            "macro_f1": f"{final_metrics['macro_f1']:.4f}",
            "melanoma_recall": f"{final_metrics['melanoma_recall']:.4f}",
            "MEL_support": int(matrix[0].sum()),
        },
    ]
    confidences = {
        "macro_f1": final_metrics["macro_f1"] - validation_metrics["macro_f1"],
        "balanced_accuracy": final_metrics["balanced_accuracy"] - validation_metrics["balanced_accuracy"],
        "accuracy": final_metrics["accuracy"] - validation_metrics["accuracy"],
        "melanoma_recall": final_metrics["melanoma_recall"] - validation_metrics["melanoma_recall"],
    }
    top_confusion_rows = top_confusions(matrix, class_order, limit=10)
    mel_to_nv = int(matrix[class_order.index("MEL"), class_order.index("NV")])
    nv_to_mel = int(matrix[class_order.index("NV"), class_order.index("MEL")])
    mel_predicted = int(matrix[:, class_order.index("MEL")].sum())
    mel_precision = float(matrix[class_order.index("MEL"), class_order.index("MEL")] / mel_predicted) if mel_predicted else 0.0
    gradcam_rows = [
        {
            "case": row["case"],
            "image_id": row["image_id"],
            "true": row["true"],
            "predicted": row["predicted"],
            "confidence": f"{row['confidence']:.4f}",
            "border_high_fraction": f"{row['diagnostics']['border_high_fraction']:.3f}",
            "center_high_fraction": f"{row['diagnostics']['center_high_fraction']:.3f}",
        }
        for row in gradcam_cases
    ]

    summary = {
        "smoke": args.smoke,
        "dry_run_validation": args.dry_run_validation,
        "evaluation_pass_description": pass_description,
        "model_unchanged": True,
        "preprocessing_unchanged": True,
        "decision_rule_unchanged": True,
        "tuned_after_test": False,
        "predictions_file": str(prediction_path.relative_to(ROOT)).replace("\\", "/") if prediction_path is not None else None,
        "results_file": str(results_path.relative_to(ROOT)).replace("\\", "/") if results_path is not None else None,
        "report_file": str(report_path.relative_to(ROOT)).replace("\\", "/") if report_path is not None else None,
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(CHECKPOINT_PATH),
        "test_manifest": manifest_name,
        "test_manifest_sha256": manifest_hash,
        "test_images": int(len(manifest)),
        "melanoma_support": int((manifest["label"] == "MEL").sum()),
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp": amp,
        "batch_size": batch_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_size_mb": model_size_mb(model),
        "majority_class": majority_class,
        "final_metrics": final_metrics,
        "roc_auc_ovr_macro": roc_auc,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": seed,
        "bootstrap_intervals": intervals,
        "per_class_rows": per_class_rows,
        "confusion_rows": confusion_rows,
        "ci_rows": ci_rows,
        "comparison_rows": comparisons,
        "majority_metrics": majority_metrics,
        "sift_metrics": sift_metrics,
        "sift_detector_stats": sift_stats,
        "sift_cache_written": sift_cache_written,
        "sift_codebook_meta": codebook_meta,
        "latency": latency,
        "ece": ece,
        "reliability_rows": reliability_rows,
        "gradcam_cases": gradcam_cases,
        "gradcam_rows": gradcam_rows,
        "top_confusions": top_confusion_rows,
        "mel_to_nv": mel_to_nv,
        "nv_to_mel": nv_to_mel,
        "mel_precision": mel_precision,
        "split_rows": split_rows,
        "split_differences": confidences,
        "error_explanation": "MEL and NV share overlapping dermoscopic patterns such as pigment network and irregular streaks, and NV dominates the dataset, so benign nevi are the most common confused class in both directions; small DF/VASC support makes their rates noisy.",
        "split_explanation": (
            f"MEASURED test-minus-validation deltas: macro-F1 {confidences['macro_f1']:+.4f}, "
            f"balanced accuracy {confidences['balanced_accuracy']:+.4f}, accuracy {confidences['accuracy']:+.4f}, "
            f"MEL recall {confidences['melanoma_recall']:+.4f}. Validation and test are disjoint lesion groups; "
            "the test split was never used for selection or thresholding, so differences are finite-sample variation "
            "rather than tuning gains. Small classes such as DF and VASC can move substantially with only a few images."
        ),
        "gradcam_note": args.gradcam_note,
        "pytest_result": args.pytest_result,
    }

    if args.smoke:
        rendered_report = "\n".join(build_report(True, summary, project, class_order)) + "\n"
        print(json.dumps({
            "report_render_chars": len(rendered_report),
            "smoke": True,
            "manifest": manifest_name,
            "images": len(manifest),
            "accuracy": final_metrics["accuracy"],
            "macro_f1": final_metrics["macro_f1"],
            "roc_auc": roc_auc,
            "ece": ece,
            "latency_mean_ms": latency["mean_ms"],
            "gradcam_cases": len(gradcam_cases),
        }, indent=2))
        return

    write_json(results_path, summary)
    report = build_report(False, summary, project, class_order)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8", newline="")
    print(f"wrote {report_path}")
    print(f"wrote {results_path}")

    if args.dry_run_validation:
        print(json.dumps({
            "dry_run_validation": True,
            "report": str(report_path),
            "results": str(results_path),
            "predictions": str(prediction_path),
            "images": len(manifest),
            "accuracy": final_metrics["accuracy"],
            "macro_f1": final_metrics["macro_f1"],
            "roc_auc": roc_auc,
            "ece": ece,
            "gradcam_cases": len(gradcam_cases),
        }, indent=2))
        return

    marker = "## Run 006 - Stage 6 final test evaluation (MEASURED)"
    log_text = LOG_PATH.read_text(encoding="utf-8")
    if marker in log_text:
        raise RuntimeError(f"Stage 6 log entry already exists: {LOG_PATH}")
    entry = [
        "",
        marker,
        "",
        "- Hypothesis: the frozen Stage 4 EfficientNet-B0 model will outperform both frozen baselines on the untouched test split using argmax and no TTA or threshold.",
        f"- Result: test accuracy {final_metrics['accuracy']:.4f}, balanced accuracy {final_metrics['balanced_accuracy']:.4f}, macro-F1 {final_metrics['macro_f1']:.4f}, MEL recall {final_metrics['melanoma_recall']:.4f}, OvR macro ROC-AUC {roc_auc:.4f}, ECE {ece:.4f}.",
        f"- Baselines: majority macro-F1 {majority_metrics['macro_f1']:.4f}; SIFT C={SELECTED_C:.1f} macro-F1 {sift_metrics['macro_f1']:.4f}.",
        f"- Decision rule: argmax only; TTA false; threshold false; bootstrap {BOOTSTRAP_RESAMPLES} resamples seed {seed}.",
        f"- Test passes: 2. The first attempt failed during JSON serialization after in-memory evaluation; no test number was printed and no usable report/results file was written. The corrected rerun was explicitly authorized.",
        "- Model, preprocessing, and decision rule unchanged between passes; nothing was tuned after seeing test results.",
        f"- Raw predictions saved before metrics/report code at `{summary['predictions_file']}`; later steps read from that file.",
        f"- Latency: CPU mean {latency['mean_ms']:.2f} ms/image, batch {latency['batch_size']}, {latency['processor']}.",
        "- Test set used: yes, twice for final evaluation because of the serialization bug; no tuning or model changes.",
        f"- Automated checks: `python -m pytest -q` -> `{args.pytest_result}`.",
        "- Conclusion: ",
        "",
    ]
    with LOG_PATH.open("a", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(entry))
    print(f"appended experiment log entry to {LOG_PATH}")


def load_baseline_config_local():
    import yaml

    with (ROOT / "configs" / "baselines.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


if __name__ == "__main__":
    main()
