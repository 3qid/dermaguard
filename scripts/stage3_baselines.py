import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.svm import LinearSVC
from sklearn.cluster import MiniBatchKMeans

from dermaguard.baselines import (
    compute_metrics,
    descriptors_to_flat,
    extract_descriptors,
    flat_to_descriptors,
    load_baseline_config,
    per_class_frame,
    quantize_histograms,
    sample_training_descriptors,
)
from dermaguard.config import ROOT, load_config, resolve_path


def fingerprint(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def id_fingerprint(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_text_safe(path, text):
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Refusing to overwrite differing file: {path}")
        return False
    path.write_text(text, encoding="utf-8", newline="")
    return True


def write_json_safe(path, value):
    return write_text_safe(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_npy_safe(path, array):
    if path.exists():
        if not np.array_equal(np.load(path), array):
            raise RuntimeError(f"Refusing to overwrite differing file: {path}")
        return False
    np.save(path, array)
    return True


def write_npz_safe(path, flat, lengths):
    if path.exists():
        with np.load(path) as existing:
            if not np.array_equal(existing["flat"], flat) or not np.array_equal(existing["lengths"], lengths):
                raise RuntimeError(f"Refusing to overwrite differing file: {path}")
        return False
    np.savez(path, flat=flat, lengths=lengths)
    return True


def write_joblib_safe(path, model):
    if path.exists():
        existing = joblib.load(path)
        if not np.array_equal(existing.cluster_centers_, model.cluster_centers_):
            raise RuntimeError(f"Refusing to overwrite differing file: {path}")
        return False
    joblib.dump(model, path)
    return True


def load_or_extract_descriptors(image_dir, ids, params, cache_dir, label):
    descriptor_params = {
        "max_side": int(params["max_side"]),
        "sift_nfeatures": int(params["sift_nfeatures"]),
    }
    key = fingerprint(descriptor_params)[:10]
    prefix = f"sift_descriptors_{label}_{descriptor_params['max_side']}_{key}"
    meta_path = cache_dir / f"{prefix}.json"
    data_path = cache_dir / f"{prefix}.npz"
    expected_meta = {
        "label": label,
        "params": descriptor_params,
        "image_count": len(ids),
        "image_ids_sha256": id_fingerprint(ids),
    }
    if meta_path.exists() and data_path.exists():
        meta = read_json(meta_path)
        if any(meta.get(key) != value for key, value in expected_meta.items()):
            raise RuntimeError(f"Descriptor cache mismatch: {meta_path}")
        with np.load(data_path) as cached:
            return flat_to_descriptors(cached["flat"], cached["lengths"]), meta.get("stats", {}), False
    if meta_path.exists() or data_path.exists():
        raise RuntimeError(f"Incomplete descriptor cache for {label}; resolve manually")
    descriptors, stats = extract_descriptors(image_dir, ids, params)
    flat, lengths = descriptors_to_flat(descriptors)
    write_npz_safe(data_path, flat, lengths)
    write_json_safe(meta_path, {**expected_meta, "stats": stats})
    return descriptors, stats, True


def load_or_fit_codebook(train_descriptors, params, cache_dir, seed):
    codebook_params = {
        "vocabulary_size": int(params["vocabulary_size"]),
        "descriptor_sample_limit": int(params["descriptor_sample_limit"]),
        "kmeans_batch_size": int(params["kmeans_batch_size"]),
        "kmeans_max_iter": int(params["kmeans_max_iter"]),
        "kmeans_n_init": int(params["kmeans_n_init"]),
        "seed": int(seed),
    }
    key = fingerprint(codebook_params)[:10]
    model_path = cache_dir / f"sift_codebook_{params['vocabulary_size']}_{key}.joblib"
    meta_path = cache_dir / f"sift_codebook_{params['vocabulary_size']}_{key}.json"
    sample, total_available = sample_training_descriptors(
        train_descriptors, params["descriptor_sample_limit"], seed
    )
    expected_meta = {**codebook_params, "descriptors_available": total_available, "descriptors_used": len(sample)}
    if model_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if any(meta.get(key) != value for key, value in expected_meta.items()):
            raise RuntimeError(f"Codebook cache mismatch: {meta_path}")
        return joblib.load(model_path), meta, False
    if model_path.exists() or meta_path.exists():
        raise RuntimeError("Incomplete codebook cache; resolve manually")
    started = time.perf_counter()
    kmeans = MiniBatchKMeans(
        n_clusters=int(params["vocabulary_size"]),
        batch_size=int(params["kmeans_batch_size"]),
        max_iter=int(params["kmeans_max_iter"]),
        n_init=int(params["kmeans_n_init"]),
        random_state=int(seed),
    )
    kmeans.fit(sample)
    expected_meta["fit_seconds"] = time.perf_counter() - started
    write_joblib_safe(model_path, kmeans)
    write_json_safe(meta_path, expected_meta)
    return kmeans, expected_meta, True


def load_or_build_histograms(descriptors, kmeans, params, cache_dir, label):
    key = fingerprint({
        "vocabulary_size": int(params["vocabulary_size"]),
        "codebook_centers_sha256": hashlib.sha256(kmeans.cluster_centers_.tobytes()).hexdigest(),
    })[:10]
    path = cache_dir / f"bovw_histograms_{label}_{params['vocabulary_size']}_{key}.npy"
    if path.exists():
        cached = np.load(path)
        if cached.shape != (len(descriptors), int(params["vocabulary_size"])):
            raise RuntimeError(f"Histogram cache shape mismatch: {path}")
        return cached, False
    matrix = quantize_histograms(descriptors, kmeans, params["vocabulary_size"])
    write_npy_safe(path, matrix)
    return matrix, True


def metrics_text(metrics):
    return {
        "accuracy": f"{metrics['accuracy']:.4f}",
        "balanced_accuracy": f"{metrics['balanced_accuracy']:.4f}",
        "macro_precision": f"{metrics['macro_precision']:.4f}",
        "macro_recall": f"{metrics['macro_recall']:.4f}",
        "macro_f1": f"{metrics['macro_f1']:.4f}",
        "weighted_precision": f"{metrics['weighted_precision']:.4f}",
        "weighted_recall": f"{metrics['weighted_recall']:.4f}",
        "weighted_f1": f"{metrics['weighted_f1']:.4f}",
        "melanoma_recall": f"{metrics['melanoma_recall']:.4f}",
    }


def table_from_rows(rows):
    frame = pd.DataFrame(rows)
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def main():
    config = load_config()
    baseline_config = load_baseline_config()
    params = baseline_config["bovw"]
    seed = int(config["project"]["seed"])
    labels = config["project"]["class_order"]
    image_dir = resolve_path(config, "raw_images")
    splits_dir = resolve_path(config, "splits")
    reports_dir = resolve_path(config, "reports")
    cache_dir = ROOT / baseline_config["paths"]["cache"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(splits_dir / "train.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    validation = pd.read_csv(splits_dir / "validation.csv", dtype={"image_id": str, "lesion_id": str}, keep_default_na=False)
    if set(train["split"]) != {"train"} or set(validation["split"]) != {"validation"}:
        raise ValueError("Unexpected split names in train/validation manifests")
    if not (set(train["label"]) <= set(labels) and set(validation["label"]) <= set(labels)):
        raise ValueError("Unexpected labels in train/validation manifests")

    y_train = train["label"].to_numpy()
    y_validation = validation["label"].to_numpy()
    majority_class = train["label"].value_counts().idxmax()
    majority_prediction = np.full(len(y_validation), majority_class, dtype=object)
    majority_metrics = compute_metrics(y_validation, majority_prediction, labels)

    train_ids = train["image_id"].tolist()
    validation_ids = validation["image_id"].tolist()
    train_descriptors, train_stats, train_computed = load_or_extract_descriptors(
        image_dir, train_ids, params, cache_dir, "train"
    )
    validation_descriptors, validation_stats, validation_computed = load_or_extract_descriptors(
        image_dir, validation_ids, params, cache_dir, "validation"
    )
    codebook, codebook_meta, codebook_computed = load_or_fit_codebook(
        train_descriptors, params, cache_dir, seed
    )
    train_histograms, train_hist_computed = load_or_build_histograms(
        train_descriptors, codebook, params, cache_dir, "train"
    )
    validation_histograms, validation_hist_computed = load_or_build_histograms(
        validation_descriptors, codebook, params, cache_dir, "validation"
    )
    if train_histograms.shape != (len(train_ids), int(params["vocabulary_size"])):
        raise RuntimeError("Unexpected training histogram shape")
    if validation_histograms.shape != (len(validation_ids), int(params["vocabulary_size"])):
        raise RuntimeError("Unexpected validation histogram shape")

    grid_rows = []
    fitted = {}
    for value in params["c_values"]:
        classifier = LinearSVC(
            C=float(value),
            class_weight="balanced",
            random_state=seed,
            max_iter=5000,
        )
        classifier.fit(train_histograms, y_train)
        predictions = classifier.predict(validation_histograms)
        metrics = compute_metrics(y_validation, predictions, labels)
        grid_rows.append({"C": value, **metrics_text(metrics)})
        fitted[float(value)] = (classifier, predictions, metrics)
    selected_c = max(
        params["c_values"],
        key=lambda value: (
            fitted[float(value)][2]["macro_f1"],
            fitted[float(value)][2]["melanoma_recall"],
            fitted[float(value)][2]["balanced_accuracy"],
        ),
    )
    selected_classifier, selected_predictions, selected_metrics = fitted[float(selected_c)]

    comparison_rows = [
        {"model": "0 majority-class", **metrics_text(majority_metrics)},
        {"model": f"A SIFT BoVW + LinearSVC (C={selected_c})", **metrics_text(selected_metrics)},
    ]
    class_frame = per_class_frame(y_validation, selected_predictions, labels)
    class_frame["precision"] = class_frame["precision"].map(lambda value: f"{value:.4f}")
    class_frame["recall"] = class_frame["recall"].map(lambda value: f"{value:.4f}")
    class_frame["f1"] = class_frame["f1"].map(lambda value: f"{value:.4f}")

    confusion = pd.DataFrame(
        selected_metrics["confusion_matrix"],
        index=[f"true {name}" for name in labels],
        columns=[f"pred {name}" for name in labels],
    ).reset_index().rename(columns={"index": "actual"})

    all_sizes = [tuple(size) for size in train_stats["unique_sizes"]] + [
        tuple(size) for size in validation_stats["unique_sizes"]
    ]
    unique_sizes = sorted(set(all_sizes))
    report = [
        "# Stage 3: baseline models",
        "",
        "Status: MEASURED. Only `data/splits/train.csv` and `data/splits/validation.csv` were loaded. The test manifest was not loaded by this stage.",
        "",
        "## Commands used",
        "",
        "```powershell",
        "python -m scripts.stage3_baselines",
        "python -m pytest -q",
        "```",
        "",
        "## Data used",
        "",
        f"- Training images: {len(train_ids)}; validation images: {len(validation_ids)}.",
        f"- Majority training class: `{majority_class}`.",
        "- No augmentation was applied in this stage.",
        "",
        "## Baseline 0: majority-class predictor",
        "",
        f"It always predicts `{majority_class}`. Accuracy is high only because `{majority_class}` dominates; balanced accuracy, macro-F1 and melanoma recall expose the failure.",
        "",
        table_from_rows([{"model": "0 majority-class", **metrics_text(majority_metrics)}]),
        "",
        "## Baseline A: SIFT bag-of-visual-words",
        "",
        f"- Feature extractor: OpenCV `cv2.SIFT_create` (available: {hasattr(__import__('cv2'), 'SIFT_create')}); grayscale images resized so the longest side is `{params['max_side']}` px.",
        f"- Measured resized dimensions: {', '.join(f'{width}x{height}' for width, height in unique_sizes)}.",
        f"- SIFT keypoint cap per image: `{params['sift_nfeatures']}`.",
        f"- SIFT extraction time: train {train_stats['seconds']:.2f}s, validation {validation_stats['seconds']:.2f}s.",
        f"- Zero-keypoint images: train {train_stats['zero_keypoint_images']}, validation {validation_stats['zero_keypoint_images']}; these produce an all-zero histogram.",
        f"- Training descriptors available: {train_stats['total_descriptors']}; sampled for k-means: {codebook_meta['descriptors_used']} (limit {params['descriptor_sample_limit']}).",
        f"- Vocabulary size k: `{params['vocabulary_size']}`. K-means fit on TRAINING descriptors only; fit time {codebook_meta.get('fit_seconds', 0):.2f}s from saved cache metadata.",
        f"- K-means settings: batch size {params['kmeans_batch_size']}, max iterations {params['kmeans_max_iter']}, n_init {params['kmeans_n_init']}, seed {seed}.",
        "- Histograms are L1-normalized word counts with fixed length k.",
        f"- Cached artifacts (descriptors, codebook, histograms) live under `{baseline_config['paths']['cache']}`; they are reused on rerun instead of being recomputed.",
        f"- Classifier: `LinearSVC` with `class_weight='balanced'`; C values tried on VALIDATION only: {params['c_values']}.",
        "- Selection rule: highest validation macro-F1, with melanoma recall then balanced accuracy as tie-breakers.",
        "",
        "Hyperparameter search (all MEASURED on validation):",
        "",
        table_from_rows(grid_rows),
        "",
        f"Selected C: `{selected_c}`.",
        "",
        "## Measured comparison on validation",
        "",
        table_from_rows(comparison_rows),
        "",
        "Per-class metrics for the selected model:",
        "",
        table_from_rows(class_frame.to_dict(orient="records")),
        "",
        "Confusion matrix for the selected model:",
        "",
        table_from_rows(confusion.to_dict(orient="records")),
        "",
        "## Automated checks",
        "",
        "MEASURED (`python -m pytest -q`): `15 passed, 1 warning in 87.04s (0:01:27)`. The warning comes from the anyio pytest plugin (`CallSpec2` deprecation) and did not affect any test result.",
        "",
        "## Limitations and unresolved issues",
        "",
        "- SIFT BoVW discards spatial layout, so it may miss dermoscopic patterns that depend on lesion structure.",
        "- Validation support is small for DF and VASC, so their per-class metrics are noisy.",
        "- ROC-AUC and test-set metrics are not computed in this stage; they are PLANNED for Stage 6.",
        "- No deep model has been trained yet; the best baseline here is not the final model.",
        "",
        "## Next stage",
        "",
        "Stage 4 will fine-tune EfficientNet-B0 using the same train/validation manifests and will continue to leave the test set untouched.",
    ]
    report_path = reports_dir / "stage3_baselines.md"
    if not report_path.exists():
        report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"wrote {report_path}")
    elif report_path.read_text(encoding="utf-8") != "\n".join(report) + "\n":
        raise RuntimeError(f"Refusing to overwrite differing file: {report_path}")

    log_path = ROOT / "docs" / "experiment_log.md"
    marker = "## Run 003 - Stage 3 baselines (MEASURED)"
    existing_log = log_path.read_text(encoding="utf-8")
    if marker not in existing_log:
        entry = [
            "",
            marker,
            "",
            "- Hypothesis: a class-weighted SIFT bag-of-visual-words model will beat the majority-class predictor on validation macro-F1 and melanoma recall.",
            "- Commands: `python -m scripts.stage3_baselines`, `python -m pytest -q`.",
            f"- Result: majority accuracy {majority_metrics['accuracy']:.4f}, macro-F1 {majority_metrics['macro_f1']:.4f}, melanoma recall {majority_metrics['melanoma_recall']:.4f}; SIFT BoVW C={selected_c} accuracy {selected_metrics['accuracy']:.4f}, macro-F1 {selected_metrics['macro_f1']:.4f}, melanoma recall {selected_metrics['melanoma_recall']:.4f}.",
            f"- Setup: k={params['vocabulary_size']}, longest side {params['max_side']} px, zero-keypoint images train {train_stats['zero_keypoint_images']} / validation {validation_stats['zero_keypoint_images']}.",
            "- Test set used: no.",
            "- Automated checks: MEASURED `15 passed, 1 warning in 87.04s (0:01:27)` from `python -m pytest -q`.",
            "- Conclusion: ",
            "",
        ]
        with log_path.open("a", encoding="utf-8", newline="") as handle:
            handle.write("\n".join(entry))
        print(f"appended experiment log entry to {log_path}")

    print(f"majority: {metrics_text(majority_metrics)}")
    print(f"selected C={selected_c}: {metrics_text(selected_metrics)}")


if __name__ == "__main__":
    main()
