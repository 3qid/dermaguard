import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import ROOT


def load_baseline_config():
    path = ROOT / "configs" / "baselines.yaml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resize_grayscale(path, max_side):
    with Image.open(path) as image:
        gray = image.convert("L")
        gray.thumbnail((int(max_side), int(max_side)), Image.Resampling.LANCZOS)
        return np.asarray(gray, dtype=np.uint8), gray.size


def extract_descriptors(image_dir, image_ids, params):
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError("cv2.SIFT_create is unavailable; use a documented alternative")
    sift = cv2.SIFT_create(nfeatures=int(params["sift_nfeatures"]))
    descriptors = []
    sizes = []
    zero_keypoint_images = 0
    started = time.perf_counter()
    for image_id in image_ids:
        gray, size = resize_grayscale(image_dir / f"{image_id}.jpg", params["max_side"])
        sizes.append(size)
        _, found = sift.detectAndCompute(gray, None)
        if found is None or len(found) == 0:
            zero_keypoint_images += 1
            descriptors.append(np.zeros((0, 128), dtype=np.float32))
        else:
            descriptors.append(np.asarray(found, dtype=np.float32))
    elapsed = time.perf_counter() - started
    stats = {
        "images": len(image_ids),
        "seconds": elapsed,
        "zero_keypoint_images": zero_keypoint_images,
        "unique_sizes": sorted(set(sizes)),
        "total_descriptors": int(sum(len(item) for item in descriptors)),
    }
    return descriptors, stats


def descriptors_to_flat(descriptors):
    lengths = np.asarray([len(item) for item in descriptors], dtype=np.int64)
    if lengths.sum() == 0:
        return np.zeros((0, 128), dtype=np.float32), lengths
    return np.concatenate(descriptors, axis=0).astype(np.float32), lengths


def flat_to_descriptors(flat, lengths):
    if len(flat) == 0:
        return [np.zeros((0, 128), dtype=np.float32) for _ in lengths]
    boundaries = np.cumsum(lengths)[:-1]
    return [part.astype(np.float32) for part in np.split(flat, boundaries)]


def sample_training_descriptors(descriptors, limit, seed):
    rng = np.random.default_rng(int(seed))
    arrays = [item for item in descriptors if len(item) > 0]
    if not arrays:
        raise RuntimeError("No SIFT descriptors were found in training images")
    total = sum(len(item) for item in arrays)
    if total <= limit:
        return np.concatenate(arrays, axis=0).astype(np.float32), total
    per_image = max(1, int(limit) // len(arrays))
    chunks = []
    for array in arrays:
        chosen = rng.choice(len(array), size=min(per_image, len(array)), replace=False)
        chunks.append(array[chosen])
    sampled = np.concatenate(chunks, axis=0).astype(np.float32)
    if len(sampled) > limit:
        chosen = rng.choice(len(sampled), size=int(limit), replace=False)
        sampled = sampled[chosen]
    return sampled, total


def histogram_from_labels(labels, vocabulary_size):
    histogram = np.zeros(int(vocabulary_size), dtype=np.float32)
    if labels is None or len(labels) == 0:
        return histogram
    array = np.asarray(labels, dtype=np.int64)
    np.add.at(histogram, array, 1.0)
    total = histogram.sum()
    if total > 0:
        histogram /= total
    return histogram


def quantize_histograms(descriptors, kmeans, vocabulary_size):
    matrix = np.zeros((len(descriptors), int(vocabulary_size)), dtype=np.float32)
    for index, item in enumerate(descriptors):
        if len(item) == 0:
            continue
        labels = kmeans.predict(item)
        matrix[index] = histogram_from_labels(labels, vocabulary_size)
    return matrix


def compute_metrics(y_true, y_pred, labels, positive_class="MEL"):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)
    positive_true = y_true == positive_class
    positive_pred = y_pred == positive_class
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "melanoma_recall": float(recall_score(positive_true, positive_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def per_class_frame(y_true, y_pred, labels):
    metrics = compute_metrics(y_true, y_pred, labels)
    rows = []
    for index, label in enumerate(labels):
        true_positive = int(metrics["confusion_matrix"][index, index])
        support = int(metrics["confusion_matrix"][index].sum())
        predicted = int(metrics["confusion_matrix"][:, index].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "class": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })
    import pandas as pd
    return pd.DataFrame(rows)
