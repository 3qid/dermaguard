from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .baselines import compute_metrics, per_class_frame
from .deep import autocast_context


VIEW_NAMES = (
    "original",
    "horizontal_flip",
    "vertical_flip",
    "rotate_plus_10",
    "rotate_minus_10",
)


def build_tta_transforms(stage4_config):
    image_size = int(stage4_config["model"]["image_size"])
    rotation = int(stage4_config["augmentation"]["rotation_degrees"])
    fill = tuple(stage4_config["augmentation"]["rotation_fill"])
    preprocess = stage4_config["preprocessing"]
    resize = transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR)
    tensorize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=preprocess["mean"], std=preprocess["std"]),
    ])

    def rotate(angle):
        def apply(image):
            return transforms.functional.rotate(
                image, angle, interpolation=transforms.InterpolationMode.BILINEAR, expand=False, fill=fill
            )
        return apply

    operations = {
        "original": lambda image: image,
        "horizontal_flip": transforms.functional.hflip,
        "vertical_flip": transforms.functional.vflip,
        "rotate_plus_10": rotate(rotation),
        "rotate_minus_10": rotate(-rotation),
    }
    return [
        (name, transforms.Compose([resize, transforms.Lambda(operations[name]), tensorize]))
        for name in VIEW_NAMES
    ]


class MultiViewLesionDataset(Dataset):
    def __init__(self, manifest, image_dir, label_to_index, transform_pairs):
        self.image_dir = Path(image_dir)
        self.transform_pairs = list(transform_pairs)
        self.samples = []
        for row in manifest.itertuples(index=False):
            if row.label not in label_to_index:
                raise ValueError(f"Unknown label in manifest: {row.label}")
            self.samples.append((f"{row.image_id}.jpg", label_to_index[row.label], row.image_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        filename, label, image_id = self.samples[index]
        with Image.open(self.image_dir / filename) as image:
            image = image.convert("RGB")
            views = torch.stack([transform(image) for _, transform in self.transform_pairs], dim=0)
        return views, label, image_id


def predict_probabilities(model, loader, device, amp):
    model.eval()
    probability_batches = []
    labels = []
    image_ids = []
    with torch.no_grad():
        for views, batch_labels, batch_ids in loader:
            batch_size, view_count, channels, height, width = views.shape
            flat = views.reshape(batch_size * view_count, channels, height, width)
            flat = flat.to(device, non_blocking=device.type == "cuda")
            with autocast_context(device, amp):
                logits = model(flat)
            probabilities = torch.softmax(logits.float(), dim=1)
            probabilities = probabilities.reshape(batch_size, view_count, -1).mean(dim=1)
            probability_batches.append(probabilities.cpu())
            labels.extend(int(value) for value in batch_labels)
            image_ids.extend(batch_ids)
    if not probability_batches:
        raise RuntimeError("Empty validation loader")
    return torch.cat(probability_batches, dim=0).numpy(), np.asarray(labels, dtype=np.int64), image_ids


def metrics_from_predictions(true_indices, predicted_indices, index_to_label):
    y_true = [index_to_label[int(value)] for value in true_indices]
    y_pred = [index_to_label[int(value)] for value in predicted_indices]
    metrics = compute_metrics(y_true, y_pred, list(index_to_label.values()))
    metrics["confusion_matrix"] = metrics["confusion_matrix"].tolist()
    frame = per_class_frame(y_true, y_pred, list(index_to_label.values()))
    return metrics, frame


def evaluate_probabilities(probabilities, true_indices, index_to_label):
    predictions = probabilities.argmax(axis=1)
    return metrics_from_predictions(true_indices, predictions, index_to_label)


def class_precision(metrics, class_index):
    matrix = np.asarray(metrics["confusion_matrix"])
    predicted = int(matrix[:, class_index].sum())
    if predicted == 0:
        return 0.0
    return float(matrix[class_index, class_index] / predicted)


def predictions_with_melanoma_threshold(probabilities, melanoma_index, threshold):
    baseline = probabilities.argmax(axis=1)
    non_melanoma = probabilities.copy()
    non_melanoma[:, melanoma_index] = -np.inf
    fallback = non_melanoma.argmax(axis=1)
    trigger = probabilities[:, melanoma_index] >= float(threshold)
    predictions = baseline.copy()
    predictions[trigger] = melanoma_index
    predictions[~trigger] = fallback[~trigger]
    return predictions


def threshold_tradeoff(probabilities, true_indices, index_to_label, thresholds, melanoma_index=0):
    rows = []
    for threshold in thresholds:
        predictions = predictions_with_melanoma_threshold(probabilities, melanoma_index, threshold)
        metrics, _ = metrics_from_predictions(true_indices, predictions, index_to_label)
        rows.append({
            "threshold": float(threshold),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "melanoma_precision": class_precision(metrics, melanoma_index),
            "melanoma_recall": float(metrics["melanoma_recall"]),
        })
    return rows


def choose_melanoma_threshold(rows, tta_metrics, melanoma_precision, recall_gain=0.05, precision_drop=0.02, f1_drop=0.01):
    eligible = [
        row for row in rows
        if row["melanoma_recall"] >= tta_metrics["melanoma_recall"] + recall_gain
        and row["melanoma_precision"] >= melanoma_precision - precision_drop
        and row["macro_f1"] >= tta_metrics["macro_f1"] - f1_drop
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda row: (row["melanoma_recall"], row["macro_f1"], -row["threshold"]))
