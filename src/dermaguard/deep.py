import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .baselines import compute_metrics
from .config import ROOT


def load_stage4_config():
    path = ROOT / "configs" / "stage4.yaml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def label_mappings(config):
    order = list(config["project"]["class_order"])
    return {name: index for index, name in enumerate(order)}, {index: name for index, name in enumerate(order)}


def build_transforms(stage4_config, train):
    image_size = int(stage4_config["model"]["image_size"])
    augment = stage4_config["augmentation"]
    preprocess = stage4_config["preprocessing"]
    operations = [
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR)
    ]
    if train:
        operations.extend([
            transforms.RandomHorizontalFlip(p=float(augment["horizontal_flip"])),
            transforms.RandomVerticalFlip(p=float(augment["vertical_flip"])),
            transforms.RandomRotation(
                degrees=(-int(augment["rotation_degrees"]), int(augment["rotation_degrees"])),
                fill=tuple(augment["rotation_fill"]),
            ),
            transforms.ColorJitter(
                brightness=float(augment["brightness"]),
                contrast=float(augment["contrast"]),
                saturation=float(augment["saturation"]),
                hue=float(augment["hue"]),
            ),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=preprocess["mean"], std=preprocess["std"]),
    ])
    return transforms.Compose(operations)


def build_model(num_classes, weights=None):
    use_weights = EfficientNet_B0_Weights.DEFAULT if weights == "imagenet" else None
    model = efficientnet_b0(weights=use_weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, int(num_classes))
    return model


def freeze_features(model):
    for parameter in model.features.parameters():
        parameter.requires_grad_(False)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)


def unfreeze_last_blocks(model, count):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = list(model.features.children())
    for block in blocks[-int(count):]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)


def trainable_parameters(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


class LesionDataset(Dataset):
    def __init__(self, manifest, image_dir, label_to_index, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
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
            if self.transform is not None:
                image = self.transform(image)
        return image, label, image_id


def compute_class_weights(labels, num_classes):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=int(num_classes)).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = len(labels) / (float(num_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32), counts


def autocast_context(device, enabled):
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        enabled=bool(enabled and device.type == "cuda"),
    )


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp, gradient_clip):
    model.train()
    total_loss = 0.0
    total_examples = 0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        if gradient_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters(model), float(gradient_clip))
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(labels)
        total_examples += len(labels)
    return total_loss / total_examples


def evaluate(model, loader, criterion, device, inverse_mapping, amp):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    true_labels = []
    predicted_labels = []
    image_ids = []
    with torch.no_grad():
        for images, labels, ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            with autocast_context(device, amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)
            total_loss += float(loss.detach()) * len(labels)
            total_examples += len(labels)
            true_labels.extend(inverse_mapping[int(value)] for value in labels.cpu().numpy())
            predicted_labels.extend(inverse_mapping[int(value)] for value in predictions.cpu().numpy())
            image_ids.extend(ids)
    metrics = compute_metrics(true_labels, predicted_labels, list(inverse_mapping.values()))
    metrics["confusion_matrix"] = metrics["confusion_matrix"].tolist()
    metrics["loss"] = total_loss / total_examples
    return metrics, predicted_labels, true_labels, image_ids


def peak_memory_gb():
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024 ** 3)


def model_size_mb(model):
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) / (1024 ** 2)


def save_checkpoint(path, model, optimizer, scheduler, scaler, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        **payload,
    }, path)


def load_checkpoint(path, device=None):
    device = get_device() if device is None else torch.device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    num_classes = int(checkpoint["num_classes"])
    model = build_model(num_classes, weights=None)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint
