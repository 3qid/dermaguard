from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms


def to_plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return to_plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def bootstrap_ci(y_true, y_pred, num_classes, n_resamples=2000, seed=42, melanoma_index=0):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    count = len(y_true)
    samples = []
    for _ in range(int(n_resamples)):
        indices = rng.integers(0, count, size=count)
        true_batch = y_true[indices]
        pred_batch = y_pred[indices]
        matrix = np.bincount(
            true_batch * int(num_classes) + pred_batch,
            minlength=int(num_classes) * int(num_classes),
        ).reshape(int(num_classes), int(num_classes))
        supports = matrix.sum(axis=1).astype(np.float64)
        predicted = matrix.sum(axis=0).astype(np.float64)
        diagonal = np.diag(matrix).astype(np.float64)
        precision = np.divide(diagonal, predicted, out=np.zeros_like(diagonal), where=predicted > 0)
        recall = np.divide(diagonal, supports, out=np.zeros_like(diagonal), where=supports > 0)
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(diagonal),
            where=(precision + recall) > 0,
        )
        samples.append([
            float(f1.mean()),
            float(recall.mean()),
            float(recall[melanoma_index]),
            *[float(value) for value in recall],
        ])
    array = np.asarray(samples, dtype=np.float64)
    lower, upper = np.percentile(array, [2.5, 97.5], axis=0)
    names = ["macro_f1", "balanced_accuracy", "melanoma_recall"] + [
        f"class_recall_{index}" for index in range(int(num_classes))
    ]
    return {
        name: {"lower": float(lower[index]), "upper": float(upper[index])}
        for index, name in enumerate(names)
    }


def reliability_bins(probabilities, true_indices, n_bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    true_indices = np.asarray(true_indices, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == true_indices).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows = []
    total = len(confidence)
    for index in range(int(n_bins)):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (confidence >= lower) & (confidence < upper if index < int(n_bins) - 1 else confidence <= upper)
        if mask.any():
            rows.append({
                "lower": float(lower),
                "upper": float(upper),
                "count": int(mask.sum()),
                "confidence": float(confidence[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            })
    return rows


def expected_calibration_error(probabilities, true_indices, n_bins=15):
    total = len(np.asarray(true_indices))
    ece = 0.0
    for row in reliability_bins(probabilities, true_indices, n_bins):
        ece += (row["count"] / total) * abs(row["confidence"] - row["accuracy"])
    return float(ece)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(self, input_tensor, class_index=None):
        self.model.eval()
        self.activations = None
        self.gradients = None
        output = self.model(input_tensor)
        if class_index is None:
            class_index = int(output.argmax(dim=1).item())
        score = output[:, int(class_index)].sum()
        self.model.zero_grad(set_to_none=True)
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * self.activations).sum(dim=1)
        heatmap = F.relu(heatmap)[0]
        minimum = heatmap.min()
        maximum = heatmap.max()
        heatmap = (heatmap - minimum) / (maximum - minimum + 1e-8)
        heatmap = F.interpolate(
            heatmap.unsqueeze(0).unsqueeze(0),
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return heatmap.detach().cpu().numpy(), int(class_index), output.detach().cpu()


def overlay_heatmap(image, heatmap, alpha=0.5):
    import matplotlib

    size = (heatmap.shape[1], heatmap.shape[0])
    base = np.asarray(image.convert("RGB").resize(size), dtype=np.float32) / 255.0
    colormap = matplotlib.colormaps["jet"]
    heat = colormap(heatmap)[:, :, :3].astype(np.float32)
    blended = (1.0 - float(alpha)) * base + float(alpha) * heat
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8))


def make_montage(panels, columns=2, panel_width=224, panel_height=252):
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * panel_width, rows * panel_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for index, (image, title) in enumerate(panels):
        x = (index % columns) * panel_width
        y = (index // columns) * panel_height
        canvas.paste(image.resize((panel_width, panel_width)), (x, y))
        draw.text((x + 4, y + panel_width + 4), title, fill=(0, 0, 0))
    return canvas


def heatmap_diagnostics(heatmap, threshold=0.7, border_fraction=0.1):
    mask = heatmap >= float(threshold)
    height, width = mask.shape
    total = int(mask.sum())
    if total == 0:
        return {"high_saliency_pixels": 0, "border_high_fraction": 0.0, "center_high_fraction": 0.0}
    border_width = max(1, int(width * float(border_fraction)))
    border_height = max(1, int(height * float(border_fraction)))
    border = np.zeros_like(mask, dtype=bool)
    border[:border_height, :] = True
    border[-border_height:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True
    center = np.zeros_like(mask, dtype=bool)
    center[height // 4:(3 * height) // 4, width // 4:(3 * width) // 4] = True
    return {
        "high_saliency_pixels": total,
        "border_high_fraction": float((mask & border).sum() / total),
        "center_high_fraction": float((mask & center).sum() / total),
    }


def top_confusions(matrix, class_order, limit=10):
    matrix = np.asarray(matrix)
    rows = []
    for true_index, true_name in enumerate(class_order):
        for predicted_index, predicted_name in enumerate(class_order):
            if true_index == predicted_index:
                continue
            rows.append({
                "true": true_name,
                "predicted": predicted_name,
                "count": int(matrix[true_index, predicted_index]),
            })
    rows.sort(key=lambda row: (-row["count"], row["true"], row["predicted"]))
    return rows[:int(limit)]


def single_view_tensor(image, stage4_config):
    size = int(stage4_config["model"]["image_size"])
    preprocess = stage4_config["preprocessing"]
    pipeline = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=preprocess["mean"], std=preprocess["std"]),
    ])
    return pipeline(image.convert("RGB"))
