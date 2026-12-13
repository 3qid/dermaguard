from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .config import ROOT, load_config
from .deep import (
    autocast_context,
    build_transforms,
    get_device,
    label_mappings,
    load_checkpoint,
    load_stage4_config,
)

CHECKPOINT_RELATIVE_PATH = Path("models") / "stage4" / "b0_s42_224_run01" / "best.pt"
LOW_CONFIDENCE_THRESHOLD = 0.50
LOW_CONFIDENCE_THRESHOLD_SOURCE = (
    "simple documented value of 0.50 selected before app use; it was not chosen from test data"
)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MIN_IMAGE_SIZE = (64, 64)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
FULL_CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic nevus",
    "BCC": "Basal cell carcinoma",
    "AKIEC": "Actinic keratosis / intraepithelial carcinoma",
    "BKL": "Benign keratosis-like lesion",
    "DF": "Dermatofibroma",
    "VASC": "Vascular lesion",
}


class UploadValidationError(ValueError):
    pass


def resolve_checkpoint_path(checkpoint=None):
    return Path(checkpoint) if checkpoint is not None else ROOT / CHECKPOINT_RELATIVE_PATH


def checkpoint_exists(checkpoint=None):
    return resolve_checkpoint_path(checkpoint).is_file()


def setup_message(checkpoint=None):
    return (
        f"Checkpoint not found at {resolve_checkpoint_path(checkpoint)}. "
        f"Place the trained Stage 4 checkpoint at {CHECKPOINT_RELATIVE_PATH} before using Predict."
    )


def validate_upload(filename, content_type, payload):
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise UploadValidationError("Only JPG and PNG files are accepted.")

    normalized_type = (content_type or "").split(";")[0].strip().lower()
    if normalized_type and normalized_type not in ALLOWED_MIME_TYPES:
        raise UploadValidationError("The uploaded file type is not JPG or PNG.")

    if not payload:
        raise UploadValidationError("The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise UploadValidationError("The uploaded file is larger than 10 MB.")

    try:
        with Image.open(BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(BytesIO(payload)) as source:
            source.load()
            width, height = source.size
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise UploadValidationError("The uploaded file is not a readable image.") from error

    if width < MIN_IMAGE_SIZE[0] or height < MIN_IMAGE_SIZE[1]:
        raise UploadValidationError(
            f"The image must be at least {MIN_IMAGE_SIZE[0]} by {MIN_IMAGE_SIZE[1]} pixels."
        )
    return image


def load_inference_bundle(checkpoint=None, device=None):
    checkpoint_file = resolve_checkpoint_path(checkpoint)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(setup_message(checkpoint))

    project = load_config()
    stage4 = load_stage4_config()
    class_order = list(project["project"]["class_order"])
    _, index_to_label = label_mappings(project)
    if any(index_to_label[index] != name for index, name in enumerate(class_order)):
        raise RuntimeError("Project class order is inconsistent.")

    target_device = get_device() if device is None else torch.device(device)
    model, checkpoint_payload = load_checkpoint(checkpoint_file, target_device)
    if list(checkpoint_payload["class_order"]) != class_order:
        raise RuntimeError("Checkpoint labels do not match project config.")

    model.eval()
    amp = bool(stage4["training"]["amp"] and target_device.type == "cuda")
    return {
        "model": model,
        "device": target_device,
        "amp": amp,
        "project": project,
        "stage4": stage4,
        "class_order": class_order,
        "checkpoint": str(checkpoint_file),
    }


def predict_image(image, bundle=None, checkpoint=None, low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD):
    if bundle is None:
        bundle = load_inference_bundle(checkpoint=checkpoint)

    model = bundle["model"]
    device = bundle["device"]
    stage4 = bundle["stage4"]
    class_order = list(bundle["class_order"])
    transform = build_transforms(stage4, train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad(), autocast_context(device, bundle["amp"]):
        logits = model(tensor)
    probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()[0].astype(np.float64)
    predicted_index = int(probabilities.argmax())
    confidence = float(probabilities[predicted_index])
    predicted_class = class_order[predicted_index]
    return {
        "probabilities": probabilities,
        "predicted_index": predicted_index,
        "predicted_class": predicted_class,
        "full_name": FULL_CLASS_NAMES[predicted_class],
        "confidence": confidence,
        "low_confidence": confidence < float(low_confidence_threshold),
        "low_confidence_threshold": float(low_confidence_threshold),
        "threshold_source": LOW_CONFIDENCE_THRESHOLD_SOURCE,
        "class_order": class_order,
        "device": str(device),
        "checkpoint": bundle["checkpoint"],
        "tta": False,
        "decision_rule": "argmax",
    }
