import io

import numpy as np
import pytest
from PIL import Image

from dermaguard.app_inference import (
    FULL_CLASS_NAMES,
    MAX_UPLOAD_BYTES,
    UploadValidationError,
    load_inference_bundle,
    predict_image,
    validate_upload,
)
from dermaguard.config import load_config
from dermaguard.deep import build_model, get_device, load_stage4_config


def test_predict_image_shape_probabilities_and_class_mapping():
    project = load_config()
    stage4 = load_stage4_config()
    class_order = list(project["project"]["class_order"])
    device = get_device()
    model = build_model(num_classes=len(class_order), weights=None).to(device)
    model.eval()
    bundle = {
        "model": model,
        "device": device,
        "amp": False,
        "stage4": stage4,
        "class_order": class_order,
        "checkpoint": "synthetic",
    }
    image = Image.new("RGB", (128, 128), color=(40, 80, 120))

    result = predict_image(image, bundle=bundle)

    assert result["probabilities"].shape == (len(class_order),)
    assert np.isclose(float(result["probabilities"].sum()), 1.0, atol=1e-6)
    assert 0 <= result["predicted_index"] < len(class_order)
    assert result["predicted_class"] == class_order[result["predicted_index"]]
    assert result["full_name"] == FULL_CLASS_NAMES[result["predicted_class"]]
    assert result["tta"] is False
    assert result["decision_rule"] == "argmax"


def test_validate_upload_accepts_readable_jpg():
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), color=(10, 20, 30)).save(buffer, format="JPEG")
    image = validate_upload("lesion.jpg", "image/jpeg", buffer.getvalue())
    assert image.size == (128, 128)
    assert image.mode == "RGB"


def test_validate_upload_rejects_invalid_inputs():
    with pytest.raises(UploadValidationError):
        validate_upload("lesion.txt", "image/png", b"not an image")

    with pytest.raises(UploadValidationError):
        validate_upload("lesion.png", "application/pdf", b"not an image")

    with pytest.raises(UploadValidationError):
        validate_upload("lesion.png", "image/png", b"")

    with pytest.raises(UploadValidationError):
        validate_upload("lesion.png", "image/png", b"0" * (MAX_UPLOAD_BYTES + 1))

    with pytest.raises(UploadValidationError):
        validate_upload("lesion.png", "image/png", b"not an image")


def test_validate_upload_rejects_low_resolution_image():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buffer, format="PNG")
    with pytest.raises(UploadValidationError):
        validate_upload("lesion.png", "image/png", buffer.getvalue())


def test_missing_checkpoint_raises_setup_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_inference_bundle(checkpoint=tmp_path / "missing.pt")
