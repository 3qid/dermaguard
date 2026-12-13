import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dermaguard.config import load_config
from dermaguard.deep import build_model, label_mappings, load_stage4_config
from dermaguard.tta import (
    VIEW_NAMES,
    MultiViewLesionDataset,
    build_tta_transforms,
    predict_probabilities,
    predictions_with_melanoma_threshold,
)


def _tiny_dataset(tmp_path, count=2):
    image_dir = tmp_path / "images"
    image_dir.mkdir(exist_ok=True)
    for index in range(count):
        Image.new("RGB", (600, 450), color=(30 + index * 70, 90, 140)).save(
            image_dir / f"TA_{index}.jpg"
        )
    config = load_config()
    label_to_index, _ = label_mappings(config)
    manifest = pd.DataFrame({
        "image_id": [f"TA_{index}" for index in range(count)],
        "label": ["MEL", "NV"][:count],
    })
    transforms = build_tta_transforms(load_stage4_config())
    dataset = MultiViewLesionDataset(manifest, image_dir, label_to_index, transforms)
    return dataset, transforms


def test_tta_transforms_have_five_deterministic_views(tmp_path):
    dataset, transforms = _tiny_dataset(tmp_path, count=1)
    assert [name for name, _ in transforms] == list(VIEW_NAMES)
    first, _, _ = dataset[0]
    second, _, _ = dataset[0]
    assert first.shape == (5, 3, 224, 224)
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()


def test_tta_prediction_shape_and_probabilities(tmp_path):
    dataset, _ = _tiny_dataset(tmp_path, count=2)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    model = build_model(num_classes=7, weights=None)
    probabilities, labels, image_ids = predict_probabilities(model, loader, torch.device("cpu"), False)
    assert probabilities.shape == (2, 7)
    assert labels.tolist() == [0, 1]
    assert image_ids == ["TA_0", "TA_1"]
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_tta_predictions_are_deterministic(tmp_path):
    dataset, _ = _tiny_dataset(tmp_path, count=2)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    model = build_model(num_classes=7, weights=None)
    model.eval()
    first, _, _ = predict_probabilities(model, loader, torch.device("cpu"), False)
    second, _, _ = predict_probabilities(model, loader, torch.device("cpu"), False)
    assert np.array_equal(first, second)


def test_melanoma_threshold_rule_changes_only_thresholded_images():
    probabilities = np.array([[0.40, 0.60], [0.20, 0.80]], dtype=np.float32)
    baseline = probabilities.argmax(axis=1)
    thresholded = predictions_with_melanoma_threshold(probabilities, 0, 0.30)
    assert thresholded.tolist() == [0, 1]
    assert baseline.tolist() == [1, 1]
