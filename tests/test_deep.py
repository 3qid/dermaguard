from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from dermaguard.config import ROOT, load_config
from dermaguard.deep import (
    LesionDataset,
    build_model,
    build_transforms,
    compute_class_weights,
    evaluate,
    label_mappings,
    load_checkpoint,
    save_checkpoint,
)
from dermaguard.deep import load_stage4_config


def test_label_mapping_matches_class_order():
    config = load_config()
    label_to_index, index_to_label = label_mappings(config)
    assert len(label_to_index) == 7
    assert label_to_index["MEL"] == 0
    assert index_to_label[label_to_index["NV"]] == "NV"
    assert set(index_to_label.values()) == set(config["project"]["class_order"])


def test_preprocessing_shape_is_fixed():
    stage4 = load_stage4_config()
    transform = build_transforms(stage4, train=False)
    image = Image.new("RGB", (600, 450), color=(120, 80, 60))
    tensor = transform(image)
    assert tensor.shape == (3, 224, 224)
    assert torch.isfinite(tensor).all()
    assert float(tensor.min()) > -3.0
    assert float(tensor.max()) < 3.0


def test_model_output_shape_without_downloading_weights():
    model = build_model(num_classes=7, weights=None)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 7)


def test_class_weights_favor_minority_classes():
    labels = [0] * 80 + [1] * 10 + [2] * 10
    weights, counts = compute_class_weights(labels, 3)
    assert weights.shape == (3,)
    assert counts.tolist() == [80, 10, 10]
    assert weights[0] < weights[1]
    assert torch.isclose(weights[1], weights[2])


def test_checkpoint_roundtrip(tmp_path):
    model = build_model(num_classes=7, weights=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path, model, optimizer, None, scaler,
        {
            "num_classes": 7,
            "class_order": load_config()["project"]["class_order"],
            "metrics": {"macro_f1": 0.1234},
        },
    )
    loaded_model, payload = load_checkpoint(path, device="cpu")
    assert payload["metrics"]["macro_f1"] == 0.1234
    assert payload["num_classes"] == 7
    loaded_model.eval()
    with torch.no_grad():
        assert loaded_model(torch.zeros(1, 3, 224, 224)).shape == (1, 7)


def test_evaluation_returns_expected_shapes(tmp_path):
    config = load_config()
    stage4 = load_stage4_config()
    label_to_index, index_to_label = label_mappings(config)
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for image_id, color in [("ISIC_TEST_1", (10, 20, 30)), ("ISIC_TEST_2", (200, 120, 90))]:
        Image.new("RGB", (600, 450), color=color).save(image_dir / f"{image_id}.jpg")
    manifest = pd.DataFrame({
        "image_id": ["ISIC_TEST_1", "ISIC_TEST_2"],
        "label": ["MEL", "NV"],
    })
    dataset = LesionDataset(manifest, image_dir, label_to_index, build_transforms(stage4, train=False))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
    model = build_model(num_classes=7, weights=None)
    metrics, predictions, truths, ids = evaluate(
        model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), index_to_label, False
    )
    assert len(predictions) == 2
    assert len(truths) == 2
    assert ids == ["ISIC_TEST_1", "ISIC_TEST_2"]
    assert len(metrics["confusion_matrix"]) == 7
    assert "loss" in metrics
