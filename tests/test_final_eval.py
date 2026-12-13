import json

import numpy as np
import torch
from PIL import Image

from dermaguard.deep import build_model, get_device
from dermaguard.final_eval import (
    GradCAM,
    bootstrap_ci,
    expected_calibration_error,
    heatmap_diagnostics,
    make_montage,
    overlay_heatmap,
    single_view_tensor,
    top_confusions,
)
from dermaguard.deep import load_stage4_config


def test_bootstrap_ci_is_deterministic_and_bounded():
    truth = np.array([0, 1] * 10, dtype=np.int64)
    predicted = truth.copy()
    first = bootstrap_ci(truth, predicted, 2, n_resamples=50, seed=7)
    second = bootstrap_ci(truth, predicted, 2, n_resamples=50, seed=7)
    assert first == second
    for interval in first.values():
        assert 0.0 <= interval["lower"] <= interval["upper"] <= 1.0


def test_expected_calibration_error_is_zero_for_perfect_one_hot_probabilities():
    probabilities = np.eye(3, dtype=np.float64)
    truth = np.array([0, 1, 2])
    assert expected_calibration_error(probabilities, truth) == 0.0


def test_gradcam_shape_and_montage_are_valid():
    stage4 = load_stage4_config()
    model = build_model(num_classes=7, weights=None).to(get_device())
    image = Image.new("RGB", (600, 450), color=(120, 90, 70))
    tensor = single_view_tensor(image, stage4).unsqueeze(0).to(get_device())
    gradcam = GradCAM(model, model.features[-1])
    try:
        heatmap, class_index, logits = gradcam(tensor)
    finally:
        gradcam.close()
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()
    assert 0 <= class_index < 7
    assert logits.shape == (1, 7)
    overlay = overlay_heatmap(image, heatmap)
    montage = make_montage([(overlay, "test")], columns=1)
    assert montage.size == (224, 252)


def test_heatmap_diagnostics_detects_border_concentration():
    border_heatmap = np.zeros((20, 20), dtype=np.float32)
    border_heatmap[0, :] = 1.0
    diagnostics = heatmap_diagnostics(border_heatmap, threshold=0.7)
    assert diagnostics["border_high_fraction"] == 1.0
    assert diagnostics["center_high_fraction"] == 0.0


def test_top_confusions_ignores_diagonal_and_sorts():
    matrix = np.array([[10, 3, 1], [2, 20, 4], [0, 5, 6]])
    rows = top_confusions(matrix, ["A", "B", "C"], limit=3)
    assert rows[0] == {"true": "C", "predicted": "B", "count": 5}
    assert all(row["true"] != row["predicted"] for row in rows)


def test_write_json_serializes_numpy_types(tmp_path):
    from scripts.stage6_final import write_json

    payload = {
        "matrix": np.array([[1, 2], [3, 4]], dtype=np.int64),
        "score": np.float32(0.5),
        "count": np.int64(7),
        "nested": [np.array([1.0, 2.0], dtype=np.float64)],
    }
    path = tmp_path / "results.json"
    write_json(path, payload)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "matrix": [[1, 2], [3, 4]],
        "score": 0.5,
        "count": 7,
        "nested": [[1.0, 2.0]],
    }
