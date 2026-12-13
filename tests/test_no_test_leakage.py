from pathlib import Path

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from dermaguard.app_inference import predict_image
from dermaguard.config import load_config
from dermaguard.deep import build_model, get_device, load_stage4_config

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE_FILES = [
    ROOT / "streamlit_app.py",
    ROOT / "src" / "dermaguard" / "app_inference.py",
    *sorted((ROOT / "app_pages").glob("*.py")),
]
APP_PAGES = [
    "app_pages/home.py",
    "app_pages/predict.py",
    "app_pages/methodology.py",
    "app_pages/evaluation.py",
    "app_pages/data_limitations.py",
]


def points_to_test_csv(value):
    return "data/splits/test.csv" in str(value).replace("\\", "/")


def test_app_and_inference_never_load_test_csv(monkeypatch):
    for source in APP_SOURCE_FILES:
        text = source.read_text(encoding="utf-8")
        assert "test.csv" not in text
        assert "read_csv" not in text

    original_read_csv = pd.read_csv
    original_path_open = Path.open

    def guarded_read_csv(*args, **kwargs):
        candidates = list(args)
        candidates.extend(kwargs[name] for name in ("path", "filepath_or_buffer") if name in kwargs)
        if any(points_to_test_csv(candidate) for candidate in candidates):
            raise AssertionError("App or inference attempted to load data/splits/test.csv")
        return original_read_csv(*args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        if points_to_test_csv(self):
            raise AssertionError("App or inference attempted to open data/splits/test.csv")
        return original_path_open(self, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    monkeypatch.setattr(Path, "open", guarded_path_open)

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run(timeout=30)
    assert not app.exception
    for page in APP_PAGES:
        app.switch_page(page).run(timeout=30)
        assert not app.exception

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
    result = predict_image(Image.new("RGB", (128, 128), color=(10, 20, 30)), bundle=bundle)
    assert len(result["probabilities"]) == len(class_order)
