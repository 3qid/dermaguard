from pathlib import Path

from streamlit.testing.v1 import AppTest

import dermaguard.app_inference as app_inference

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "app_pages/home.py",
    "app_pages/predict.py",
    "app_pages/methodology.py",
    "app_pages/evaluation.py",
    "app_pages/data_limitations.py",
]


def test_streamlit_app_and_pages_run_without_exception():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run(timeout=30)
    assert not app.exception
    assert app.warning

    for page in PAGES:
        app.switch_page(page).run(timeout=30)
        assert not app.exception


def test_predict_page_shows_setup_error_when_checkpoint_is_missing(monkeypatch):
    monkeypatch.setattr(app_inference, "checkpoint_exists", lambda checkpoint=None: False)
    monkeypatch.setattr(
        app_inference,
        "setup_message",
        lambda checkpoint=None: "Synthetic missing checkpoint message.",
    )

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run(timeout=30)
    app.switch_page("app_pages/predict.py").run(timeout=30)

    assert not app.exception
    assert any("Synthetic missing checkpoint message." in error.value for error in app.error)
