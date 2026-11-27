"""Streamlit application: every page renders and every control works (headless AppTest)."""
import io

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from conftest import ROOT, needs_dataset
from gastrovision.config import DATASET_DIR, DISPLAY_NAMES

PAGES = ["app_pages/home.py", "app_pages/analyze.py", "app_pages/comparison.py", "app_pages/results.py",
         "app_pages/about.py"]


def open_page(page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    if page != PAGES[0]:
        at.switch_page(page)
        at.run()
    return at


def all_markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    at = open_page(page)
    assert not at.exception
    assert not at.error


def test_home_shows_real_results(metrics):
    md = all_markdown(open_page(PAGES[0]))
    assert f"{metrics['models']['cnn']['macro_f1'] * 100:.1f}%" in md
    assert "not medical diagnoses" in md or "not a medical diagnos" in md.lower()


def _upload(at: AppTest, name: str, content: bytes, mime: str) -> AppTest:
    at.file_uploader[0].set_value((name, content, mime))
    return at.run()


@needs_dataset
def test_analyze_upload_real_image_matches_saved_prediction(test_predictions):
    row = test_predictions.sample(1, random_state=7).iloc[0]
    at = open_page("app_pages/analyze.py")
    _upload(at, "frame.jpg", (DATASET_DIR / row.relpath).read_bytes(), "image/jpeg")
    md = all_markdown(at)
    assert not at.exception and not at.error
    assert f'<div class="label">{DISPLAY_NAMES[row.pred_cnn]}</div>' in md
    assert f'<div class="label">{DISPLAY_NAMES[row.pred_svm]}</div>' in md


def test_analyze_png_upload_and_model_selector():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    at = open_page("app_pages/analyze.py")
    _upload(at, "synthetic.png", buf.getvalue(), "image/png")
    md = all_markdown(at)
    assert "MobileNetV2 · transfer learning" in md and "HOG features · Linear SVM" in md
    at.segmented_control(key="model_choice").set_value("MobileNetV2").run()
    md = all_markdown(at)
    assert "MobileNetV2 · transfer learning" in md and "HOG features · Linear SVM" not in md
    at.segmented_control(key="model_choice").set_value("HOG + SVM").run()
    md = all_markdown(at)
    assert "HOG features · Linear SVM" in md and "MobileNetV2 · transfer learning" not in md
    assert not at.exception


def test_analyze_rejects_corrupt_file():
    at = open_page("app_pages/analyze.py")
    _upload(at, "broken.jpg", b"this is not an image", "image/jpeg")
    assert not at.exception
    assert any("could not be read" in e.value for e in at.error)


def test_results_controls():
    at = open_page("app_pages/results.py")
    for model in ("svm", "cnn"):
        at.segmented_control(key="res_model").set_value(model).run()
        for mode in ("Counts", "Row-normalised (recall)"):
            at.radio(key="cm_mode").set_value(mode).run()
            assert not at.exception
    assert len(at.get("download_button")) == 3


def test_comparison_controls():
    at = open_page("app_pages/comparison.py")
    for metric in ("Precision", "Recall", "F1-score"):
        at.segmented_control(key="pc_metric").set_value(metric).run()
        assert not at.exception
