import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gastrovision.config import DATA_DIR, DATASET_DIR, METRICS_PATH, REPORTS_DIR  # noqa: E402

needs_dataset = pytest.mark.skipif(not DATASET_DIR.exists(), reason="Kvasir images not downloaded")


@pytest.fixture(scope="session")
def manifest() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "manifest.csv")


@pytest.fixture(scope="session")
def metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


@pytest.fixture(scope="session")
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "test_predictions.csv")


@pytest.fixture(scope="session")
def models():
    from gastrovision.inference import load_models

    return load_models()
