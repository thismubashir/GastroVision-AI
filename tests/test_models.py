"""Saved models: loading, prediction behaviour and consistency with the evaluation report."""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from conftest import needs_dataset
from gastrovision import cnn, hog_svm
from gastrovision.config import CLASSES, CNN_MODEL_PATH, DATASET_DIR, SVM_MODEL_PATH
from gastrovision.inference import classify

RNG_IMG = np.random.default_rng(1).integers(0, 255, (224, 224, 3), dtype=np.uint8)


def test_model_files_exist():
    assert SVM_MODEL_PATH.stat().st_size > 10_000
    assert CNN_MODEL_PATH.stat().st_size > 1_000_000


def test_svm_loads_and_predicts(models):
    pipe, params = models["svm"]
    scores = hog_svm.predict_scores(pipe, params, RNG_IMG)
    assert scores.shape == (len(CLASSES),) and np.isfinite(scores).all()
    assert pipe.named_steps["scaler"].n_features_in_ == hog_svm.hog_features(RNG_IMG, params).size


def test_cnn_loads_and_predicts(models, metrics):
    net = models["cnn"]
    assert not net.training
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # e.g. the former non-writable-array warning
        probs = cnn.predict_proba(net, RNG_IMG)
    assert probs.shape == (len(CLASSES),)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5) and (probs >= 0).all()
    assert sum(p.numel() for p in net.parameters()) == metrics["models"]["cnn"]["n_parameters"]


def test_predictions_are_deterministic(models):
    a = cnn.predict_proba(models["cnn"], RNG_IMG)
    b = cnn.predict_proba(models["cnn"], RNG_IMG)
    assert np.array_equal(a, b)


def test_checkpoint_metadata(metrics):
    _, ckpt = cnn.load_cnn()
    assert ckpt["classes"] == CLASSES
    assert ckpt["selected"]["lr"] == metrics["models"]["cnn"]["hyperparameters"]["lr"]
    _, params, bundle = hog_svm.load_svm()
    assert bundle["classes"] == CLASSES
    assert params.pixels_per_cell == metrics["models"]["svm"]["hyperparameters"]["pixels_per_cell"]


def test_reported_metrics_match_saved_predictions(metrics, test_predictions, manifest):
    """Every headline number in metrics.json is recomputable from the per-image predictions."""
    test_ids = set(manifest.loc[manifest["split"] == "test", "image_id"])
    assert set(test_predictions["image_id"]) == test_ids
    assert len(test_predictions) == metrics["test_images"]
    for key in ("svm", "cnn"):
        m = metrics["models"][key]
        y, p = test_predictions["label"], test_predictions[f"pred_{key}"]
        assert np.isclose(accuracy_score(y, p), m["accuracy"])
        assert np.isclose(f1_score(y, p, average="macro"), m["macro_f1"])
        assert confusion_matrix(y, p, labels=CLASSES).tolist() == m["confusion_matrix"]


@needs_dataset
def test_app_inference_reproduces_test_predictions(models, test_predictions):
    sample = test_predictions.sample(40, random_state=123)
    for r in sample.itertuples():
        with open(DATASET_DIR / r.relpath, "rb") as f:
            out = classify(models, f)
        assert out["cnn"]["label"] == r.pred_cnn
        assert out["svm"]["label"] == r.pred_svm


def test_saved_predictions_table_schema(test_predictions):
    assert list(test_predictions.columns) == ["image_id", "relpath", "label", "pred_svm", "pred_cnn"]
    assert set(test_predictions["pred_cnn"]) <= set(CLASSES)
    assert set(test_predictions["pred_svm"]) <= set(CLASSES)
    assert not test_predictions.isna().any().any()
    assert isinstance(test_predictions, pd.DataFrame)
