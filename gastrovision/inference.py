"""Lightweight CPU inference for the web application (no training dependencies)."""
from __future__ import annotations

import numpy as np
import torch

from . import cnn, hog_svm
from .config import CLASSES, CNN_MODEL_PATH, SVM_MODEL_PATH
from .preprocessing import prepare

torch.set_num_threads(2)


def models_available() -> bool:
    return SVM_MODEL_PATH.exists() and CNN_MODEL_PATH.exists()


def load_models():
    svm_pipe, hog_params, _ = hog_svm.load_svm()
    net, _ = cnn.load_cnn(device="cpu")
    return {"svm": (svm_pipe, hog_params), "cnn": net}


def classify(models: dict, source) -> dict:
    """Uploaded file -> predictions from both models."""
    img = prepare(source)
    probs = cnn.predict_proba(models["cnn"], img)
    scores = hog_svm.predict_scores(*models["svm"], img)
    return {
        "image": img,
        "cnn": {"label": CLASSES[int(np.argmax(probs))], "probs": probs},
        "svm": {"label": CLASSES[int(np.argmax(scores))], "scores": scores},
    }
