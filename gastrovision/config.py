"""Central configuration: paths, class names and fixed preprocessing constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = RAW_DIR / "kvasir-dataset-v2"
CACHE_DIR = DATA_DIR / "cache"
SPLIT_DIR = DATA_DIR / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_URL = "https://datasets.simula.no/downloads/kvasir/kvasir-dataset-v2.zip"
DATASET_HOME = "https://datasets.simula.no/kvasir/"

# Folder names of the official Kvasir v2 release (sorted -> class index).
CLASSES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

DISPLAY_NAMES = {
    "dyed-lifted-polyps": "Dyed lifted polyp",
    "dyed-resection-margins": "Dyed resection margin",
    "esophagitis": "Esophagitis",
    "normal-cecum": "Normal cecum",
    "normal-pylorus": "Normal pylorus",
    "normal-z-line": "Normal Z-line",
    "polyps": "Polyp",
    "ulcerative-colitis": "Ulcerative colitis",
}

CLASS_GROUPS = {
    "dyed-lifted-polyps": "Polyp removal",
    "dyed-resection-margins": "Polyp removal",
    "esophagitis": "Pathological finding",
    "normal-cecum": "Anatomical landmark",
    "normal-pylorus": "Anatomical landmark",
    "normal-z-line": "Anatomical landmark",
    "polyps": "Pathological finding",
    "ulcerative-colitis": "Pathological finding",
}

SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / validation / test

# Every image is resized once to this square size (PIL bilinear) and the
# identical function is used at inference time in the web app.
IMAGE_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SVM_MODEL_PATH = MODELS_DIR / "hog_linear_svm.joblib"
CNN_MODEL_PATH = MODELS_DIR / "mobilenetv2_kvasir.pt"
METRICS_PATH = REPORTS_DIR / "metrics.json"
