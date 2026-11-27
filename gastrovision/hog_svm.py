"""Model 1: Histogram of Oriented Gradients features + Linear SVM."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import CLASSES, SEED, SVM_MODEL_PATH


@dataclass(frozen=True)
class HogParams:
    image_size: int = 128          # grayscale image side fed to HOG
    orientations: int = 9
    pixels_per_cell: int = 16
    cells_per_block: int = 2
    block_norm: str = "L2-Hys"


def hog_features(img_rgb: np.ndarray, p: HogParams) -> np.ndarray:
    """uint8 RGB (224x224x3, from preprocessing.prepare) -> 1-D float32 HOG vector."""
    gray = Image.fromarray(img_rgb).convert("L").resize((p.image_size, p.image_size), Image.BILINEAR)
    g = np.asarray(gray, dtype=np.float32) / 255.0
    return hog(
        g,
        orientations=p.orientations,
        pixels_per_cell=(p.pixels_per_cell, p.pixels_per_cell),
        cells_per_block=(p.cells_per_block, p.cells_per_block),
        block_norm=p.block_norm,
        feature_vector=True,
    ).astype(np.float32)


def extract_hog(images: np.ndarray, idx: np.ndarray, p: HogParams, workers: int = 8) -> np.ndarray:
    with ThreadPoolExecutor(workers) as ex:
        feats = list(ex.map(lambda i: hog_features(np.asarray(images[i]), p), idx))
    return np.stack(feats)


def make_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(C=C, dual="auto", max_iter=20000, random_state=SEED)),
    ])


def tune_and_train(images, df, grid_ppc=(8, 16), grid_C=(1e-4, 1e-3, 1e-2, 1e-1), log=print):
    """Grid search on the validation split (models fitted on training split only).
    Returns the best fitted pipeline, its HOG params and the full search table."""
    tr = df.index[df["split"] == "train"].to_numpy()
    va = df.index[df["split"] == "val"].to_numpy()
    y_tr, y_va = df.loc[tr, "label_idx"].to_numpy(), df.loc[va, "label_idx"].to_numpy()

    results, best = [], None
    for ppc in grid_ppc:
        p = HogParams(pixels_per_cell=ppc)
        t0 = time.time()
        X_tr, X_va = extract_hog(images, tr, p), extract_hog(images, va, p)
        log(f"HOG ppc={ppc}: {X_tr.shape[1]} features, extracted in {time.time() - t0:.1f}s")
        for C in grid_C:
            t0 = time.time()
            pipe = make_pipeline(C).fit(X_tr, y_tr)
            pred = pipe.predict(X_va)
            row = {
                "pixels_per_cell": ppc, "n_features": X_tr.shape[1], "C": C,
                "val_accuracy": accuracy_score(y_va, pred),
                "val_macro_f1": f1_score(y_va, pred, average="macro"),
                "fit_seconds": round(time.time() - t0, 1),
            }
            results.append(row)
            log(f"  C={C:<8g} val_acc={row['val_accuracy']:.4f} val_macroF1={row['val_macro_f1']:.4f} "
                f"({row['fit_seconds']}s)")
            if best is None or row["val_macro_f1"] > best[0]["val_macro_f1"]:
                best = (row, pipe, p)
    return best[1], best[2], results


def save_svm(pipe: Pipeline, p: HogParams, search: list, train_seconds: float, path=SVM_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "hog_params": asdict(p), "classes": CLASSES, "search": search,
                 "train_seconds": train_seconds}, path, compress=3)


def load_svm(path=SVM_MODEL_PATH):
    bundle = joblib.load(path)
    return bundle["pipeline"], HogParams(**bundle["hog_params"]), bundle


def predict_scores(pipe: Pipeline, p: HogParams, img_rgb: np.ndarray) -> np.ndarray:
    """One preprocessed image -> SVM decision scores (one per class; not probabilities)."""
    return pipe.decision_function(hog_features(img_rgb, p)[None, :])[0]
