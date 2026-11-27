"""Evaluation of both models on the identical held-out test split."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import CLASSES, DISPLAY_NAMES, FIGURES_DIR, METRICS_PATH, REPORTS_DIR  # noqa: E402


def summarize(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASSES)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "n_test": int(len(y_true)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist(),
        "per_class": [
            {"class": c, "precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sc[i])}
            for i, c in enumerate(CLASSES)
        ],
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant pairs (A right/B wrong vs A wrong/B right)."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "both_right": int(np.sum(a_ok & b_ok)),
            "both_wrong": int(np.sum(~a_ok & ~b_ok)), "p_value": float(p)}


def plot_confusion(cm, title: str, path, cmap="Blues") -> None:
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True)
    labels = [DISPLAY_NAMES[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "#1d1f21")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def time_cpu_inference(fn, images, n: int = 50) -> float:
    """Median single-image latency (ms) on the current CPU, preprocessing excluded."""
    fn(images[0])  # warm-up
    times = []
    for i in range(min(n, len(images))):
        t0 = time.perf_counter()
        fn(images[i])
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def write_reports(df: pd.DataFrame, preds: dict, extra: dict) -> dict:
    """preds: {model_key: {"name": str, "y_pred": array, ...}} on the test split."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y = test["label_idx"].to_numpy()

    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "test_images": int(len(test)), "classes": CLASSES, "models": {}}
    pred_table = test[["image_id", "relpath", "label"]].copy()
    for key, info in preds.items():
        m = summarize(y, info["y_pred"])
        m.update({k: v for k, v in info.items() if k not in ("y_pred",)})
        out["models"][key] = m
        pd.DataFrame(m["per_class"]).to_csv(REPORTS_DIR / f"per_class_{key}.csv", index=False)
        plot_confusion(m["confusion_matrix"], f"{info['name']} — test set (n={len(y)})",
                       FIGURES_DIR / f"confusion_{key}.png")
        pred_table[f"pred_{key}"] = [CLASSES[i] for i in info["y_pred"]]
    keys = list(preds)
    if len(keys) == 2:
        out["mcnemar"] = {"model_a": keys[0], "model_b": keys[1],
                          **mcnemar(y, preds[keys[0]]["y_pred"], preds[keys[1]]["y_pred"])}
    out.update(extra)
    pred_table.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    METRICS_PATH.write_text(json.dumps(out, indent=2))
    return out
