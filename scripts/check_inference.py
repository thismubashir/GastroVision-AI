"""Deployment check: CPU inference through the exact code path used by the web app.

* loads both models the way the app does (gastrovision.inference)
* classifies N original test JPEGs read from disk
* compares with the predictions saved during evaluation (reports/test_predictions.csv)
* reports latency and peak resident memory

Usage:  python scripts/check_inference.py [N]
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

proc = psutil.Process(os.getpid())
rss = lambda: proc.memory_info().rss / 2**20  # noqa: E731
print(f"RSS at start: {rss():.0f} MiB")

from gastrovision.config import DATASET_DIR, REPORTS_DIR  # noqa: E402
from gastrovision.inference import classify, load_models  # noqa: E402

print(f"RSS after imports: {rss():.0f} MiB")
t0 = time.perf_counter()
models = load_models()
print(f"Models loaded in {time.perf_counter() - t0:.2f}s; RSS {rss():.0f} MiB")

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv").sample(n, random_state=0)
times, agree_cnn, agree_svm, peak = [], 0, 0, rss()
for r in preds.itertuples():
    t0 = time.perf_counter()
    with open(DATASET_DIR / r.relpath, "rb") as f:
        out = classify(models, f)
    times.append((time.perf_counter() - t0) * 1000)
    agree_cnn += out["cnn"]["label"] == r.pred_cnn
    agree_svm += out["svm"]["label"] == r.pred_svm
    peak = max(peak, rss())

print(f"Images: {n}")
print(f"Agreement with saved test predictions: MobileNetV2 {agree_cnn}/{n}, HOG+SVM {agree_svm}/{n}")
print(f"End-to-end latency per image (decode + resize + both models): median {np.median(times):.0f} ms, "
      f"p95 {np.percentile(times, 95):.0f} ms")
print(f"Peak RSS: {peak:.0f} MiB")
