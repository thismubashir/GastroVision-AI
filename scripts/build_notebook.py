"""Generate notebooks/GastroVision_AI.ipynb (the end-to-end, executable project notebook).

Usage:  python scripts/build_notebook.py [--url https://...streamlit.app]
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "GastroVision_AI.ipynb"

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=None, help="Verified public Streamlit URL")
args = ap.parse_args()

url_line = (f"**Live application:** [{args.url}]({args.url})" if args.url
            else "**Live application:** _deployment URL pending verification_")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(f"""
# GastroVision AI — Gastrointestinal Endoscopy Image Classification

{url_line}

**Task.** Classify gastrointestinal endoscopy images (unstructured image data) into the eight classes of the
public **Kvasir v2** dataset, and compare a classical machine learning pipeline with a deep learning model.

| | Model 1 | Model 2 |
|---|---|---|
| Family | Traditional ML | Deep learning |
| Input | HOG features (grayscale) | 224 × 224 RGB pixels |
| Classifier | Linear SVM | MobileNetV2, ImageNet-pretrained, fine-tuned |

**Protocol.** Full dataset (8,000 images) → audit for duplicates → leakage-safe stratified split
(70 % train / 15 % validation / 15 % test) → hyperparameters chosen on the validation split only → each model
evaluated once on the identical test split.

All numbers below are produced by the code cells in this notebook. None are typed in by hand.

**Contents**
1. Setup
2. Data acquisition
3. Dataset audit
4. Duplicate and near-duplicate detection
5. Leakage-safe stratified split
6. Shared preprocessing
7. Model 1 — HOG + Linear SVM
8. Model 2 — MobileNetV2 transfer learning
9. Test-set evaluation of both models
10. Conclusions and limitations
""")

md("## 1. Setup")
code("""
import json, platform, sys, time
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "gastrovision").is_dir())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn, skimage, torch, torchvision
from IPython.display import Image as IPImage, display

from gastrovision import cnn, data, evaluate, hog_svm
from gastrovision.config import *

pd.set_option("display.width", 140)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# Set RETRAIN = True to force retraining. Otherwise saved models are re-used if present,
# so the notebook can be re-executed quickly without starting a second training run.
RETRAIN = not (SVM_MODEL_PATH.exists() and CNN_MODEL_PATH.exists())

DEVICE = cnn.get_device()
print(f"Python {platform.python_version()} | torch {torch.__version__} | torchvision {torchvision.__version__} | "
      f"scikit-learn {sklearn.__version__} | scikit-image {skimage.__version__}")
print("Training device:", DEVICE, "| RETRAIN =", RETRAIN)
""")

md("""
## 2. Data acquisition

The official archive `kvasir-dataset-v2.zip` is downloaded from the Simula dataset page
(https://datasets.simula.no/kvasir/) and extracted to `data/raw/`. Original images are never modified.
""")
code("""
zip_path = RAW_DIR / "kvasir-dataset-v2.zip"
if not DATASET_DIR.exists():
    if not zip_path.exists():
        import shutil, ssl, urllib.request, certifi
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(DATASET_URL, context=ctx) as r, open(zip_path, "wb") as f:
            shutil.copyfileobj(r, f)
    data.extract_dataset(zip_path)
print("Archive size: %.2f GB" % (zip_path.stat().st_size / 1e9) if zip_path.exists() else "archive removed")
print("Class folders:", sorted(p.name for p in DATASET_DIR.iterdir() if p.is_dir()))
""")

md("""
## 3. Dataset audit

For every image we record the label (folder name), resolution, file size, a SHA-256 checksum and two 64-bit
perceptual hashes (pHash of the whole frame and of its central 60 %).
""")
code("""
t0 = time.time()
manifest = data.build_manifest()
print(f"Manifest built in {time.time() - t0:.1f}s")
counts = manifest["label"].value_counts().reindex(CLASSES)
assert list(counts.index) == CLASSES and counts.notna().all(), "a class folder is missing"
print("Total images:", len(manifest))
display(counts.rename("images").to_frame())
""")
code("""
res = (manifest["width"].astype(str) + " x " + manifest["height"].astype(str)).value_counts()
print("Distinct resolutions:", len(res))
display(res.rename("images").to_frame().head(10))
print("File size (KB): median %.0f, min %.0f, max %.0f" % tuple(manifest["bytes"].agg(["median", "min", "max"]) / 1024))
""")
code("""
fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
rng = np.random.default_rng(SEED)
for j, c in enumerate(CLASSES):
    rows = manifest[manifest["label"] == c].sample(2, random_state=SEED)
    for i, rel in enumerate(rows["relpath"]):
        ax = axes[i, j]
        ax.imshow(plt.imread(DATASET_DIR / rel)); ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(DISPLAY_NAMES[c], fontsize=9)
fig.suptitle("Two random examples per class", x=0.01, ha="left")
plt.tight_layout(); plt.show()
""")

md("""
## 4. Duplicate and near-duplicate detection

Duplicates across splits would leak information from training into testing and inflate scores. Kvasir
images are frames from endoscopy videos, so consecutive, almost identical frames can occur.

Hamming distances between the 64-bit perceptual hashes were tabulated and candidate pairs at increasing
distances were inspected visually (contact sheets below). Findings that fixed the rule:

* pairs with both hashes ≤ 6 bits apart were all genuine near-duplicates (consecutive frames);
* between 7 and 12 bits genuine near-duplicates and merely similar-looking scenes are mixed;
* some genuine consecutive frames have a close whole-frame hash but a central-crop hash up to 16 bits away,
  because small camera motion shifts the centre content.

Because **grouping two unrelated images costs nothing** (they simply stay on the same side of the split)
whereas **missing a duplicate causes leakage**, the rule is deliberately conservative. Two images are linked if

* (a) they are byte-identical (SHA-256), or
* (b) whole-frame **and** central-crop pHash are both ≤ 10 bits apart, or
* (c) whole-frame pHash ≤ 6 **and** central-crop pHash ≤ 16 bits apart.

Linked images form *duplicate groups* (union-find); groups, not single images, are assigned to splits.
""")
code("""
d_full = data.hamming_matrix(manifest["phash_full"])
d_center = data.hamming_matrix(manifest["phash_center"])
iu = np.triu_indices(len(manifest), k=1)
F, C = d_full[iu], d_center[iu]
dist_table = pd.DataFrame({
    "both <= t": {t: int((np.maximum(F, C) <= t).sum()) for t in range(0, 17, 2)},
    "whole frame only <= t": {t: int((F <= t).sum()) for t in range(0, 17, 2)},
}).T
print("Number of image pairs (out of %d) within Hamming distance t:" % len(F))
display(dist_table)
del d_full, d_center, iu, F, C
""")
code("""
DUP_RULE = data.DUP_RULE   # {'joint_max': 10, 'frame_max': 6, 'center_max': 16}
pairs = data.find_near_duplicates(manifest, **DUP_RULE)
manifest["dup_group"] = data.assign_groups(len(manifest), pairs)
conflicts = pairs[pairs["exact"] & pairs["cross_class"]]
manifest["label_conflict"] = manifest["image_id"].isin(set(conflicts["id_a"]) | set(conflicts["id_b"]))
group_sizes = manifest["dup_group"].value_counts()
multi = group_sizes[group_sizes > 1]
print(f"Byte-identical files: {int(manifest['sha256'].duplicated(keep=False).sum())} "
      f"({int(pairs['exact'].sum())} exact pairs)")
print(f"Linked pairs under the rule: {len(pairs)}  (cross-label: {int(pairs['cross_class'].sum())})")
print(f"Duplicate groups with >1 image: {len(multi)} covering {int(multi.sum())} images; largest group: {int(group_sizes.max())}")
print("Byte-identical images carrying DIFFERENT labels (true label conflicts):")
display(conflicts[["id_a", "label_a", "id_b", "label_b"]].assign(
    file_a=lambda t: manifest.loc[t.id_a, "relpath"].values, file_b=lambda t: manifest.loc[t.id_b, "relpath"].values))
""")
code("""
def contact_sheet(rows, title, n=8):
    rows = rows.head(n)
    if not len(rows):
        print("no pairs:", title); return
    fig, axes = plt.subplots(2, len(rows), figsize=(2.5 * len(rows), 5.0), squeeze=False)
    for k, r in enumerate(rows.itertuples()):
        for i, img_id in enumerate((r.id_a, r.id_b)):
            ax = axes[i, k]; ax.imshow(plt.imread(DATASET_DIR / manifest.loc[img_id, "relpath"]))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{manifest.loc[img_id, 'label'][:18]}\\nid {img_id}", fontsize=7)
        axes[1, k].set_xlabel(f"dist {r.dist_full}/{r.dist_center}" + (" exact" if r.exact else ""), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left"); plt.tight_layout(); plt.show()

nonexact = pairs[~pairs["exact"]]
contact_sheet(nonexact[np.maximum(nonexact.dist_full, nonexact.dist_center) <= 6].sample(frac=1, random_state=SEED),
              "Linked pairs, both distances <= 6 (top vs bottom row)")
contact_sheet(nonexact[nonexact.dist_center > 10].sample(frac=1, random_state=SEED),
              "Linked by rule (c): close whole frame, central crop 11-16 bits apart")
contact_sheet(pairs[pairs["cross_class"]].sort_values(["dist_full", "dist_center"]),
              "Linked pairs with different labels (kept together in one split)")
""")
md("""
**Review of cross-label pairs.** Only the byte-identical pair is a genuine conflict: the same file appears
both as *dyed-lifted-polyps* and as *dyed-resection-margins* in the official release. The remaining
cross-label pairs are visually similar but different scenes picked up by the conservative rule. All images and
their original labels are preserved; conflicting images are flagged in the manifest (`label_conflict`) and,
like every other duplicate group, kept together in a single split.

*Limitation:* Kvasir provides no patient identifiers, so hash-based grouping removes duplicate and
near-duplicate frames but cannot guarantee that different images of the same patient never cross splits.
""")
md("""
## 5. Leakage-safe stratified split

Duplicate groups are split 70 / 15 / 15 with stratification by class and a fixed seed. We then verify that no
image and no duplicate group occurs in more than one split. The manifest (labels, hashes, group and split for
every image) and one CSV per split are saved under `data/`.
""")
code("""
manifest["split"] = data.grouped_stratified_split(manifest)
split_counts = pd.crosstab(manifest["label"], manifest["split"]).reindex(CLASSES)[["train", "val", "test"]]
split_counts.loc["TOTAL"] = split_counts.sum()
display(split_counts)

g = manifest.groupby("dup_group")["split"].nunique()
assert (g == 1).all(), "a duplicate group spans several splits"
assert manifest["split"].notna().all()
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(manifest.loc[manifest.split == a, "sha256"]) & set(manifest.loc[manifest.split == b, "sha256"])
print("Leakage checks passed: every duplicate group and every checksum belongs to exactly one split.")

manifest.to_csv(DATA_DIR / "manifest.csv", index=False)
data.save_split_files(manifest)
print("Saved:", DATA_DIR / "manifest.csv", "and", sorted(p.name for p in SPLIT_DIR.glob("*.csv")))
""")

md("""
## 6. Shared preprocessing

Every image is decoded as RGB (EXIF orientation applied) and resized once to **224 × 224** with bilinear
filtering (`gastrovision.preprocessing.prepare`). The web application calls the same function, so deployed
models receive exactly the same input format they were trained on. Resized images are cached as a single
`uint8` array to make repeated training epochs fast.
""")
code("""
t0 = time.time()
cache_path = data.build_image_cache(manifest)
images = data.load_image_cache()
print(f"Cache {cache_path.name}: shape {images.shape}, {images.nbytes / 1e9:.2f} GB, ready in {time.time() - t0:.1f}s")
""")

md("""
## 7. Model 1 — HOG features + Linear SVM

The cached image is converted to grayscale and resized to 128 × 128. HOG uses 9 orientation bins, 2 × 2 cell
blocks and L2-Hys normalisation. Features are standardised (`StandardScaler`, fitted on the training split only
via a scikit-learn `Pipeline`) and classified with a one-vs-rest `LinearSVC`.

**Selection on validation data:** cell size ∈ {8, 16} px and C ∈ {1e-4, 1e-3, 1e-2, 1e-1}; the configuration
with the highest validation macro-F1 is kept. The test split is not touched here.
""")
code("""
from skimage.feature import hog as sk_hog
from PIL import Image as PILImage
ex = manifest.groupby("label").head(1).index[:4]
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for k, i in enumerate(ex):
    g = np.asarray(PILImage.fromarray(np.asarray(images[i])).convert("L").resize((128, 128), PILImage.BILINEAR)) / 255.0
    _, vis = sk_hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    axes[0, k].imshow(images[i]); axes[0, k].set_title(DISPLAY_NAMES[manifest.loc[i, "label"]], fontsize=9)
    axes[1, k].imshow(vis, cmap="gray")
    for ax in axes[:, k]: ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Input images (top) and their HOG gradient-orientation maps (bottom, 8 px cells)", x=0.01, ha="left")
plt.tight_layout(); plt.show()
""")
code("""
if RETRAIN:
    t0 = time.time()
    svm_pipe, hog_params, svm_search = hog_svm.tune_and_train(images, manifest)
    svm_train_seconds = time.time() - t0
    hog_svm.save_svm(svm_pipe, hog_params, svm_search, svm_train_seconds)
    print(f"Saved {SVM_MODEL_PATH.name} after {svm_train_seconds / 60:.1f} min")
else:
    svm_pipe, hog_params, bundle = hog_svm.load_svm()
    svm_search, svm_train_seconds = bundle["search"], bundle["train_seconds"]
    print("Loaded saved model", SVM_MODEL_PATH.name)
svm_search_df = pd.DataFrame(svm_search)
display(svm_search_df)
best_svm = svm_search_df.loc[svm_search_df["val_macro_f1"].idxmax()]
print(f"Selected: pixels_per_cell={hog_params.pixels_per_cell}, C={best_svm['C']:g}, "
      f"validation macro-F1={best_svm['val_macro_f1']:.4f}")
""")

md("""
## 8. Model 2 — MobileNetV2 transfer learning

* torchvision `mobilenet_v2` with ImageNet weights (`IMAGENET1K_V2`).
* The classification head is replaced: `Dropout(0.3) → Linear(1280, 8)`.
* Whole network fine-tuned with AdamW (weight decay 1e-4), one-cycle LR schedule, the backbone at 0.3 × the head
  learning rate, cross-entropy with label smoothing 0.1, batch size 48, 8 epochs per configuration.
* Augmentation (training only): random resized crop (70–100 % area), horizontal/vertical flips, rotation ±15°,
  brightness/contrast ±15 %. No hue jitter, because dye colour carries class information.
* **Selection on validation data:** learning rate ∈ {1e-3, 3e-4}; for each run the epoch with the best validation
  macro-F1 is kept, and the better of the two runs becomes the final model.
* Device: Apple Silicon GPU through PyTorch MPS when available, otherwise CPU.
""")
code("""
EPOCHS = 8
if RETRAIN:
    t0 = time.time()
    cnn_best, cnn_history = cnn.tune_and_train(images, manifest, grid_lr=(1e-3, 3e-4), epochs=EPOCHS, device=DEVICE)
    cnn_train_seconds = time.time() - t0
    cnn.save_cnn(cnn_best, cnn_history, cnn_train_seconds, EPOCHS)
    print(f"Saved {CNN_MODEL_PATH.name} after {cnn_train_seconds / 60:.1f} min")
net, ckpt = cnn.load_cnn(device="cpu")
cnn_history, cnn_train_seconds, cnn_selected = ckpt["history"], ckpt["train_seconds"], ckpt["selected"]
print(f"Selected: lr={cnn_selected['lr']:g}, epoch {cnn_selected['epoch']}, "
      f"validation macro-F1={cnn_selected['val_macro_f1']:.4f}")
""")
code("""
h = pd.DataFrame(cnn_history)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for lr, part in h.groupby("lr"):
    axes[0].plot(part["epoch"], part["train_loss"], marker="o", label=f"lr={lr:g}")
    axes[1].plot(part["epoch"], part["val_macro_f1"], marker="o", label=f"lr={lr:g}")
axes[0].set(title="Training loss", xlabel="epoch"); axes[1].set(title="Validation macro-F1", xlabel="epoch")
axes[1].legend(); plt.tight_layout()
fig.savefig(FIGURES_DIR / "cnn_training_curves.png", dpi=150); plt.show()
""")

md("""
## 9. Test-set evaluation of both models

Both final models are now applied, once, to the **same** held-out test images. We report accuracy and
macro-averaged precision, recall and F1 (every class weighted equally), per-class scores and confusion
matrices. An exact McNemar test checks whether the two models' error rates differ significantly on these
paired predictions. CPU latency is measured for a single image (preprocessing excluded), as in deployment.
""")
code("""
import os
test_idx = manifest.index[manifest["split"] == "test"].to_numpy()
y_test = manifest.loc[test_idx, "label_idx"].to_numpy()

# Model 1
X_test = hog_svm.extract_hog(images, test_idx, hog_params)
svm_pred = svm_pipe.predict(X_test)

# Model 2 (batched on the training device for speed; identical weights)
from torch.utils.data import DataLoader
net_dev = net.to(DEVICE)
test_dl = DataLoader(cnn.CachedImages(images, test_idx, y_test, train=False), batch_size=128)
cnn_logits = cnn.predict_logits(net_dev, test_dl, DEVICE)
cnn_pred = cnn_logits.argmax(1)
net = net_dev.to("cpu").eval()

# CPU latency (single image, 4 threads)
torch.set_num_threads(4)
sample = [np.asarray(images[i]) for i in test_idx[:50]]
svm_ms = evaluate.time_cpu_inference(lambda im: hog_svm.predict_scores(svm_pipe, hog_params, im), sample)
cnn_ms = evaluate.time_cpu_inference(lambda im: cnn.predict_proba(net, im), sample)

# Sanity check: the single-image CPU path used by the web app gives the same predictions
cpu_check = np.array([cnn.predict_proba(net, np.asarray(images[i])).argmax() for i in test_idx[:200]])
print("CPU vs batched-device agreement on 200 test images:", (cpu_check == cnn_pred[:200]).mean())
""")
code("""
n_svm_params = int(svm_pipe.named_steps["svm"].coef_.size + svm_pipe.named_steps["svm"].intercept_.size)
n_cnn_params = int(sum(p.numel() for p in net.parameters()))
split_dict = {s: manifest[manifest.split == s]["label"].value_counts().reindex(CLASSES).astype(int).to_dict()
              for s in ("train", "val", "test")}
report = evaluate.write_reports(
    manifest,
    {
        "svm": {"name": "HOG + Linear SVM", "y_pred": svm_pred, "latency_ms_cpu": svm_ms,
                "model_file_mb": SVM_MODEL_PATH.stat().st_size / 1e6, "train_seconds": svm_train_seconds,
                "n_parameters": n_svm_params, "val_macro_f1": float(best_svm["val_macro_f1"]),
                "hyperparameters": {"pixels_per_cell": hog_params.pixels_per_cell, "C": float(best_svm["C"]),
                                    "n_features": int(best_svm["n_features"]), "image_size": hog_params.image_size,
                                    "orientations": hog_params.orientations}},
        "cnn": {"name": "MobileNetV2", "y_pred": cnn_pred, "latency_ms_cpu": cnn_ms,
                "model_file_mb": CNN_MODEL_PATH.stat().st_size / 1e6, "train_seconds": cnn_train_seconds,
                "n_parameters": n_cnn_params, "val_macro_f1": float(cnn_selected["val_macro_f1"]),
                "hyperparameters": {"lr": cnn_selected["lr"], "epoch": cnn_selected["epoch"],
                                    "epochs": ckpt["epochs_per_config"], "batch_size": 48, "optimizer": "AdamW"}},
    },
    extra={
        "dataset": {"total_images": int(len(manifest)), "per_class": counts.astype(int).to_dict(),
                    "duplicate_rule": DUP_RULE,
                    "label_conflict_images": int(manifest["label_conflict"].sum()),
                    "exact_duplicate_pairs": int(pairs["exact"].sum()),
                    "near_duplicate_pairs": int(len(pairs)),
                    "cross_class_pairs": int(pairs["cross_class"].sum()),
                    "multi_image_groups": int(len(multi)), "images_in_multi_groups": int(multi.sum()),
                    "min_resolution": [int(manifest.width.min()), int(manifest.height.min())],
                    "max_resolution": [int(manifest.width.max()), int(manifest.height.max())]},
        "split": split_dict,
        "svm_search": svm_search,
        "cnn_history": cnn_history,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "scikit_learn": sklearn.__version__,
                        "train_device": str(DEVICE), "machine": platform.machine()},
    },
)
summary = pd.DataFrame({m["name"]: {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
                        for m in report["models"].values()}).T
display(summary.style.format("{:.4f}"))
print("Test images:", report["test_images"])
""")
code("""
for key in ("svm", "cnn"):
    print(report["models"][key]["name"])
    display(IPImage(filename=str(FIGURES_DIR / f"confusion_{key}.png"), width=560))
""")
code("""
pc = pd.concat({report["models"][k]["name"]: pd.DataFrame(report["models"][k]["per_class"]).set_index("class")
                for k in ("svm", "cnn")}, axis=1)
display(pc.style.format("{:.3f}", subset=[c for c in pc.columns if c[1] != "support"]))
mc = report["mcnemar"]
print(f"McNemar (exact): only SVM correct = {mc['a_right_b_wrong']}, only MobileNetV2 correct = "
      f"{mc['a_wrong_b_right']}, p = {mc['p_value']:.3g}")
print(f"Median CPU latency per image: SVM {svm_ms:.1f} ms, MobileNetV2 {cnn_ms:.1f} ms")
""")

md("## 10. Conclusions and limitations")
code("""
s, c = report["models"]["svm"], report["models"]["cnn"]
better, worse = (c, s) if c["macro_f1"] >= s["macro_f1"] else (s, c)
def weakest(m):
    w = min(m["per_class"], key=lambda r: r["f1"]); return f"{DISPLAY_NAMES[w['class']]} (F1 {w['f1']:.3f})"
print(f"On {report['test_images']} unseen test images, {better['name']} reached accuracy {better['accuracy']:.4f} "
      f"and macro-F1 {better['macro_f1']:.4f}; {worse['name']} reached accuracy {worse['accuracy']:.4f} and "
      f"macro-F1 {worse['macro_f1']:.4f}.")
print(f"Weakest class - {s['name']}: {weakest(s)}; {c['name']}: {weakest(c)}.")
print(f"McNemar p-value: {report['mcnemar']['p_value']:.3g}.")
cm = np.array(c["confusion_matrix"]); np.fill_diagonal(cm, 0)
i, j = np.unravel_index(cm.argmax(), cm.shape)
print(f"Most frequent MobileNetV2 confusion: {DISPLAY_NAMES[CLASSES[i]]} predicted as {DISPLAY_NAMES[CLASSES[j]]} ({cm[i, j]} images).")
""")
md("""
**Limitations**

* Single-centre data (Vestre Viken Health Trust, Norway). Generalisation to other endoscopes, hospitals and
  patient populations has not been tested.
* Classes are balanced by construction (1,000 each); clinical prevalence is not, so real-world precision would differ.
* Some classes are visually close (normal Z-line vs. esophagitis; dyed lifted polyps vs. dyed resection margins),
  and label noise between them is possible.
* Both models always output one of the eight classes; they have no reject option and are not calibrated for
  out-of-distribution images.
* The hyperparameter search was deliberately small to keep training feasible on a laptop.
* This is an educational research prototype; its outputs are research classifications, **not medical diagnoses**.

**Citation.** Pogorelov K. et al. *KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal
Disease Detection.* Proc. 8th ACM Multimedia Systems Conference (MMSys), 2017, pp. 164–169.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("Wrote", OUT)
