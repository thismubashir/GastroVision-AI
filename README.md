# GastroVision AI — Gastrointestinal Endoscopy Image Classification

**Live application:** https://thismubashir-gastrovision-ai-app-vjiybu.streamlit.app/

GastroVision AI classifies gastrointestinal endoscopy images into the eight classes of the public
[Kvasir v2](https://datasets.simula.no/kvasir/) dataset. It compares a traditional machine learning pipeline
(HOG features + Linear SVM) with a deep learning model (MobileNetV2, ImageNet transfer learning). Both models
are trained on the same split and evaluated once on the same unseen test images. A Streamlit web application
serves both models for interactive, CPU-only inference.

> **Research prototype, not a medical device.** Predictions are research classifications, not medical
> diagnoses, and must not be used for clinical decisions.

## Results (held-out test set, 1,209 images)

| Metric | HOG + Linear SVM | MobileNetV2 |
|---|---:|---:|
| Accuracy | 59.14% | **91.81%** |
| Macro precision | 57.35% | **92.02%** |
| Macro recall | 59.16% | **91.82%** |
| Macro F1-score | 57.62% | **91.77%** |
| Validation macro-F1 (used for selection) | 58.64% | 91.60% |
| Trainable parameters | 14,120 | 2,234,120 |
| Model file | 0.15 MB | 9.17 MB |
| Median CPU latency / image | 1.6 ms | 38.3 ms |
| Training time incl. tuning | 24.8 min | 27.1 min |

All numbers are read from [`reports/metrics.json`](reports/metrics.json), which the executed notebook
writes. The automated tests recompute accuracy, macro-F1 and the confusion matrices from the per-image
predictions in [`reports/test_predictions.csv`](reports/test_predictions.csv).

**Paired comparison.** On 430 test images only MobileNetV2 is correct and on 35 only the SVM is correct
(680 both correct, 64 both wrong). An exact McNemar test gives p = 1.4 × 10⁻⁸⁷, so the difference in error
rates is statistically significant.

### Per-class results

| Class | Support | SVM P | SVM R | SVM F1 | MobileNetV2 P | MobileNetV2 R | MobileNetV2 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dyed lifted polyp | 151 | 0.387 | 0.318 | 0.349 | 0.922 | 0.934 | 0.928 |
| Dyed resection margin | 154 | 0.464 | 0.461 | 0.463 | 0.959 | 0.922 | 0.940 |
| Esophagitis | 151 | 0.600 | 0.536 | 0.566 | 0.874 | 0.735 | 0.799 |
| Normal cecum | 150 | 0.642 | 0.873 | 0.740 | 0.974 | 0.987 | 0.980 |
| Normal pylorus | 150 | 0.785 | 0.853 | 0.818 | 0.980 | 0.993 | 0.987 |
| Normal Z-line | 150 | 0.617 | 0.633 | 0.625 | 0.769 | 0.887 | 0.824 |
| Polyp | 150 | 0.435 | 0.267 | 0.331 | 0.911 | 0.953 | 0.932 |
| Ulcerative colitis | 153 | 0.658 | 0.791 | 0.718 | 0.973 | 0.935 | 0.953 |

MobileNetV2's most frequent error is esophagitis predicted as normal Z-line (40 of 151 esophagitis images).
These are visually close classes at the gastro-oesophageal junction. The SVM additionally confuses the
two dyed classes with each other and polyps with several classes.

| HOG + Linear SVM | MobileNetV2 |
|---|---|
| ![SVM confusion matrix](reports/figures/confusion_svm.png) | ![MobileNetV2 confusion matrix](reports/figures/confusion_cnn.png) |

## Method

### Data and leakage control
* **Dataset:** the complete labelled Kvasir v2 release. The notebook downloads it from the official Simula
  page. It contains 8,000 JPEG images in 8 classes × 1,000 and six distinct resolutions
  (720 × 576 is the most common; the largest is 1920 × 1072). The images are **not** redistributed in this repository.
* **Audit:** every file gets a SHA-256 checksum and two 64-bit perceptual hashes (pHash of the whole frame and
  of its central 60%). After visually reviewing candidate pairs, a deliberately conservative rule links two
  images if they are byte-identical, if both hashes are ≤ 10 bits apart, or if the whole-frame hash is ≤ 6 and
  the central-crop hash ≤ 16 bits apart. Over-grouping is harmless; a missed duplicate would leak.
* **Findings:** 94 linked pairs (12 byte-identical) form 85 duplicate groups covering 177 images (largest
  group: 4). One byte-identical file appears under two labels (*dyed-lifted-polyps* and
  *dyed-resection-margins*). Both copies are kept with their original labels, flagged as `label_conflict` in
  the manifest, and placed in the same split.
* **Split:** stratified 70 / 15 / 15 at duplicate-group level (seed 42), giving 5,596 train, 1,195
  validation and 1,209 test images. No duplicate group and no checksum appears in more than one split.
  The full manifest is [`data/manifest.csv`](data/manifest.csv); the per-split lists are in
  [`data/splits/`](data/splits).

### Preprocessing (shared by training and the web app)
Each image is decoded as RGB with EXIF orientation applied, then resized to 224 × 224 with bilinear filtering
(`gastrovision/preprocessing.py`).

### Model 1 — HOG + Linear SVM
Grayscale 128 × 128 → HOG (9 orientations, 2 × 2-cell blocks, L2-Hys) → `StandardScaler` → `LinearSVC`.
A grid search on the validation split covered cell size {8, 16} px and C {1e-4, 1e-3, 1e-2, 1e-1}.
**Selected:** 16 px cells (1,764 features), C = 0.001.

### Model 2 — MobileNetV2 transfer learning
torchvision MobileNetV2 with ImageNet weights; the head is replaced by `Dropout(0.3) → Linear(1280, 8)`. The
whole network is fine-tuned with AdamW (weight decay 1e-4), a one-cycle schedule (backbone at 0.3 × the head
learning rate), label smoothing 0.1, batch size 48 and 8 epochs. Augmentation: random resized crop, flips,
±15° rotation, and brightness/contrast jitter; no hue changes, because dye colour is informative. Training
ran on Apple Silicon via PyTorch MPS. The learning rate was chosen from {1e-3, 3e-4}, and the epoch
checkpoint by validation macro-F1. **Selected:** lr = 1e-3, epoch 8.

### Evaluation
After selection, each model was evaluated once on the identical test split. The report covers accuracy,
macro precision, recall and F1, confusion matrices, per-class scores, an exact McNemar test and CPU latency.

## Repository layout

```
app.py                     Streamlit entry point (top navigation)
app_pages/                 Home, Analyze, Model Comparison, Results, About
gastrovision/              Library: config, data audit/split, preprocessing, HOG+SVM, CNN, evaluation, inference, UI
notebooks/GastroVision_AI.ipynb   Executed end-to-end notebook (audit -> split -> training -> evaluation)
models/                    hog_linear_svm.joblib, mobilenetv2_kvasir.pt (trained models used by the app)
reports/                   metrics.json, per-class CSVs, per-image test predictions, figures/
data/manifest.csv          8,000 rows: path, label, size, SHA-256, pHashes, duplicate group, split
data/splits/               train.csv, val.csv, test.csv
presentation/              Two-slide presentation (.pptx)
scripts/                   build_notebook.py, build_presentation.py, check_inference.py
tests/                     pytest suite
```

## Running locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # full environment (training + notebook + tests)
streamlit run app.py                       # web app, uses the trained models in models/
pytest -q                                  # automated tests
```

To reproduce training, open and run `notebooks/GastroVision_AI.ipynb`. It downloads the dataset (about
2.5 GB) into `data/raw/`. If both model files exist it reuses them; set `RETRAIN = True` to force retraining.

`requirements.txt` contains only what the web app needs. On Linux it installs CPU-only PyTorch wheels, so the
deployed app does not download CUDA libraries.

## Testing

`pytest` runs 37 tests:
* **data leakage:** full dataset in the manifest, no duplicate group, checksum or linked near-duplicate pair
  crossing splits, reproducible grouping and split, stratification, split files consistent with the manifest;
* **preprocessing:** JPEG/PNG/RGBA/grayscale/palette inputs, determinism, EXIF orientation, and that the
  training cache equals the app's preprocessing;
* **models:** loading, output shapes, probabilities, determinism, checkpoint metadata, metrics recomputed from
  saved predictions, and that app inference on real test JPEGs reproduces the saved test predictions;
* **Streamlit:** every page renders without errors; real-image upload shows the expected predictions; the
  model selector, corrupt-file handling, Results and Comparison controls all work.

Tests that need the raw images skip automatically when the dataset has not been downloaded.

## Limitations
* Single-centre data (Vestre Viken Health Trust, Norway); generalisation to other endoscopes, hospitals and
  populations has not been tested.
* Kvasir has no patient identifiers. Hash-based grouping removes duplicate and near-duplicate frames but
  cannot guarantee that different images of the same patient never cross splits.
* Balanced classes (1,000 each) differ from clinical prevalence.
* Both models always output one of the eight classes; there is no reject option and no calibration for
  out-of-distribution images. SVM decision scores are not probabilities.
* The hyperparameter search was small. MobileNetV2's best validation score came in its last epoch, so longer
  training might help.

## Dataset citation and licence
Pogorelov K. et al. *KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease
Detection.* Proceedings of the 8th ACM Multimedia Systems Conference (MMSys), 2017, pp. 164–169.
The dataset is provided for research and educational purposes by its authors and is not redistributed here.
