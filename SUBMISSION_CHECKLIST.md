# GastroVision AI — University Submission Checklist

Deadline: **29 November 2026**. Tick status reflects verified evidence only.

## Assignment requirements

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Unstructured data | ✅ | Endoscopy images (JPEG), Kvasir v2 |
| 2 | Full dataset | ✅ | 8,000 / 8,000 images, 8 classes × 1,000; `data/manifest.csv` |
| 3 | Multiple machine learning algorithms | ✅ | HOG + Linear SVM (traditional ML) and MobileNetV2 (deep learning) |
| 4 | Train/test evaluation | ✅ | Leakage-safe 70/15/15 split; both models tested once on the same 1,209 images; `reports/metrics.json` |
| 5 | Cloud deployment with a web application | ✅ (URL provided) | https://thismubashir-gastrovision-ai-app-vjiybu.streamlit.app/; live prediction still requires external verification |
| 6 | Jupyter Notebook (preprocessing, training, evaluation) | ✅ | `notebooks/GastroVision_AI.ipynb`, executed end-to-end, 0 errors |
| 7 | Source code | ✅ | `gastrovision/`, `app.py`, `app_pages/`, `scripts/` |
| 8 | Dataset and split manifest | ✅ | `data/manifest.csv`, `data/splits/{train,val,test}.csv` (images not redistributed; downloaded by the notebook) |
| 9 | Trained models | ✅ | `models/hog_linear_svm.joblib`, `models/mobilenetv2_kvasir.pt` |
| 10 | Evaluation reports | ✅ | `reports/metrics.json`, `per_class_*.csv`, `test_predictions.csv`, `figures/` |
| 11 | README | ✅ | `README.md` with genuine results |
| 12 | Two-slide English presentation | ✅ | `presentation/GastroVision_AI_presentation.pptx` |
| 13 | Live URL at the top of the notebook | ✅ (URL provided) | Notebook first cell links to https://thismubashir-gastrovision-ai-app-vjiybu.streamlit.app/; external live verification pending |

## Verified results (test set, n = 1,209)

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| HOG + Linear SVM | 59.14% | 57.62% |
| MobileNetV2 | 91.81% | 91.77% |

## Quality checks

- [x] No duplicate group, identical file or linked near-duplicate pair crosses splits (automated tests)
- [x] Reported metrics recomputed from the per-image predictions (automated test)
- [x] Web-app inference on real test JPEGs reproduces the saved test predictions (300/300 per model)
- [x] `pytest`: 37 tests passed
- [x] Clean environment from `requirements.txt` runs the app tests
- [x] CPU inference: about 33 ms per image for both models; peak memory about 500 MiB
- [ ] Independently verify public URL opens, image uploads, and inference works

## Before submitting

1. Open the Streamlit Community Cloud URL and verify image upload and prediction.
2. The URL has been added to the notebook and README; update the presentation slide to show it.
3. Submit the repository link (or a zip of it), the notebook, and the presentation.
