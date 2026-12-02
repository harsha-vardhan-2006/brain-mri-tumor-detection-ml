# Brain MRI Tumor Detection Using Image Processing and Classical Machine Learning

A biomedical image-processing and classical machine-learning system that analyzes brain MRI images and predicts whether a tumor is present, with optional tumor-type classification.

- **Official test accuracy: 95.27%** (image-level official test split, n = 1,311; macro-F1 0.9492, ROC-AUC 0.9966)
- **Deduplicated evaluation: 94.87%** (103 dataset-inherited duplicate images excluded, n = 1,208; macro-F1 0.9483)
- 78 handcrafted image-processing (radiomic-inspired) features per image; 55 selected leak-free
- Classical ML only — no CNNs, no deep learning; feature importances, permutation importance and an ablation study included

> ⚠️ Research/educational prototype. This is **not** a clinical diagnostic device, it is **not** clinically validated, and it does not replace a radiologist. Outputs are **model predictions**, not medical diagnoses.

## Overview

This project is an end-to-end **biomedical image-processing and classical machine-learning** system for brain MRI analysis. It combines classical image processing (grayscale conversion, resizing, background suppression, intensity normalization, brain-region localization) with handcrafted image features (intensity statistics, GLCM texture, LBP patterns, HOG descriptors, shape, gradient statistics), statistical feature selection, and classical machine-learning classifiers. No deep learning is used anywhere in the pipeline.

The user-facing task is **tumor / no tumor detection**. Because the dataset used defines four categories (glioma, meningioma, no tumor, pituitary), the model additionally performs four-class classification, preserved as an **optional secondary result** (tumor subtype, when a tumor is detected).

The project emphasizes scientific discipline: every design choice (preprocessing variant, feature-selection method, model, ensemble weights) is validated on a held-out validation split derived from the official training portion, and the official test set is evaluated exactly once. Dataset-level duplicate images and the absence of patient IDs are audited and reported openly (see `AUDIT_REPORT.md`, `LEAKAGE_AUDIT.md`, Limitations).

## Objective

1. Provide an MRI image to the system.
2. Preprocess it (grayscale conversion, resizing, background processing, intensity normalization).
3. Extract meaningful handcrafted image features.
4. Select the informative features with leak-free statistical selection.
5. Apply classical machine-learning classifiers.
6. Produce the primary prediction: **tumor / no tumor**.
7. Optionally classify the tumor subtype (glioma / meningioma / pituitary).

## System Pipeline

```
MRI Image
    ↓
Image Preprocessing
    ↓
ROI / Background Processing
    ↓
Feature Extraction          (78 handcrafted features)
    ↓
Feature Selection           (78 → 55; fitted on training data only)
    ↓
Classical Machine Learning  (RBF-SVM + Random Forest + XGBoost weighted ensemble)
    ↓
Prediction                  (TUMOR DETECTED / NO TUMOR DETECTED; optional tumor type)
```

## Image Processing

Implemented with OpenCV / scikit-image (`src/preprocessing.py`, `src/segmentation.py`) and applied identically at training and inference time:

- **Grayscale conversion** — images are loaded as single-channel with validation (unreadable or empty files are rejected).
- **Resizing** — every image is resized to 192 × 192 (`INTER_AREA`), the working resolution for all features.
- **Background processing** — Otsu thresholding + morphological closing + largest-connected-component selection; non-brain pixels are zeroed out.
- **Intensity normalization** — robust 1st–99th percentile stretch to the full 8-bit range.
- **ROI localization** — the brain region is localized for shape features (Otsu + morphology + largest connected component). This is **brain-region localization, not tumor segmentation**.
- **Texture analysis** — GLCM computed on images quantized to 64 gray levels.
- **Gradient / edge analysis** — Sobel gradient-magnitude statistics and Canny edge density.
- **Shape analysis** — geometric descriptors of the localized brain ROI.

Median denoising (3 × 3), CLAHE and morphological opening are implemented but **disabled by default**: a validation-based comparison showed they reduced accuracy for handcrafted features, so the simplest effective chain was kept (`scripts/compare_preprocessing.py`, `reports/preprocessing_comparison.json`).

## Feature Engineering

78 handcrafted features are extracted per image (`src/features.py`):

| Group | Count | Why this family is useful |
|---|---:|---|
| Intensity / first-order (`int_`) | 20 | Describe the overall intensity distribution of brain tissue (mean, percentiles, spread, skewness, kurtosis, entropy) |
| GLCM texture (`glcm_`) | 14 | Co-occurrence statistics (contrast, dissimilarity, homogeneity, energy, correlation, ASM) capture local texture differences between tissue types |
| LBP (`lbp_`) | 14 | Uniform local-binary-pattern histograms capture local microstructure and edge patterns, robust to monotonic intensity changes |
| HOG (`hog_`) | 13 | Histogram of oriented gradients summarizes edge/gradient orientation structure |
| Shape (`shape_`) | 11 | Geometry of the brain ROI (perimeter, circularity, aspect ratio, extent, solidity, centroid, ellipse eccentricity) |
| Edge / gradient (`edge_`) | 6 | Summarize edge strength and edge distribution (Sobel statistics, Canny edge density) |

Counts are exhaustive: 20 + 14 + 14 + 13 + 11 + 6 = **78** features per image.

## Feature Selection

Feature cleaning and selection are fitted on the sub-training split only, then applied unchanged to validation/test (`src/feature_selection.py`):

1. **Cleaning** — `inf`/`-inf` replaced with `NaN`, median imputation using training medians, removal of constant and all-`NaN` columns.
2. **Correlation filter** — greedy removal of one feature from each pair with |ρ| > 0.95 (fitted on the sub-training split).
3. **Method screening** — four candidate methods (`all_clean`, `corr_filtered`, mutual-information top-40, KBest top-40) were screened with a Random Forest on the **validation** split; the correlation filter gave the best validation macro-F1.
4. **Result** — 78 → **55 features**, stored in `models/selected_features.json` and reused as-is at inference time.

No selection or fitting step ever sees the test set.

## Machine Learning Models

All models were trained on the sub-training split (4,569 images) and compared on the validation split (1,143 images) using the identical 55 selected features (`results/metrics/all_model_results.csv`):

| Model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.8565 | 0.8521 |
| KNN (k = 7) | 0.8845 | 0.8807 |
| Decision Tree | 0.8399 | 0.8339 |
| Random Forest | 0.9239 | 0.9207 |
| Linear SVM | 0.8679 | 0.8630 |
| RBF SVM | 0.9318 | 0.9285 |
| Random Forest (tuned) | 0.9160 | 0.9122 |
| XGBoost (tuned) | 0.9379 | 0.9348 |
| Hierarchical (two-stage SVM + SVM) | 0.9344 | 0.9313 |
| Ensemble (soft voting) | 0.9405 | 0.9377 |
| **Ensemble (weighted) — selected** | **0.9405** | **0.9378** |

The **weighted soft-voting ensemble** (RBF-SVM + Random Forest + XGBoost; weights derived from validation performance only) was chosen by validation macro-F1 and refit on train + validation for the single final test evaluation. 5-fold stratified cross-validation on the training portion: XGBoost 0.9311 ± 0.0085, RBF SVM 0.9297 ± 0.0087, Random Forest (tuned) 0.9079 ± 0.0102.

## Final Results

Single evaluation on the dataset's **official image-level test split** (`results/metrics/final_metrics.csv`):

| Metric | Value |
|---|---:|
| **Accuracy** | **0.9527 (95.27%)** |
| Balanced accuracy | 0.9486 |
| Macro precision | 0.9526 |
| Macro recall | 0.9486 |
| **Macro-F1** | **0.9492** |
| Weighted F1 | 0.9524 |
| ROC-AUC (one-vs-rest, macro) | 0.9966 |
| Features used | 55 of 78 |
| Fit / predict time | 18.27 s / 1.41 s |

Per-class performance (official test split, n = 1,311):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| glioma | 0.9809 | 0.8567 | 0.9146 | 300 |
| meningioma | 0.8758 | 0.9444 | 0.9088 | 306 |
| notumor | 0.9830 | 1.0000 | 0.9914 | 405 |
| pituitary | 0.9707 | 0.9933 | 0.9819 | 300 |

**Deduplicated evaluation (reported separately).** The published dataset itself contains 103 test images that are byte-identical to training images. Re-scoring the *already trained* model on the deduplicated test subset (n = 1,208; no refitting or re-selection) gives **accuracy 0.9487 (94.87%), macro-F1 0.9483, ROC-AUC 0.9962** (`results/metrics/dedup_metrics.csv`). The result therefore does not depend on duplicated images. The **95.27%** figure corresponds to the dataset's official image-level test split — not to a patient-level split (see Limitations).

## Ablation Study

Feature-family ablation on the validation split with two representative models (`results/ablation_results.csv`):

| # | Feature set | n features | Random Forest acc. | RBF SVM acc. |
|---|---|---:|---:|---:|
| A | intensity | 19 | 0.8180 | 0.7682 |
| B | intensity + GLCM | 33 | 0.9020 | 0.8898 |
| C | intensity + GLCM + LBP | 47 | 0.9046 | 0.9125 |
| D | + HOG | 60 | 0.9116 | 0.9221 |
| E | + shape + gradient (all features) | 77 | 0.9213 | 0.9274 |
| F | all features + feature selection | 55 | 0.9239 | 0.9318 |
| G | selected features + weighted ensemble | 55 | — | **0.9405** (ensemble) |

Interpretation: intensity features alone are clearly insufficient (0.77–0.82); GLCM texture provides the largest single gain; LBP, HOG, shape and gradient features add smaller but consistent improvements; feature selection improves both models at equal or lower dimensionality; the ensemble provides the final boost.

## Error Analysis

62 of 1,311 test images are misclassified. The dominant pattern is **glioma predicted as meningioma (39 of 62 errors, 63%)** — an overlapping appearance of these two tumor types in single 2-D slices. Mean prediction confidence on errors is lower than on correct predictions, consistent with genuinely ambiguous images rather than an implementation defect. Artifacts: `results/predictions/final_test_predictions.csv` (per-image true/predicted label and confidence), `results/predictions/error_pairs.csv`, example grid `results/figures/error_examples.png`.

## Prediction on a New MRI Image

```bash
.venv/Scripts/python scripts/predict.py path/to/new_mri.jpg --all-probs
```

`scripts/predict.py` loads the trained artifact (`models/final_model.joblib`) and applies the same preprocessing → 78 features → 55 selected features path used during training (no refitting). Example output:

```
Model prediction      : TUMOR DETECTED
Predicted type        : glioma
Confidence            : 97.56%
```

- Primary result: **TUMOR DETECTED** or **NO TUMOR DETECTED**.
- Secondary (optional) result: predicted tumor type — glioma / meningioma / pituitary, with confidence.
- With `--all-probs`: per-class probabilities.
- The output is the **model prediction**, not a medical diagnosis.

## Web Demo

A small Flask front-end in `webapp/` exposes the same inference path over HTTP: upload an image in the browser, get the tumor / no-tumor verdict, tumor type and all four class probabilities. It reuses `scripts/predict.py` and the stored artifact — nothing is retrained and no preprocessing differs from training.

```bash
.venv/Scripts/python -m pip install -r requirements-web.txt
.venv/Scripts/python -m flask --app webapp.app run --port 5000
# open http://127.0.0.1:5000
```

Endpoints: `GET /` (UI), `POST /api/predict` (multipart field `image`, max 10 MB, JPG/PNG/BMP/TIFF), `GET /healthz`.

### Deploy on Render (free tier)

Live demo: **https://brain-mri-tumor-detection-cbk0.onrender.com**

Project overview page (Firebase Hosting): **https://brain-mri-tumor-ml.web.app** — source in `firebase-site/`, deployed with `firebase deploy --only hosting --project brain-mri-tumor-ml`.

Client-facing delivery notes, all share links and a ready-to-send summary are in `CLIENT_HANDOVER.md`.

`render.yaml` is a ready blueprint for a single free Python web service running gunicorn with one worker (`--preload`, 4 threads) so the 42 MB model stays in the 512 MB instance.

1. Push this repository to GitHub (the model bundle is committed; the dataset is not needed at runtime).
2. On Render: **New → Blueprint**, select the repo, apply. Render runs `pip install -r requirements-web.txt` and starts
   `gunicorn --preload --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT webapp.app:app`.
3. Wait for the health check on `/healthz` to pass, then open the service URL.

Without the dashboard, the same service can be created with the Render CLI:

```bash
render services create --name brain-mri-tumor-detection --type web_service \
  --repo https://github.com/harsha-vardhan-2006/brain-mri-tumor-detection-ml \
  --branch main --runtime python --plan free --region oregon \
  --build-command 'pip install --upgrade pip && pip install -r requirements-web.txt' \
  --start-command 'gunicorn --preload --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT webapp.app:app' \
  --health-check-path /healthz --env-var PYTHON_VERSION=3.13.4 --auto-deploy --confirm
```

On Git Bash for Windows, prefix CLI calls that take a path with `MSYS_NO_PATHCONV=1`, otherwise `/healthz` is rewritten to a Windows path and the health check fails.

Free instances sleep after inactivity, so the first request after a pause takes a few seconds to wake up; the first prediction after a cold start also loads the model (a few more seconds).

## Dataset

| | |
|---|---|
| Name | Brain Tumor MRI Dataset |
| Source | Kaggle — `dsv/2645886` |
| Images | 7,023 JPEG (0 corrupted) |
| Official split | Training 5,712 · Testing 1,311 |
| Classes | glioma 1,321 / 300 · meningioma 1,339 / 306 · notumor 1,595 / 405 · pituitary 1,457 / 300 (train / test) |
| Patient IDs | not available → patient-aware splitting is impossible (stated limitation) |
| Dataset-inherited issues | 103 test images byte-identical to training images; 194 exact-duplicate groups; 646 near-duplicate images within Training |

Expected directory structure after preparation:

```
data/
├── Training/
│   ├── glioma/   meningioma/   notumor/   pituitary/
└── Testing/
    ├── glioma/   meningioma/   notumor/   pituitary/
```

**The dataset is not redistributed in this repository** (~151 MB) and is excluded via `.gitignore`. Download it from Kaggle (`dsv/2645886`) under Kaggle's terms of use, then either place the archive in the project root as `archive (5).zip` or extract it directly so that `data/Training/<class>/*.jpg` and `data/Testing/<class>/*.jpg` exist.

## Reproducibility

```bash
# 1. Install dependencies
py -3.13 -m venv .venv                # Windows; any Python 3.10+ works
.venv/Scripts/python -m pip install -r requirements.txt

# 2. Obtain the dataset and prepare data/ (see Dataset section above)

# 3. Dataset audit (counts, formats, duplicates)
.venv/Scripts/python scripts/audit.py

# 4. Preprocessing validation, then feature extraction (7,023 images x 78 features, ~3 min)
.venv/Scripts/python scripts/compare_preprocessing.py
.venv/Scripts/python scripts/check_preproc_full.py
.venv/Scripts/python scripts/extract_features.py

# 5. Train all models, select the final model, evaluate once on the official test split (~5 min)
.venv/Scripts/python scripts/run_pipeline.py

# 6. Deduplicated strict re-evaluation + EDA/error figures
.venv/Scripts/python scripts/dedup_eval.py
.venv/Scripts/python scripts/eda_error_figs.py

# 7. Predict on a new MRI image
.venv/Scripts/python scripts/predict.py path/to/new_mri.jpg --all-probs
```

Seed = 42 everywhere. The master notebook `FINAL_BRAIN_MRI_ML_PROJECT.ipynb` (already executed with outputs) reproduces the full analysis end to end and can be rebuilt with `scripts/build_notebook.py` + `scripts/exec_notebook.py`. Environment used: Python 3.13.2 with the versions in `requirements.txt` (numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scikit-image 0.26, OpenCV 5.0, XGBoost 3.4.1). Expected headline numbers: test accuracy ≈ 0.953 (macro-F1 ≈ 0.949), deduplicated ≈ 0.949.

## Limitations

- **No patient IDs** in the dataset → evaluation is image-level, not patient-level, and patient overlap across splits cannot be excluded.
- **Duplicate / near-duplicate images** — the published dataset contains 103 byte-identical train/test copies and additional near-duplicates; the strict deduplicated evaluation (94.87%) is reported alongside the official-split result (95.27%).
- **ROI localization is not tumor segmentation** — shape features describe the brain region, not a tumor mask.
- **No external validation dataset** — all evaluation is on this single dataset; generalization to other scanners, protocols or populations is unknown.
- **No clinical validation** — this is a research/educational prototype, **not** a clinical diagnostic device; it must not be used for medical decisions.
- Glioma ↔ meningioma confusion remains the dominant error mode (39 of 62 test errors).

## Project Structure

```
brain-mri-tumor-detection-ml/
├── README.md                    # this file
├── FINAL_REPORT.md              # full project report
├── FINAL_RESULTS.md             # concise verified results
├── AUDIT_REPORT.md              # dataset & pipeline audit
├── LEAKAGE_AUDIT.md             # data-leakage audit
├── ATTRIBUTION.md               # provenance / attribution notes
├── requirements.txt             # dependencies
├── requirements-web.txt         # slim runtime deps for the web demo
├── render.yaml                  # Render blueprint (free web service)
├── .gitignore  .gitattributes   # repository configuration
├── FINAL_BRAIN_MRI_ML_PROJECT.ipynb      # master notebook (executed)
├── src/                         # reusable modules
│   ├── config.py                # paths, classes, seeds, constants
│   ├── preprocessing.py         # grayscale, resize, background removal, normalization
│   ├── segmentation.py          # brain-ROI localization + shape features
│   ├── features.py              # intensity / GLCM / LBP / HOG / shape / edge features
│   ├── feature_selection.py     # cleaning, correlation filter, MI / KBest / RFE
│   ├── models.py                # baselines, tuned models, ensembles
│   ├── evaluation.py            # metrics, confusion matrix, ROC plots
│   └── utils.py
├── webapp/                      # Flask demo: app.py, templates/, static/
├── scripts/                     # pipeline stages: audit → preprocessing → features → pipeline → dedup → figures → predict
├── models/                      # final_model.joblib, selected_features.json
├── results/                     # metrics, figures, confusion matrices, feature importance, predictions, features.csv
├── reports/                     # machine-readable audit & pipeline summaries (JSON)
└── data/                        # dataset location (not committed — see Dataset)
```

## License

No open-source license has been applied to this repository; all rights remain with the project author. The code is provided for academic and educational purposes.

- **Dataset**: not redistributed here — published on Kaggle (`dsv/2645886`) under its own terms of use.
- **Provenance notes** (development-time reference study, dataset and third-party notices): see `ATTRIBUTION.md`.

## Files in this repository

| Path | Contents |
|---|---|
| `README.md`, `FINAL_REPORT.md`, `FINAL_RESULTS.md`, `AUDIT_REPORT.md`, `LEAKAGE_AUDIT.md`, `ATTRIBUTION.md` | documentation, full report, verified results, database & leakage audits, provenance notes |
| `FINAL_BRAIN_MRI_ML_PROJECT.ipynb` | master notebook (executed with outputs) |
| `requirements.txt`, `.gitignore`, `.gitattributes` | environment & repository configuration |
| `src/` | reusable modules (preprocessing, segmentation, features, feature selection, models, evaluation) |
| `scripts/` | runnable pipeline stages + `predict.py` single-image inference |
| `models/` | `final_model.joblib` (trained weighted ensemble) + `selected_features.json` |
| `results/` | metrics, figures, confusion matrices, feature importance, predictions, `features.csv` (7,023 × 78 features) |
| `reports/` | machine-readable audit & pipeline summaries (JSON) |

**Intentionally excluded from version control** (see `.gitignore`): the dataset (`data/`, ~151 MB — obtain it as described in [Dataset](#dataset)), large local archive files (`*.zip`), third-party code folders reviewed during development, virtual environments, Python caches, IDE/OS files, logs, and any credential/`.env` files.
