# Explainable Brain MRI Tumor Classification
### Image Processing · Radiomic Feature Engineering · Ensemble Classical Machine Learning

A research prototype that **classifies brain MRI images into dataset-defined categories** (glioma, meningioma, no tumor, pituitary) using **only classical machine learning** — no CNNs, no deep learning.

- **Final untouched-test accuracy: 95.27%** (macro-F1 0.9492, ROC-AUC 0.9966)
- **Deduplicated strict test: 94.87%** (103 dataset-inherited duplicate images removed)
- 78 handcrafted features per image; 55 selected leak-free
- Fully explainable: feature importances, permutation importance, ablation study

> ⚠️ This is **not** a diagnostic tool, is **not clinically validated**, and does not replace a radiologist. It is a student research/engineering project.

## Dataset

[Kaggle — Brain Tumor MRI Dataset (dsv/2645886)](https://www.kaggle.com/dsv/2645886): 7,023 JPEG MRIs with an official split — Training 5,712 / Testing 1,311 across four classes. Place the zip in the project root as `archive (5).zip` (or extract so that `data/Training/...` and `data/Testing/...` exist).

No patient IDs are available → patient-aware splitting is impossible (stated limitation).

**The dataset is not included in this repository** (~151 MB; download it from Kaggle under Kaggle's terms as described above) and it is excluded via `.gitignore`. Extract it so that `data/Training/<class>/*.jpg` and `data/Testing/<class>/*.jpg` exist.

## Installation

```bash
py -3.13 -m venv .venv                # Windows; any Python ≥3.10 works
.venv/Scripts/python -m pip install -r requirements.txt
```

## How to run (reproduce everything)

```bash
.venv/Scripts/python scripts/audit.py                  # dataset audit -> reports/audit_findings.json
.venv/Scripts/python scripts/compare_preprocessing.py  # preprocessing variant comparison (validation-based)
.venv/Scripts/python scripts/check_preproc_full.py     # full-feature confirmation of variant choice
.venv/Scripts/python scripts/extract_features.py       # 7,023 images x 78 features (~3 min)
.venv/Scripts/python scripts/run_pipeline.py           # ALL modeling + final test evaluation (~5 min)
.venv/Scripts/python scripts/dedup_eval.py             # strict deduplicated re-evaluation
.venv/Scripts/python scripts/eda_error_figs.py         # EDA + error-analysis figures
.venv/Scripts/python scripts/build_notebook.py         # regenerate master notebook
.venv/Scripts/python scripts/exec_notebook.py          # execute notebook end-to-end
```

Or open `FINAL_BRAIN_MRI_ML_PROJECT.ipynb` (already executed with outputs) and run all cells.

## Final prediction on a new MRI image

```bash
.venv/Scripts/python scripts/predict.py path/to/new_mri.jpg --all-probs
```

`scripts/predict.py` loads the trained artifact (`models/final_model.joblib`) and runs the **same** preprocessing → 78 handcrafted features → 55 selected features path used in the experiment (no re-training, no methodology change). Output:

- `TUMOR DETECTED` or `NO TUMOR DETECTED` (a `notumor` prediction means no tumor detected)
- Optional secondary result: predicted tumor type (`glioma` / `meningioma` / `pituitary`) with confidence
- With `--all-probs`: per-class probabilities

> ⚠️ Research/educational prototype — **not** a medical diagnostic device and **not** clinically validated.

## Folder structure

```
├── data/                        # Training/ Testing/ (extracted dataset)
├── src/                         # reusable modules
│   ├── config.py                # paths, classes, constants
│   ├── preprocessing.py         # grayscale, resize, bg removal, normalization, CLAHE...
│   ├── segmentation.py          # brain ROI localization + shape features + figures
│   ├── features.py              # intensity / GLCM / LBP / HOG / shape / edge features
│   ├── feature_selection.py     # cleaning, correlation filter, MI, KBest, RFE
│   ├── models.py                # baselines, tuned models, ensembles
│   ├── evaluation.py            # metrics, confusion matrix, ROC plots
│   └── utils.py
├── scripts/                     # runnable pipeline stages (order above)
├── results/
│   ├── features.csv             # 7,023 x (78 features + ids)
│   ├── feature_metadata.csv
│   ├── ablation_results.csv
│   ├── figures/                 # ROC, preprocessing variants, samples, errors
│   ├── metrics/                 # final_metrics.csv, per-class, all_model_results.csv
│   ├── confusion_matrices/      # final + dedup confusion matrices
│   ├── feature_importance/      # top_features.csv/png, permutation_importance.csv
│   └── predictions/             # final test predictions, error pairs
├── models/                      # final_model.joblib, selected_features.json
├── reports/                     # audit findings, pipeline summary (JSON)
├── FINAL_BRAIN_MRI_ML_PROJECT.ipynb   # master notebook (executed)
├── AUDIT_REPORT.md   LEAKAGE_AUDIT.md   FINAL_RESULTS.md   FINAL_REPORT.md
├── requirements.txt  README.md
```

## Expected outputs

| Artifact | Where |
|---|---|
| Final metrics | `results/metrics/final_metrics.csv` |
| Per-class table | `results/metrics/final_per_class.csv` |
| Confusion matrix | `results/confusion_matrices/final_confusion_matrix.png` |
| ROC curves | `results/figures/final_roc_curves.png` |
| Feature importance | `results/feature_importance/top_features.csv` + `.png` |
| Ablation table | `results/ablation_results.csv` |
| Selected features | `models/selected_features.json` |
| Trained ensemble | `models/final_model.joblib` |
| Dedup evaluation | `results/metrics/dedup_metrics.csv` |

## Method summary

1. **Preprocessing** (validated on a 1,000-image split): grayscale → 192×192 → Otsu background removal → 1–99% intensity stretch. CLAHE/denoising/morphology were tested and **not** used (lower validation accuracy).

2. **ROI localization** (not tumor segmentation): Otsu + morphology + largest connected component → brain mask for shape features.
3. **Features (78):** first-order intensity stats · multi-distance/angle GLCM (64 levels, mean+std aggregated) · uniform LBP histograms · compact HOG · ROI shape descriptors · Sobel/Canny gradient statistics.
4. **Leak-free selection:** cleaning + correlation filter (ρ>0.95) fitted on sub-train; MI/KBest screened on validation → 55 features.
5. **Models:** LR, KNN, DT, RF, Linear SVM, RBF SVM (+ tuned RF/XGB/SVM) → soft & weighted ensembles (SVM+RF+XGB), hierarchical two-stage classifier.
6. **Selection & test:** best validation macro-F1 → weighted ensemble → single untouched-test evaluation.

## Limitations

- No patient IDs → possible patient-level overlap across splits (inflates metrics in principle).
- 103 test images are byte-identical to training images **in the published dataset**; dedup evaluation still reaches 94.87%.
- ROI localization is not tumor segmentation; shape features describe the brain region.
- Glioma↔meningioma confusion is the dominant error mode (39 of 62 test errors).
- Single-domain JPEG data; no external validation cohort; research prototype only.

## License / attribution

Dataset: Kaggle dsv/2645886. Reference implementation studied: [Varsini-Sakthi/Brain-Tumor-Classification-Using-Radiomics-and-Machine-Learning](https://github.com/Varsini-Sakthi/Brain-Tumor-Classification-Using-Radiomics-and-Machine-Learning) (audited and substantially extended, not copied — see `AUDIT_REPORT.md`).

## Files in this repository

| Path | Contents |
|---|---|
| `README.md`, `FINAL_REPORT.md`, `FINAL_RESULTS.md`, `AUDIT_REPORT.md`, `LEAKAGE_AUDIT.md` | documentation, final report, results, dataset/leakage audits |
| `FINAL_BRAIN_MRI_ML_PROJECT.ipynb` | master notebook (executed with outputs) |
| `requirements.txt`, `.gitignore`, `.gitattributes` | environment & repo configuration |
| `src/` | reusable modules (config, preprocessing, segmentation, features, feature_selection, models, evaluation, utils) |
| `scripts/` | runnable pipeline stages (audit → preprocessing comparison → feature extraction → pipeline → dedup eval → figures → notebook build/exec → **predict.py** single-image inference) |
| `models/` | `final_model.joblib` (trained weighted ensemble) + `selected_features.json` |
| `results/` | metrics, figures, confusion matrices, feature importance, predictions, `features.csv` (7,023 × 78 features) |
| `reports/` | machine-readable audit & pipeline summaries (JSON) |

**Intentionally excluded** (see `.gitignore`): the Kaggle dataset (`data/`, ~151 MB — obtain it as described in [Dataset](#dataset)), large local archives (`*.zip`), the third-party `reference_repo/`, virtual environments, caches, logs, and any credential files.
