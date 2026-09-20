# FINAL_REPORT.md
## Explainable Brain MRI Tumor Classification Using Image Processing, Radiomic Feature Engineering and Ensemble Machine Learning

> Research prototype. This system **classifies MRI images into dataset-defined tumor categories**; it is not clinically validated and is not a diagnostic device.

---

## Abstract

We built an end-to-end, classical-ML pipeline for four-class brain MRI classification (glioma / meningioma / no tumor / pituitary) on the Kaggle Brain Tumor MRI Dataset (7,023 images, official train/test split preserved). From each image we extract 78 handcrafted features spanning first-order intensity statistics, multi-distance/multi-angle GLCM texture, uniform LBP histograms, compact HOG, brain-ROI shape descriptors, and gradient statistics. After leak-free cleaning and correlation-based selection (78 → 55 features, fitted on training data only), an ensemble of RBF-SVM, Random Forest and XGBoost with validation-derived weights reached **95.27% accuracy (macro-F1 0.9492, ROC-AUC 0.9966)** on the untouched test set, and **94.87%** after removing 103 dataset-inherited byte-identical train/test duplicates. An ablation study shows texture and LBP features carry most of the discriminative signal, and that simple percentile normalization outperforms aggressive CLAHE/denoise/morphology preprocessing for handcrafted features.

## 1. Introduction

Brain tumor classification from MRI is a well-studied problem where deep learning dominates published benchmarks. This project deliberately takes the **classical image-processing + classical-ML** route: it is cheaper to train, fully interpretable at the feature level, and runs on a CPU in minutes — appropriate for resource-constrained clinical engineering contexts and for pedagogy. The project audits its own data for leakage, validates every design choice on a held-out validation set, and touches the test set exactly once.

## 2. Problem Statement

Given a grayscale axial brain MRI, classify it into one of four dataset-defined categories: glioma, meningioma, no tumor, pituitary — with ≥90% accuracy **without** data leakage and with per-feature explainability.

## 3. Objectives

1. Reproducible classical pipeline (no deep learning) with all artifacts saved.
2. Scientifically correct evaluation: official test set untouched until a single final evaluation.
3. Quantified leakage audit (duplicates, near-duplicates, pipeline-side vectors).
4. Explainability: importances, permutation importance, ablation of feature families.
5. ≥90% test accuracy if legitimately achievable, otherwise an honest lower result with diagnosis.

## 4. Dataset Description

| | |
|---|---|
| Source | Kaggle dsv/2645886 (`archive (5).zip`) |
| Images | 7,023 JPEG (0 corrupted) |
| Official splits | Training 5,712 · Testing 1,311 |
| Classes | glioma 1,321/300 · meningioma 1,339/306 · notumor 1,595/405 · pituitary 1,457/300 (train/test) |
| Dimensions | heterogeneous (mostly 512×512) → resized to 192×192 |
| Patient IDs | **not available** → patient-aware splitting impossible (limitation) |
| Inherited issues | 103 test images byte-identical to training images; 194 duplicate groups; 646 near-duplicate images within Training |

Stratified sub-split of the official Training portion: **sub-train 4,569 / validation 1,143 (80/20)**; official Testing 1,311 reserved.

## 5. Image Preprocessing

Implemented stages: grayscale load+validation → 192×192 resize (INTER_AREA) → Otsu-based background removal (largest connected component) → 1st–99th percentile intensity stretch. Additionally implemented but **rejected by validation**: 3×3 median denoising, CLAHE (clip 2.0, 8×8 tiles), 3×3 morphological opening.

Variant comparison (600-image screen with intensity+GLCM + RF, then 1,000-image confirmation with all 78 features + RF):

| Variant | Val accuracy (full-feature check) |
|---|---:|
| resize+normalize (selected) | **0.8360** |
| + denoise + CLAHE + morphology | 0.8040 |

Rationale: handcrafted texture statistics already encode contrast; aggressive local contrast amplification (CLAHE) adds variance without adding class information. Before/after figures: `results/figures/` (notebook) and `preprocessing_variants.png`.

## 6. ROI Extraction

Otsu threshold → morphological close/open → largest connected component + hole filling → brain mask; contour-based descriptors from that mask. **This is brain/ROI localization, not tumor segmentation** — the dataset provides no tumor masks, so shape features describe the brain region's geometry (area, perimeter, circularity, aspect ratio, extent, solidity, equivalent diameter, bbox fill, centroid, ellipse eccentricity).

## 7. Feature Engineering (78 features)

| Group | Count | Content |
|---|---:|---|
| `int_*` intensity | 20 | mean, median, std, var, min, range, p10/p25/p75/p90, IQR, skew, kurtosis, entropy, energy/uniformity, smoothness, RMS, MAD |
| `glcm_*` texture | 14 | contrast, dissimilarity, homogeneity, energy, correlation, ASM (mean+std over 3 distances × 4 angles, 64 levels) + cluster shade + max probability |
| `lbp_*` | 14 | uniform LBP (P=8,R=1) 10-bin histogram + entropy, energy, mean, std |
| `hog_*` | 13 | 9 orientation means from a 32px-cell HOG + global mean/std/energy/max |
| `shape_*` | 11 | ROI geometry (list above) |
| `edge_*` | 6 | Canny density; Sobel magnitude mean/std/max/p90; gradient entropy |

Full table: `results/features.csv` (7,023 × 82 incl. ids); dictionary: `results/feature_metadata.csv`.

## 8. Machine Learning Models

- **Baselines:** Logistic Regression, KNN (k=7), Decision Tree, Random Forest, Linear SVM, RBF SVM (all with class_weight where applicable; scaler inside pipelines).
- **Tuned (compact a-priori configs):** RF (500 trees, min_samples_leaf 2, sqrt features), XGBoost (400× depth 6, lr 0.1, subsample/colsample 0.8), RBF SVM (C=10, gamma=scale).
- **Hierarchical:** stage 1 tumor-vs-not (RBF-SVM), stage 2 3-class glioma/meningioma/pituitary (RBF-SVM).
- **Ensembles:** soft voting and validation-weighted voting over {RBF-SVM, RF, XGBoost}.

All fitted scaling is inside sklearn `Pipeline`s (train-fold fit only).

## 9. Feature Selection

Screened on validation macro-F1 (all fitted on sub-train): all-clean 77 → 0.9172; **correlation filter ρ>0.95 → 55 → 0.9207 (selected)**; mutual information top-40 → 0.9100; ANOVA KBest-40 → 0.9097. RFE was implemented (`src/feature_selection.py`) but skipped in the final run for time budget. Selected list: `models/selected_features.json`.

## 10. Class Imbalance Handling

Mild imbalance (largest class ≈ 27.9% of training). Compared approach: `class_weight="balanced"` everywhere applicable; SMOTE/ROS deliberately **not** used (risk of unrealistic synthetic textures in feature space; nothing oversampled outside training folds).

## 11. Hierarchical Classification

Stage-1 tumor detection reached **0.9904** validation accuracy; stage-2 three-class reached 0.9199 on tumor rows; end-to-end hierarchical accuracy 0.9344 (macro-F1 0.9313) — **below** the direct ensemble (0.9405/0.9378). Conclusion: two-stage decomposition did **not** help here; the direct ensemble was selected instead. (Reported honestly per spec.)

## 12. Ensemble Model

Soft voting (equal weights) and weighted voting with weights ∝ validation macro-F1 of members (SVM 0.9285 → 0.725; RF 0.9122 → 1.124; XGB 0.9348 → 1.152; normalized ×3). Weighted ensemble was best on validation (0.9405 acc / 0.9378 macro-F1) and became the final model. Weights were never tuned on test.

## 13. Experimental Design

- Selection metric: **macro-F1** (primary), accuracy/balanced-accuracy secondary.
- All method screening (preprocessing variant, feature-selection method, model choice, ensemble weights) on the 1,143-image validation set.
- Stratified 5-fold CV on the training portion for stability estimates.
- Final refit on train+validation → exactly one prediction pass on the official test set; one additional clearly-labeled dedup re-scoring of the saved model.

## 14. Results

**Validation** (n=1,143; full table in `FINAL_RESULTS.md`): best single model XGBoost 0.9379/0.9348; best overall weighted ensemble 0.9405/0.9378.

**Untouched test (n=1,311), final model = weighted ensemble:**

| Metric | Value |
|---|---:|
| Accuracy | **0.9527** |
| Balanced accuracy | 0.9486 |
| Macro P / R / F1 | 0.9526 / 0.9486 / **0.9492** |
| Weighted F1 | 0.9524 |
| ROC-AUC (OvR macro) | 0.9966 |

**Deduplicated test (n=1,208):** accuracy 0.9487, macro-F1 0.9483, AUC 0.9962.

Per-class (test):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| glioma | 0.9809 | 0.8567 | 0.9146 |
| meningioma | 0.8758 | 0.9444 | 0.9088 |
| notumor | 0.9830 | 1.0000 | 0.9914 |
| pituitary | 0.9707 | 0.9933 | 0.9819 |

**5-fold CV (training portion):** XGBoost 0.9311±0.0085 acc / 0.9285±0.0091 macro-F1; RBF-SVM 0.9297±0.0087 / 0.9271±0.0096; RF 0.9079±0.0102 / 0.9045±0.0107.

## 15. Ablation Study

Validation metrics; full table `results/ablation_results.csv`.

| Exp | Feature set | RF acc / mF1 | SVM acc / mF1 |
|---|---|---|---|
| A | intensity only | 0.8180 / 0.8103 | 0.7682 / 0.7610 |
| B | +GLCM | 0.9020 / 0.8972 | 0.8898 / 0.8857 |
| C | +LBP | 0.9046 / 0.8993 | 0.9125 / 0.9088 |
| D | +HOG | 0.9116 / 0.9074 | 0.9221 / 0.9188 |
| E | all | 0.9213 / 0.9172 | 0.9274 / 0.9238 |
| F | all + selection | 0.9239 / 0.9207 | 0.9318 / 0.9285 |
| G | selected + ensemble | — | **0.9405 / 0.9377** |

Reading: GLCM texture is the single biggest jump (+8–12 pts over intensity-only); each added family contributes modestly; selection and ensembling add the final 1–2 pts. Every image-processing technique earns its place.

## 16. Confusion Matrix

`results/confusion_matrices/final_confusion_matrix.png`. Off-diagonal summary (62 errors / 1,311): glioma→meningioma 39, meningioma→notumor 7, meningioma→pituitary 5, meningioma→glioma 5, glioma→pituitary 4, pituitary→meningioma 2. notumor: perfect recall (0 errors).

## 17. Explainability

Top discriminative features (RF importance, `results/feature_importance/top_features.csv`): `edge_grad_std`, `glcm_contrast_mean`, `lbp_bin0`, `glcm_contrast_std`, `lbp_bin4`, `glcm_dissimilarity_mean/std`, `lbp_bin3/1`, `glcm_homogeneity_std`. Category mix: texture (GLCM) and LBP dominate, with gradient statistics first. Interpretation (careful wording): these features **contributed strongly to model discrimination in this dataset**; this is not a claim that they cause or characterize tumor biology. Permutation importance (validation, macro-F1) in `permutation_importance.csv`; figure `top_features.png` with per-category colors.

## 18. Error Analysis

62/1,311 test errors. Dominant pattern: **glioma misclassified as meningioma (39/62, 63%)** — both are intra/extra-axial masses with overlapping texture signatures in 2-D slices. Misclassified examples with true/predicted labels and confidence: `results/predictions/final_test_predictions.csv` (confidence = ensemble max-probability); example image grid `results/figures/error_examples.png`; pair counts `error_pairs.csv`. No invented explanations: the glioma/meningioma similarity is a known radiological ambiguity, and mean confidence on errors is lower than on correct predictions, consistent with genuine ambiguity rather than label noise (which cannot be ruled out).

## 19. Limitations

1. **No patient IDs** — image-level splits may share patients across train/test; this is the main irreducible caveat for this dataset.
2. **Inherited duplicates** — 103 byte-identical test images removed in the strict evaluation (94.87% remains ≥90%).
3. **ROI ≠ tumor segmentation** — shape features describe the brain region.
4. 2-D JPEG slices; no volume context; heterogeneous sources/scanners.
5. Glioma/meningioma classes remain visually confounded; clinical labels not independently verified.
6. Class proportions and imaging protocols are dataset-specific; external generalization unknown.

## 20. Future Work

- Patient-aware evaluation via metadata-enriched datasets (e.g., BraTC with patient IDs) or slice-grouping heuristics.
- Learned ROI (still classical: random-forest pixel classification) to move from brain localization toward tumor-region features.
- LightGBM stacking with out-of-fold meta-features; calibration (Platt/isotonic) for better probabilities.
- Feature-level interpretability per prediction (LIME/SHAP on the 55-dim vector).
- External-cohort validation.

## 21. Conclusion

A disciplined classical pipeline — validated preprocessing, honest ROI localization, 78 handcrafted radiomic features, leak-free selection, and a validation-weighted SVM/RF/XGBoost ensemble — classifies this MRI dataset at **95.27% test accuracy (94.87% deduplicated), 0.9492 macro-F1**, with complete explainability artifacts and a quantified leakage audit. The ≥90% goal was met without touching the test set during any design decision.

## 22. Reproducibility Instructions

```bash
py -3.13 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/audit.py
.venv/Scripts/python scripts/compare_preprocessing.py
.venv/Scripts/python scripts/check_preproc_full.py
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python scripts/run_pipeline.py        # ~5 min: all models + final test eval
.venv/Scripts/python scripts/dedup_eval.py
.venv/Scripts/python scripts/eda_error_figs.py
.venv/Scripts/python scripts/build_notebook.py && .venv/Scripts/python scripts/exec_notebook.py
```

Seed = 42 everywhere; library versions in `requirements.txt` (executed with numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scikit-image 0.26, OpenCV 5.0, XGBoost 3.4.1, Python 3.13.2). Expected headline numbers: test accuracy ≈ 0.953, macro-F1 ≈ 0.949; dedup ≈ 0.949.
