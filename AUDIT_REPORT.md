# AUDIT_REPORT.md — Dataset & Existing-Code Audit

**Project:** Brain MRI Tumor Detection Using Image Processing and Classical Machine Learning (classical ML only)
**Audited:** Kaggle *Brain Tumor MRI Dataset* (`archive (5).zip`, dsv/2645886) and this project's own pipeline artifacts
**Audit tooling:** `scripts/audit.py` → `reports/audit_findings.json`

---

## 1. Dataset inventory

| Item | Finding |
|---|---|
| Total images | **7,023** (prompt said ~7,022; actual count is 7,023) |
| Official splits | `Training/` = **5,712**, `Testing/` = **1,311** |
| Classes | glioma, meningioma, notumor, pituitary (4) |
| Formats | 100% JPEG (`.jpg`) |
| Corrupted/unreadable | **0** |

Class counts:

| Class | Training | Testing |
|---|---:|---:|
| glioma | 1,321 | 300 |
| meningioma | 1,339 | 306 |
| notumor | 1,595 | 405 |
| pituitary | 1,457 | 300 |
| **total** | **5,712** | **1,311** |

Mild imbalance (notumor is largest, ~27% of training); handled with `class_weight="balanced"` and validation-based comparison.

## 2. Image dimensions

Highly variable: `512×512` (4,742), `225×225` (332), `630×630` (90), plus many others (top-10 shown in `reports/audit_findings.json`). All are axially sliced, grayscale-style MRIs. → **consistent resize to 192×192** was made part of preprocessing.

## 3. Duplicates & near-duplicates

| Check | Result |
|---|---|
| Exact duplicate groups (MD5, whole dataset) | **194 groups** |
| Test images **byte-identical** to a training image | **103** ⚠️ |
| Near-duplicate groups inside Training (16×16 average hash) | 646 images in ~330 groups (augmentation-like variants) |
| Test images hash-colliding with training (near-dup) | 312 pairs |

**Interpretation:** the duplicates are inherited from the Kaggle distribution (it contains augmented/derived images), not introduced by this project. The **103 exact train→test copies are dataset-level train/test contamination**. Consequence handling:

- The official split was preserved for the headline result (per the spec).
- A **strict deduplicated evaluation** (`scripts/dedup_eval.py`) excludes those 103 images → accuracy drops only from **0.9527 → 0.9487** (macro-F1 0.9492 → 0.9483), so the result is **not** dependent on duplicated images.
- Patient IDs do not exist in this dataset, so patient-aware splitting is impossible; image-level overlap across patients cannot be fully excluded (stated as a limitation).

## 4. Review of a Prior Implementation (Development-Time Audit)

What it does well:

- Clean loading of the MAT dataset with image + tumor mask + patient ID
- First-order stats (mean/std/min/max/skew/kurtosis) computed **inside the tumor mask**
- GLCM features with 64-level quantization
- Correct `train_test_split(stratify=...)`, scaling fitted on train only, LR/RF/XGB comparison, ROC-AUC OvR, SHAP

What we adopted:

- 64-level GLCM quantization idea; first-order statistic set; stratified splitting discipline; scaler-fit-on-train pattern; OvR ROC-AUC reporting.

What we improved substantially:

| Aspect | Reference | This project |
|---|---|---|
| Features | 11 (6 first-order + 5 GLCM, single d/θ) | **78** across 6 groups (multi-distance/multi-angle GLCM aggregated mean+std, LBP uniform histograms, compact HOG, ROI shape, gradient/edge stats) |
| Segmentation | Uses ground-truth tumor masks from MAT files | No masks exist → honest **brain ROI localization** (Otsu + morphology + largest component), shape features describe the brain, not tumors |
| Split | Random split of one pool | **Official train/test preserved** + stratified 80/20 sub-train/validation |
| Model selection | Reported on test split directly | Selection by **validation macro-F1**; test touched once |
| Preprocessing | Fixed chain | **Compared 5 variants on validation**, chose the simplest (data-driven) |
| Imbalance | class_weight only | class_weight + validation-only weighting in ensemble |
| Evaluation | Accuracy + report | Full suite: acc, balanced acc, macro/weighted P/R/F1, per-class, CM, ROC-AUC, **dedup re-evaluation**, **ablation study**, error analysis, CV with std |

## 5. Leakage checks on our own pipeline

| Check | Status |
|---|---|
| Preprocessing before split? | Feature *extraction* is per-image stateless (resize/normalize are image-local); no statistic crosses the split. ✅ |
| Scaling fitted only on train | Yes — `StandardScaler` lives inside sklearn `Pipeline`s fitted on sub-train. ✅ |
| Feature selection on train only | Yes — cleaning, correlation filter, MI/KBest all fit on sub-train; method chosen by **validation**, never test. ✅ |
| Oversampling | Not used; class weights instead. Nothing oversampled before splitting. ✅ |
| Hyperparameters | Fixed compact grids chosen a priori + validation screening; no test-driven search. ✅ |
| Ensemble weights | Derived from **validation macro-F1** only. ✅ |
| Test set usage | Exactly one evaluation pass at the end (+ one clearly-labeled dedup re-evaluation of the *saved* model, no refitting). ✅ |

## 6. Audit conclusions

1. Dataset is complete and readable (7,023 images, 0 corrupted).
2. The dataset itself carries **inherited train/test duplication** (103 exact copies) — quantified and neutralized via the dedup evaluation (still ≥94.8%).
3. The prior implementation reviewed during development is limited (11 features, mask-dependent, test-visible model selection); this project's design addresses those weaknesses with 78 features, mask-free ROI localization and validation-based model selection. See `ATTRIBUTION.md` for provenance notes.
4. Our pipeline is leak-free by construction: every fitted operation sees training data only, and the official test set was evaluated exactly once for the headline result.
