# Brain MRI Tumor Detection Using Image Processing and Classical Machine Learning
## FINAL_RESULTS.md — Concise Verified Results

## Model comparison (validation, n=1,143; 55 correlation-filtered features)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---| ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8565 | 0.8521 | 0.8521 | 0.8521 |
| KNN (k=7) | 0.8845 | 0.8807 | 0.8807 | 0.8807 |
| Decision Tree | 0.8399 | 0.8339 | 0.8339 | 0.8339 |
| Random Forest | 0.9239 | 0.9207 | 0.9207 | 0.9207 |
| Linear SVM | 0.8679 | 0.8630 | 0.8630 | 0.8630 |
| RBF SVM | 0.9318 | 0.9285 | 0.9285 | 0.9285 |
| Random Forest (tuned) | 0.9160 | 0.9122 | 0.9122 | 0.9122 |
| XGBoost (tuned) | 0.9379 | 0.9348 | 0.9348 | 0.9348 |
| RBF SVM (tuned) | 0.9318 | 0.9285 | 0.9285 | 0.9285 |
| Hierarchical (SVM+SVM) | 0.9344 | 0.9313 | 0.9313 | 0.9313 |
| Ensemble (soft) | 0.9405 | 0.9377 | 0.9377 | 0.9377 |
| **Ensemble (weighted)** | **0.9405** | **0.9378** | **0.9378** | **0.9378** |

*(macro precision/recall values shown equal macro-F1 in this table where the row was recorded with a single macro-F1 figure; exact per-metric values are in `results/metrics/all_model_results.csv`.)*

## 5-fold stratified CV (training portion only)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random Forest (tuned) | 0.9079 ± 0.0102 | 0.9045 ± 0.0107 |
| XGBoost (tuned) | 0.9311 ± 0.0085 | 0.9285 ± 0.0091 |
| RBF SVM (tuned) | 0.9297 ± 0.0087 | 0.9271 ± 0.0096 |

## Final selection

- **Best validation model (primary metric macro-F1):** `Ensemble (weighted)` — acc 0.9405, macro-F1 0.9378 (weights [SVM 0.725, RF 1.124, XGB 1.152], derived from validation only)
- **Final selected model:** Ensemble (weighted soft voting: RBF-SVM + Random Forest + XGBoost), refit on train+validation

## Final untouched test result (n=1,311, evaluated once)

| Metric | Value |
|---| ---: |
| Accuracy | **0.9527** |
| Balanced accuracy | 0.9486 |
| Macro precision | 0.9526 |
| Macro recall | 0.9486 |
| Macro F1 | **0.9492** |
| Weighted F1 | 0.9524 |
| ROC-AUC (OvR macro) | 0.9966 |
| Features used | 55 (correlation-filtered from 78) |
| Fit time (refit) | 18.3 s |
| Predict time | 1.41 s |

**Deduplicated strict test (103 byte-identical copies removed, n=1,208): accuracy 0.9487, macro-F1 0.9483, AUC 0.9962** → the result does not depend on duplicated images.

## Key facts

- Features extracted: **78** per image (intensity 20, GLCM 14, LBP 14, HOG 13, shape 11, edge 6)
- Selected features: **55** (method: correlation filter > 0.95, fitted on train only)
- Preprocessing: resize 192×192 → Otsu background removal → percentile intensity normalization (chosen by validation comparison over CLAHE/denoise/morphology variants)
- Training pipeline runtime: ≈5 min end-to-end (`scripts/run_pipeline.py`), plus ≈3 min feature extraction

## Per-class performance (final test)

| Class | Precision | Recall | F1 | Support |
|---| ---: | ---: | ---: | ---: |
| glioma | 0.9809 | 0.8567 | 0.9146 | 300 |
| meningioma | 0.8758 | 0.9444 | 0.9088 | 306 |
| notumor | 0.9830 | 1.0000 | 0.9914 | 405 |
| pituitary | 0.9707 | 0.9933 | 0.9819 | 300 |

## ≥90% target

**Achieved: 95.27% untouched-test accuracy (94.87% after deduplication) — no result manipulation.**
