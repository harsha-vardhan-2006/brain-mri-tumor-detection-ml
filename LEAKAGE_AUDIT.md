# LEAKAGE_AUDIT.md — Data Leakage Audit

**Scope:** every stage of `scripts/run_pipeline.py` (mirrored in `FINAL_BRAIN_MRI_ML_PROJECT.ipynb`).

## Verdict summary

| # | Leakage vector | Present? | Evidence / mitigation |
|---|---|---|---|
| 1 | Preprocessing leakage | **No** | All preprocessing is per-image and stateless (resize, Otsu background removal, 1–99 percentile stretch computed *within* each image). No cross-image statistic is ever estimated. |
| 2 | Scaling leakage | **No** | `StandardScaler` instances live inside sklearn `Pipeline`s and are fitted on the sub-train fold only; validation/test are `.transform()`-ed. Trees/forests/XGB use raw features. |
| 3 | Feature-selection leakage | **No** | Constant/NaN cleaning and the correlation filter (ρ>0.95) are computed on sub-train; MI/KBest are fit on sub-train; the selection *method* is chosen by **validation macro-F1**, never by test. Selected list saved to `models/selected_features.json`. |
| 4 | Oversampling leakage | **None used** | No SMOTE/ROS anywhere; imbalance handled with `class_weight="balanced"` only, so no synthetic samples can leak. |
| 5 | Hyperparameter leakage | **No** | Compact, pre-declared grids (time budget); no test-driven search. Validation screening only. |
| 6 | Ensemble-weight leakage | **No** | Soft-voting weights derived exclusively from **validation macro-F1** of the three members. |
| 7 | Test-set usage | **One pass** | The official test set was predicted exactly once for the headline result, after model selection, refit on train+validation. A second clearly-labeled pass (`scripts/dedup_eval.py`) only re-scores the *already saved* model on a deduplicated subset; it never refits or re-selects. |
| 8 | Duplicate-image leakage (dataset-inherited) | **Detected** ⚠️ | 103 test images are byte-identical (MD5) to training images; 312 near-duplicate cross-split pairs; 646 near-dup images within Training. These come with the Kaggle distribution. **Impact measured:** removing the 103 copies → accuracy 0.9527 → **0.9487** (macro-F1 0.9483). Result survives dedup. |
| 9 | Patient-level leakage | **Cannot be excluded** ⚠️ | The dataset has **no patient IDs**. Multiple images of the same patient could straddle the split. Stated as a limitation; patient-aware splitting is impossible with the given data. |
| 10 | Augmentation near-duplicates within Training | Detected | 646 near-identical training images (augmentation-like variants). Cross-validation folds may share near-identical items → CV numbers may be slightly optimistic. The untouched-test result is the authoritative number. |

## Dataset-side caveats (inherited, not caused by this project)

1. **103 byte-identical train→test copies** — the largest concern; quantified, reported, and neutralized by the dedup evaluation (94.87%).
2. **No patient metadata** — patient-grouped splitting cannot be performed; this is the most likely remaining source of optimistic bias in *any* model trained on this dataset.
3. **Augmentation-derived images** — the "Testing" folder likely contains augmented variants of some training cases (312 near-dup hash collisions), which no split engineering can fully undo.

## Pipeline-side guarantees

- Fit order enforced everywhere: **fit on train → transform/apply to val/test**.
- Validation used for: preprocessing variant choice, feature-selection screening, per-model comparison, ensemble weights, final model choice.
- Test used for: exactly one final metrics computation, confusion matrix, ROC, predictions export.
- The final artifact (`models/final_model.joblib`) stores the model + selected feature list so re-scoring is deterministic.

## Conclusion

No pipeline-induced leakage exists. The only leakage in the project is **inherited from the dataset distribution itself** (duplicate images across splits, no patient IDs). Both were measured: after removing byte-identical test copies, untouched-test accuracy is **0.9487** (macro-F1 0.9483) — the ≥90% claim does not rest on duplicated images.
