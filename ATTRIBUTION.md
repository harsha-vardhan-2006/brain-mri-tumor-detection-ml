# Attribution & Provenance Notes

**Project:** Brain MRI Tumor Detection Using Image Processing and Classical Machine Learning (B.Tech final-year project).

## Project implementation

The implementation in this repository — `src/`, `scripts/`, `FINAL_BRAIN_MRI_ML_PROJECT.ipynb`, the configuration files, documentation and all result artifacts — was developed for this project. The machine-learning methodology, experiments, feature set and results are those reported in `FINAL_REPORT.md` / `FINAL_RESULTS.md`.

## Development-time reference study

During development, one open-source reference implementation was studied for methodological comparison:

> `Varsini-Sakthi/Brain-Tumor-Classification-Using-Radiomics-and-Machine-Learning`

That repository included no license file at the time of review, so no license terms apply to it, and no files from it are redistributed in this repository. The study informed methodology decisions only (for example: 64-level GLCM quantization, a standard first-order intensity statistics set, stratified splitting discipline, fitting feature scalers on training data only, and one-vs-rest ROC-AUC reporting) — all of which are common practice in the classical image-processing and machine-learning literature. The development-time review record is preserved in `AUDIT_REPORT.md` (Section 4).

## Dataset attribution

Kaggle — *Brain Tumor MRI Dataset* (`dsv/2645886`). The dataset is **not** redistributed in this repository; see `README.md` (Dataset section) for acquisition instructions, and comply with the dataset's own terms of use.

## Licensing status

This repository currently ships **no** `LICENSE` file: no open-source license has been applied to this code, and all rights remain with the project author. Rights to the dataset remain with the dataset publisher.
