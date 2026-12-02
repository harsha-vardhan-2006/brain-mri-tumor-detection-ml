# Client Handover — Brain MRI Tumor Detection (Image Processing + Classical ML + Web App)

**Prepared:** 2 December 2026
**Status:** Delivered — model trained, evaluated, web application deployed, project page published.

---

## 1. Links to share

| What | Link | Notes |
|---|---|---|
| **Project showcase page** (send this to the client first) | https://brain-mri-tumor-ml.web.app | Firebase Hosting. Overview, pipeline, results, all links, disclaimer. |
| **Live web application** (upload an MRI) | https://brain-mri-tumor-detection-cbk0.onrender.com | Render free tier. First request after inactivity takes a few seconds. |
| **Source code & artifacts** | https://github.com/harsha-vardhan-2006/brain-mri-tumor-detection-ml | Public repository. Code, trained model, results, notebook. |
| **Render service dashboard** | https://dashboard.render.com/web/srv-dc7pkip5efls739be3d0 | Logs, health checks, manual redeploys. Owner access only. |
| **Firebase console** | https://console.firebase.google.com/project/brain-mri-tumor-ml/overview | Hosting for the project page. Owner access only. |
| **Health endpoint** (uptime monitors) | https://brain-mri-tumor-detection-cbk0.onrender.com/healthz | Returns `{"ok":true,"model_present":true,"model_loaded":true}`. |

A ready-to-paste message for the client is in section 7.

---

## 2. What was built

An end-to-end biomedical image-processing and classical machine-learning system for brain MRI analysis, plus a browser interface.

1. A brain MRI image is uploaded in the browser.
2. It is preprocessed exactly as during training (grayscale, 192×192 resize, Otsu background suppression with largest-component selection, robust 1st–99th percentile intensity normalization).
3. **78 handcrafted features** are extracted: intensity statistics (20), GLCM texture (14), LBP (14), HOG (13), ROI shape (11), gradient/edge (6).
4. **55 features** are kept by a leak-free correlation filter fitted on training data only.
5. A **weighted soft-voting ensemble** of RBF-SVM + Random Forest + XGBoost returns the prediction.
6. The UI shows the tumor / no-tumor verdict, the tumor subtype, confidence and all four class probabilities.

No deep learning / CNNs are used anywhere. The web application reuses the shipped `models/final_model.joblib` — nothing is retrained or altered at serving time, so the web result is identical to the command-line pipeline.

---

## 3. Verified results

Single evaluation on the dataset's official image-level test split (n = 1,311):

| Metric | Value |
|---|---:|
| Accuracy | **0.9527 (95.27%)** |
| Balanced accuracy | 0.9486 |
| Macro precision | 0.9526 |
| Macro recall | 0.9486 |
| Macro-F1 | **0.9492** |
| Weighted F1 | 0.9524 |
| ROC-AUC (one-vs-rest, macro) | 0.9966 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.9809 | 0.8567 | 0.9146 | 300 |
| Meningioma | 0.8758 | 0.9444 | 0.9088 | 306 |
| No tumor | 0.9830 | 1.0000 | 0.9914 | 405 |
| Pituitary | 0.9707 | 0.9933 | 0.9819 | 300 |

**Strict deduplicated re-evaluation:** the published dataset contains 103 test images byte-identical to training images. Re-scoring the already trained model with those removed (n = 1,208, no refitting) gives **94.87% accuracy, 0.9483 macro-F1**.

**Error profile:** 62 of 1,311 test images are misclassified; 39 of those (63%) are glioma predicted as meningioma — an overlapping appearance in single 2-D slices.

---

## 4. Deployment summary

| Layer | Where | Configuration |
|---|---|---|
| ML model | Committed artifact | `models/final_model.joblib` (43 MB) + `models/selected_features.json` |
| Web backend | **Render** — `srv-dc7pkip5efls739be3d0` | Flask + gunicorn `--preload --workers 1 --threads 4`, free plan, Oregon, health check `/healthz` |
| Project page | **Firebase Hosting** — project `brain-mri-tumor-ml` | Static HTML/CSS, site `brain-mri-tumor-ml.web.app` |
| Source | GitHub | `main` branch, public repository |

The Render service was created from the public repository URL, so pushing to GitHub does **not** automatically trigger a redeploy. After a code change, redeploy manually:

```bash
MSYS_NO_PATHCONV=1 ./.tools/render.exe deploys create srv-dc7pkip5efls739be3d0 --confirm
```

Connecting the Render GitHub app in the dashboard would enable automatic deploys. Redeploying the Firebase page after editing `firebase-site/public/`:

```bash
firebase deploy --only hosting --project brain-mri-tumor-ml
```

---

## 5. Delivered artifacts

| File | Contents |
|---|---|
| `README.md` | Full technical documentation, dataset, reproducibility |
| `FINAL_REPORT.md` | Complete project report and methodology |
| `FINAL_RESULTS.md` | Concise verified results |
| `AUDIT_REPORT.md` | Dataset audit — counts, formats, duplicates |
| `LEAKAGE_AUDIT.md` | Data-leakage audit |
| `ATTRIBUTION.md` | Provenance and third-party notices |
| `FINAL_BRAIN_MRI_ML_PROJECT.ipynb` | Executed master notebook |
| `src/` | Preprocessing, segmentation, features, selection, models, evaluation |
| `scripts/` | Pipeline stages + `predict.py` single-image inference |
| `webapp/` | Flask app, templates, static assets |
| `firebase-site/public/` | Static project showcase page |
| `render.yaml`, `firebase.json` | Deployment configuration |
| `models/final_model.joblib` | Trained ensemble (required at runtime) |
| `results/` | Metrics, figures, confusion matrices, predictions, `features.csv` |

---

## 6. Using the model directly

```bash
.venv/Scripts/python scripts/predict.py path/to/mri.jpg --all-probs
```

Expected response shape from `POST /api/predict` (multipart field `image`, max 10 MB, JPG/PNG/BMP/TIFF):

```json
{
  "ok": true,
  "prediction": "TUMOR DETECTED",
  "tumor_detected": true,
  "subtype": "glioma",
  "confidence": 0.9756,
  "top_class": "glioma",
  "low_confidence": false,
  "probabilities": { "glioma": 0.9756, "meningioma": 0.0192, "notumor": 0.0021, "pituitary": 0.0031 }
}
```

---

## 7. Message to send the client

> Hi — the brain MRI tumor detection project is complete and deployed.
>
> **Project overview & results:** https://brain-mri-tumor-ml.web.app
> **Live demo (upload an MRI):** https://brain-mri-tumor-detection-cbk0.onrender.com
> **Source code:** https://github.com/harsha-vardhan-2006/brain-mri-tumor-detection-ml
>
> The system uses classical image processing and handcrafted features with an SVM / Random Forest / XGBoost ensemble — no deep learning. Verified accuracy is **95.27%** on the official test split (94.87% after removing duplicate images), with 0.9492 macro-F1 and 0.9966 ROC-AUC across 1,311 held-out images. The full report, dataset audit, leakage audit and executed notebook are attached.
>
> Please note: this is a research and educational prototype. It is not a clinical diagnostic device, it has not been clinically validated, and it does not replace a radiologist — outputs are model predictions, not medical diagnoses.
>
> The demo runs on a free hosting tier, so the first request after a period of inactivity may take a few seconds to wake up.

---

## 8. Known limitations (stated openly)

- No patient IDs in the dataset → evaluation is image-level, not patient-level.
- 103 byte-identical train/test duplicates and additional near-duplicates exist in the published dataset; the strict deduplicated result is reported alongside the official one.
- ROI localization is brain-region localization, **not** tumor segmentation.
- No external validation dataset — generalization to other scanners, protocols or populations is unknown.
- No clinical validation; not for medical use.
- Glioma ↔ meningioma confusion is the dominant error mode.
