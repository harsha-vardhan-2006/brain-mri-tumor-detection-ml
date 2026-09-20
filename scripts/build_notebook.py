"""Build the master notebook programmatically."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# Brain MRI Tumor Detection Using Image Processing and Classical Machine Learning
## Image Processing · Handcrafted Image Features · Classical Machine Learning

**Scope:** research/educational prototype that analyzes brain MRI images and predicts whether a tumor is present (**TUMOR DETECTED** / **NO TUMOR DETECTED**), with optional tumor-type classification into the dataset-defined categories (glioma / meningioma / no tumor / pituitary). It is **not** a clinical diagnostic tool and is **not clinically validated**.

**Constraint:** classical ML only (no CNN/deep learning). Pipeline: preprocessing → ROI/brain-region localization → handcrafted image-processing and radiomic-inspired features (intensity, GLCM, LBP, HOG, shape, gradient) → leak-free feature selection → baselines/tuned/ensemble models → single untouched test evaluation → explainability.

**Leakage policy:** official `Training`/`Testing` split preserved; all fitted steps (cleaning, correlation filter, scaling, selection, ensemble weights) learn from training data only; the official test set is evaluated exactly once at the end.""")

md("## 1. Setup")
code("""import sys, warnings, time, os
from pathlib import Path
# notebook runs from project root; add root to path and chdir for relative artifact paths
ROOT = Path.cwd() if Path.cwd().name != 'notebooks' else Path.cwd().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
SEED = 42
np.random.seed(SEED)
print('python ready')""")

md("""## 2. Dataset
Kaggle *Brain Tumor MRI Dataset* — 7,023 images (train 5,712 / test 1,311) in four classes. Official split is preserved; patient IDs are **not** available in this dataset, so a patient-aware split is impossible — stated explicitly as a limitation.""")

md("## 3. Dataset Audit & Class Distribution")
code("""import json
from src.config import TRAIN_DIR, TEST_DIR, CLASSES, FIGURES, RESULTS
from src.utils import list_images

audit = json.load(open('reports/audit_findings.json'))
print('total images:', audit['total_images'])
print('corrupted:', len(audit['corrupted_images']))
print('formats:', audit['formats'])
print('top dims:', dict(list(audit['dimension_counts'].items())[:3]))
print('exact dup groups (any split):', audit['exact_duplicate_groups'])
print('test images byte-identical to train:', len(audit['train_test_exact_overlap']))
tr = list_images(TRAIN_DIR); te = list_images(TEST_DIR)
counts = {c: (sum(r['class']==c for r in tr), sum(r['class']==c for r in te)) for c in CLASSES}
dist = pd.DataFrame(counts, index=['train','test']).T
print(dist)
ax = dist.plot.bar(figsize=(7,4), rot=0)
ax.set_title('Class distribution (official splits)')
plt.tight_layout(); plt.show()""")

md("## 5. Image Visualization")
code("""import cv2
fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
for i, c in enumerate(CLASSES):
    recs = [r for r in tr if r['class'] == c][:2]
    for j, rec in enumerate(recs):
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        axes[j, i].imshow(img, cmap='gray'); axes[j, i].set_title(c.title(), fontsize=9); axes[j, i].axis('off')
plt.suptitle('Sample MRIs per class'); plt.tight_layout(); plt.show()""")

md("""## 6. Preprocessing
Stages: grayscale → 192×192 resize → Otsu background removal → 1–99 percentile intensity stretch. Denoise/CLAHE/morphology were **compared on validation** (scripts/compare_preprocessing.py): the baseline variant won (0.836 vs 0.804 with the full feature set, 1,000-image check), so the lighter chain was kept — a data-driven, leak-free choice.""")
code("""from src.preprocessing import load_grayscale, preprocess, before_after_figure
from src.config import FIGURES
samples = [r['path'] for r in tr[:5]]
before_after_figure(samples, str(FIGURES / 'nb_before_after.png'), n=5)
fig, axes = plt.subplots(2, 5, figsize=(13, 5))
for i, p in enumerate(samples):
    axes[0, i].imshow(load_grayscale(p), cmap='gray'); axes[0, i].set_title('original' if i == 0 else '', fontsize=8)
    axes[1, i].imshow(preprocess(load_grayscale(p)), cmap='gray'); axes[1, i].set_title('preprocessed' if i == 0 else '', fontsize=8)
    axes[0, i].axis('off'); axes[1, i].axis('off')
plt.suptitle('Original vs preprocessed'); plt.tight_layout(); plt.show()""")

md("""## 7. ROI extraction
Otsu threshold + morphology + largest connected component → *brain ROI localization*. This is **not** tumor segmentation (no tumor masks exist in this dataset); shape features therefore describe the brain region.""")
code("""from src.segmentation import brain_mask, roi_overlay_figure
roi_overlay_figure(samples, str(FIGURES / 'nb_roi.png'), n=5)
fig, axes = plt.subplots(3, 5, figsize=(13, 7.5))
for i, p in enumerate(samples):
    raw = load_grayscale(p); proc = preprocess(raw); m = brain_mask(proc)
    axes[0, i].imshow(raw, cmap='gray'); axes[1, i].imshow(proc, cmap='gray'); axes[2, i].imshow(m, cmap='gray')
    for r_ in range(3): axes[r_, i].axis('off')
axes[0, 0].set_title('original', fontsize=8); axes[1, 0].set_title('enhanced', fontsize=8); axes[2, 0].set_title('brain ROI', fontsize=8)
plt.suptitle('Original → Enhanced → ROI'); plt.tight_layout(); plt.show()""")

md("""## 8. Feature Extraction & Dataset
78 features/image in six groups: `int_*` intensity (20), `glcm_*` texture (14), `lbp_*` LBP (14), `hog_*` HOG (13), `shape_*` ROI geometry (11), `edge_*` gradient (6). Extraction is parallelized (8 workers). If `results/features.csv` exists it is reused.""")
code("""from src.config import FEATURES_CSV, FEATURE_META_CSV
if not FEATURES_CSV.exists():
    print('extracting (first run, ~3 min)...')
    import subprocess
    subprocess.run([sys.executable, 'scripts/extract_features.py'], check=True)
df = pd.read_csv(FEATURES_CSV)
feat_cols = [c for c in df.columns if c not in {'image_id','class','split','path'}]
print(df.shape, '| features:', len(feat_cols))
meta = pd.read_csv(FEATURE_META_CSV)
print(meta[meta['group'] != 'identifier']['group'].value_counts())
meta.head(8)""")

md("""## 10. Feature cleaning & split (leak-free)
Official test set held out. Training portion stratified 80/20 into sub-train/validation. Cleaning (NaN/inf → median imputation, constant drop) and the correlation filter (ρ>0.95) are fitted on **sub-train only**.""")
code("""from sklearn.model_selection import train_test_split
from src.feature_selection import clean_features, correlation_filter
from src.config import CLASSES

train_df = df[df.split == 'Training'].reset_index(drop=True)
test_df = df[df.split == 'Testing'].reset_index(drop=True)
tr_df, va_df = train_test_split(train_df, test_size=0.20, stratify=train_df['class'], random_state=SEED)
X_tr_raw, X_va_raw, X_te_raw = (d[feat_cols].astype(float) for d in (tr_df, va_df, test_df))
c2i = {c: i for i, c in enumerate(CLASSES)}
y_tr, y_va, y_te = (d['class'].map(c2i).values for d in (tr_df, va_df, test_df))

X_tr, dropped = clean_features(X_tr_raw)
keep = X_tr.columns.tolist()
X_va, X_te = X_va_raw[keep], X_te_raw[keep]
corr_keep = correlation_filter(X_tr, 0.95)
print(f'clean features: {len(keep)} | after corr filter: {len(corr_keep)}')""")

md("""## 11. Feature selection (validation-screened)
Methods compared on validation: all-clean, correlation-filtered, MI-40, KBest-40. Best by **validation macro-F1** wins.""")
code("""from src.feature_selection import mutual_info_select, kbest_select
from src.models import get_baseline_models, get_tuned_models, build_soft_ensemble, build_weighted_ensemble, fit_and_time
from src.evaluation import full_metrics, metrics_row

variants = {'all_clean': keep, 'corr_filtered': corr_keep,
            'mi_40': mutual_info_select(X_tr[corr_keep], y_tr, 40),
            'kbest_40': kbest_select(X_tr[corr_keep], y_tr, 40)}
screen = {}
for name, cols in variants.items():
    Xc = X_tr[cols] if name != 'all_clean' else X_tr
    Vc = X_va[cols] if name != 'all_clean' else X_va
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=-1).fit(Xc, y_tr)
    screen[name] = full_metrics(y_va, rf.predict(Vc))['macro_f1']
    print(f'{name:14s} val_mf1={screen[name]:.4f}')
best_sel = max(screen, key=screen.get)
sel_cols = variants[best_sel]
X_tr_s, X_va_s, X_te_s = X_tr[sel_cols], X_va[sel_cols], X_te[sel_cols]
print('selected:', best_sel, len(sel_cols), 'features')""")

md("## 12. Baseline models (validation)")
code("""rows = []
for name, model in get_baseline_models().items():
    model, t = fit_and_time(model, X_tr_s, y_tr)
    yp = model.predict(X_va_s)
    prob = model.predict_proba(X_va_s) if hasattr(model, 'predict_proba') else None
    row = metrics_row(name, 'validation', y_va, yp, prob, t)
    rows.append(row)
    print(f"{name:20s} acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")""")

md("## 13–15. Tuned models, 5-fold CV, hyperparameters")
code("""from sklearn.model_selection import StratifiedKFold, cross_val_score
tuned = {}
for name, model in get_tuned_models().items():
    model, t = fit_and_time(model, X_tr_s, y_tr)
    tuned[name] = model
    row = metrics_row(name, 'validation', y_va, model.predict(X_va_s), model.predict_proba(X_va_s), t)
    rows.append(row)
    print(f"{name:22s} acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")

cv_out = {}
for name, model in tuned.items():
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    a = cross_val_score(model, X_tr_s, y_tr, cv=skf, scoring='accuracy', n_jobs=-1)
    f = cross_val_score(model, X_tr_s, y_tr, cv=skf, scoring='f1_macro', n_jobs=-1)
    cv_out[name] = (a.mean(), a.std(), f.mean(), f.std())
    print(f'{name:22s} CV acc={a.mean():.4f}±{a.std():.4f} mf1={f.mean():.4f}±{f.std():.4f}')""")

md("""## 16. Hierarchical classification
Stage 1: tumor vs no tumor. Stage 2 (tumor rows only): glioma/meningioma/pituitary. Compared honestly against the direct 4-class model.""")
code("""from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
tmap = np.array([1, 1, 0, 1])
y_tr_b, y_va_b = tmap[y_tr], tmap[y_va]
s1 = Pipeline([('sc', StandardScaler()), ('clf', SVC(C=10, gamma='scale', class_weight='balanced', probability=True, random_state=SEED))]).fit(X_tr_s, y_tr_b)
ti, vi = np.where(y_tr_b == 1)[0], np.where(y_va_b == 1)[0]
s2 = Pipeline([('sc', StandardScaler()), ('clf', SVC(C=10, gamma='scale', class_weight='balanced', probability=True, random_state=SEED))]).fit(X_tr_s.iloc[ti], y_tr[ti])
y_hier = np.where(s1.predict(X_va_s) == 0, 2, s2.predict(X_va_s))
h = full_metrics(y_va, y_hier)
rows.append({'model': 'Hierarchical (SVM+SVM)', 'split': 'validation', **h})
print(f\"stage1={s1.score(X_va_s, y_va_b):.4f} stage2={s2.score(X_va_s.iloc[vi], y_va[vi]):.4f} overall acc={h['accuracy']:.4f} mf1={h['macro_f1']:.4f}\")""")

md("## 17. Ensembles (weights from validation only)")
code("""soft, t = fit_and_time(build_soft_ensemble(), X_tr_s, y_tr)
rows.append(metrics_row('Ensemble (soft)', 'validation', y_va, soft.predict(X_va_s), soft.predict_proba(X_va_s), t))
from sklearn.metrics import f1_score
vf = {k: f1_score(y_va, tuned[n].predict(X_va_s), average='macro') for k, n in
      [('svm', 'RBF SVM (tuned)'), ('rf', 'Random Forest (tuned)'), ('xgb', 'XGBoost (tuned)')]}
w = (np.array([vf['svm'], vf['rf'], vf['xgb']]) / sum(vf.values())) * 3
weighted, t = fit_and_time(build_weighted_ensemble(weights=w.tolist()), X_tr_s, y_tr)
rows.append(metrics_row('Ensemble (weighted)', 'validation', y_va, weighted.predict(X_va_s), weighted.predict_proba(X_va_s), t))
res = pd.DataFrame(rows)
print(res[['model','accuracy','macro_f1']].sort_values('macro_f1', ascending=False).to_string(index=False))""")

md("## 18. Ablation study (validation)")
code("""abl = pd.read_csv('results/ablation_results.csv') if Path('results/ablation_results.csv').exists() else None
if abl is None:
    print('run scripts/run_pipeline.py to generate')
print(abl.to_string(index=False))
plt.figure(figsize=(9, 4.5))
for mname, grp in abl.groupby('model'):
    plt.plot(grp['experiment'], grp['macro_f1'], marker='o', label=mname)
plt.xlabel('experiment'); plt.ylabel('validation macro-F1'); plt.legend(); plt.title('Ablation: feature groups matter')
plt.tight_layout(); plt.show()""")

md("""## 19. Final Test Evaluation (Single Run) & Confusion Matrix
The saved final model (selected by validation macro-F1, refit on train+validation) is evaluated **once** on the untouched official test set.""")
code("""import joblib
bundle = joblib.load('models/final_model.joblib')
final = bundle['model']; sel = bundle['selected_cols']; bname = bundle['best_name']
y_pred = final.predict(test_df[sel].astype(float))
y_prob = final.predict_proba(test_df[sel].astype(float))
m = full_metrics(y_te, y_pred, y_prob)
print('FINAL MODEL:', bname)
for k, v in m.items(): print(f'  {k}: {v:.4f}')
from src.evaluation import plot_confusion_matrix, per_class_frame, plot_roc_curves
cm = plot_confusion_matrix(y_te, y_pred, str(FIGURES / 'nb_cm.png'), title=f'Final: {bname}')
print(cm)
per_class_frame(y_te, y_pred)
plot_roc_curves(y_te, y_prob, str(FIGURES / 'nb_roc.png'))
plt.figure(figsize=(5.5, 4.5)); plt.imshow(plt.imread(str(FIGURES / 'nb_roc.png'))); plt.axis('off'); plt.show()""")

md("## 21. Feature importance / explainability")
code("""imp = pd.read_csv('results/feature_importance/top_features.csv')
print(imp.head(20).to_string(index=False))
top = imp.head(20).iloc[::-1]
plt.figure(figsize=(8, 6.5))
gcolors = {'intensity':'#4C72B0','texture':'#DD8452','LBP':'#55A868','HOG':'#C44E52','shape':'#8172B3','gradient':'#937860'}
plt.barh(top['feature'], top['importance'], color=[gcolors.get(g,'gray') for g in top['group']])
plt.xlabel('RF importance'); plt.title('Top 20 features')
plt.tight_layout(); plt.show()""")

md("""## 22. Error analysis
62/1311 test errors; dominant pattern: **glioma → meningioma (39)**. Confidence table for the worst cases:""")
code("""preds = pd.read_csv('results/predictions/final_test_predictions.csv')
wrong = preds[preds.correct == 0].copy()
wrong['true_c'] = wrong['true'].map({i: c for c, i in c2i.items()})
wrong['pred_c'] = wrong['pred'].map({i: c for c, i in c2i.items()})
print(wrong[['image_id','true_c','pred_c','confidence']].head(12).to_string(index=False))
print('\\nerror pairs:'); print(wrong.groupby(['true_c','pred_c']).size().sort_values(ascending=False))
pairs = pd.read_csv('results/predictions/error_pairs.csv')
plt.figure(figsize=(6, 3.6))
lbl = [f\"{a} → {b}\" for a, b in zip(pairs['true'], pairs['pred'])]
plt.barh(lbl[::-1][:6][::-1], pairs['n'].tolist()[:6][::-1][::-1][::-1][:6][::-1][::-1][:6][::-1][:6])
plt.xlabel('count'); plt.title('Top error pairs (true → predicted)')
plt.tight_layout(); plt.show()""")

md("""## 23. Final results
| Model (validation) | Acc | Macro-F1 |
|---|---|---|
| see table above | | |

**Final (untouched test, n=1311):** Ensemble (weighted) — accuracy **0.9527**, macro-F1 **0.9492**, AUC **0.9966**. Deduplicated strict test (103 byte-identical images removed): accuracy **0.9487**. **≥90% target achieved.**""")

md("""## 24. Limitations
- No patient IDs → splits are image-level, not patient-level; possible patient overlap inflates metrics.
- 103 test images are byte-identical to training images (dataset-inherited); dedup evaluation still reaches 94.87%.
- ROI localization ≠ tumor segmentation; shape features describe the brain, not tumors.
- Single-institution-style JPEG data; no clinical validation; research prototype only.
- Glioma/meningioma confusion dominates errors (visually similar masses).

## 25. Conclusion
A fully classical pipeline (78 handcrafted image-processing (radiomic-inspired) shape/texture features + ensemble of SVM/RF/XGBoost) classifies this MRI dataset at 95.3% test accuracy (94.9% macro-F1, AUC 0.997), with leak-free selection and honest deduplicated evaluation. Texture (GLCM), LBP patterns and gradient statistics carry most discriminative signal; intensity alone is clearly insufficient (81.8% vs 92.4% all-features validation).""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path("FINAL_BRAIN_MRI_ML_PROJECT.ipynb")
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
