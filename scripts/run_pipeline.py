"""Main ML pipeline: splits, cleaning, feature selection, baselines, tuned models,
CV, hierarchical, ensembles, ablation, and ONE final test evaluation.

Run:  .venv/Scripts/python.exe scripts/run_pipeline.py
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import f1_score

from src.config import (SEED, FEATURES_CSV, METRICS, MODELS_DIR, FIGURES, CONF_MAT,
                        FEAT_IMP, PREDICTIONS, CLASSES, RESULTS, ROOT)
from src.utils import set_seed, save_json, load_json
from src.feature_selection import clean_features, correlation_filter
from src.models import (get_baseline_models, get_tuned_models,
                        build_soft_ensemble, build_weighted_ensemble, fit_and_time)
from src.evaluation import (full_metrics, per_class_frame, plot_confusion_matrix,
                            plot_roc_curves, metrics_row)

set_seed(SEED)
t_start = time.time()
results_rows = []          # every (model, split) metric row
summary = {}

# ------------------------------------------------------------------ load
print("=== 1. LOAD FEATURES ===")
df = pd.read_csv(FEATURES_CSV)
feat_cols_all = [c for c in df.columns if c not in {"image_id", "class", "split", "path"}]
train_df = df[df["split"] == "Training"].reset_index(drop=True)
test_df = df[df["split"] == "Testing"].reset_index(drop=True)
print(f"train={len(train_df)}  test={len(test_df)}  features={len(feat_cols_all)}")

# official split preserved; stratified train/val from Training portion only
tr_df, va_df = train_test_split(train_df, test_size=0.20, stratify=train_df["class"],
                                random_state=SEED)
print(f"sub-train={len(tr_df)}  val={len(va_df)}")

X_tr_raw = tr_df[feat_cols_all].astype(float)
X_va_raw = va_df[feat_cols_all].astype(float)
X_te_raw = test_df[feat_cols_all].astype(float)
y_tr = tr_df["class"].map({c: i for i, c in enumerate(CLASSES)}).values
y_va = va_df["class"].map({c: i for i, c in enumerate(CLASSES)}).values
y_te = test_df["class"].map({c: i for i, c in enumerate(CLASSES)}).values

# ------------------------------------------------- cleaning (train-fit only)
print("=== 2. FEATURE CLEANING (fit on train only) ===")
X_tr, dropped = clean_features(X_tr_raw)
keep_cols = X_tr.columns.tolist()
X_va = X_va_raw[keep_cols]
X_te = X_te_raw[keep_cols]
print(f"kept {len(keep_cols)} features after cleaning (dropped {len(dropped)})")

# ------------------------------------- correlation filter (train-fit only)
print("=== 3. CORRELATION FILTER (train only) ===")
corr_keep = correlation_filter(X_tr, threshold=0.95)
X_tr_c = X_tr[corr_keep]
X_va_c = X_va[corr_keep]
X_te_c = X_te[corr_keep]

# ------------------------------------------- feature selection variants
print("=== 4. FEATURE SELECTION (train only) ===")
from src.feature_selection import mutual_info_select, kbest_select

sel_variants = {"all_clean": keep_cols, "corr_filtered": corr_keep}
mi_top = mutual_info_select(X_tr_c, y_tr, k=40)
kb_top = kbest_select(X_tr_c, y_tr, k=40)
sel_variants["mi_40"] = mi_top
sel_variants["kbest_40"] = kb_top

# quick validation-screening of selection methods with tuned RF
from sklearn.ensemble import RandomForestClassifier
screen = {}
for name, cols in sel_variants.items():
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    rf.fit(X_tr_c[cols] if name != "all_clean" else X_tr[cols], y_tr)
    acc = rf.score(X_va_c[cols] if name != "all_clean" else X_va[cols], y_va)
    f1m = full_metrics(y_va, rf.predict(X_va_c[cols] if name != "all_clean" else X_va[cols]))["macro_f1"]
    screen[name] = {"val_accuracy": round(acc, 4), "val_macro_f1": round(f1m, 4)}
    print(f"  {name:14s} val_acc={acc:.4f} val_mf1={f1m:.4f}")
best_sel = max(screen, key=lambda k: screen[k]["val_macro_f1"])
selected_cols = sel_variants[best_sel]
print(f"selected feature method: {best_sel} ({len(selected_cols)} features)")
summary["feature_selection"] = {"screen": screen, "selected": best_sel,
                                "n_selected": len(selected_cols)}
save_json({"method": best_sel, "columns": selected_cols}, MODELS_DIR / "selected_features.json")

eval_cols = keep_cols if best_sel == "all_clean" else selected_cols
X_tr_s, X_va_s, X_te_s = X_tr[eval_cols], X_va[eval_cols], X_te[eval_cols]

# ------------------------------------------------------------- baselines
print("=== 5. BASELINE MODELS (train split, eval on validation) ===")
for name, model in get_baseline_models().items():
    model, t_fit = fit_and_time(model, X_tr_s, y_tr)
    t0 = time.time(); y_pred = model.predict(X_va_s); t_pred = time.time() - t0
    prob = model.predict_proba(X_va_s) if hasattr(model, "predict_proba") else None
    row = metrics_row(name, "validation", y_va, y_pred, prob, t_fit, t_pred)
    results_rows.append(row)
    print(f"  {name:20s} acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")

# --------------------------------------------------------- tuned models
print("=== 6. TUNED MODELS ===")
tuned = {}
for name, model in get_tuned_models().items():
    model, t_fit = fit_and_time(model, X_tr_s, y_tr)
    y_pred = model.predict(X_va_s)
    prob = model.predict_proba(X_va_s)
    row = metrics_row(name, "validation", y_va, y_pred, prob, t_fit)
    results_rows.append(row)
    tuned[name] = model
    print(f"  {name:22s} acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")

# ------------------------------------------------------------------- CV
print("=== 7. STRATIFIED 5-FOLD CV (train portion only) ===")
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

cv_models = {
    "Random Forest (tuned)": tuned["Random Forest (tuned)"],
    "XGBoost (tuned)": tuned["XGBoost (tuned)"],
    "RBF SVM (tuned)": tuned["RBF SVM (tuned)"],
}
cv_results = {}
for name, model in cv_models.items():
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs = cross_val_score(model, X_tr_s, y_tr, cv=skf, scoring="accuracy", n_jobs=-1)
    f1s = cross_val_score(model, X_tr_s, y_tr, cv=skf, scoring="f1_macro", n_jobs=-1)
    cv_results[name] = {"acc_mean": round(accs.mean(), 4), "acc_std": round(accs.std(), 4),
                        "mf1_mean": round(f1s.mean(), 4), "mf1_std": round(f1s.std(), 4)}
    print(f"  {name:22s} acc={accs.mean():.4f}±{accs.std():.4f}  mf1={f1s.mean():.4f}±{f1s.std():.4f}")
summary["cv"] = cv_results

# -------------------------------------------------------- hierarchical
print("=== 8. HIERARCHICAL CLASSIFIER ===")
tumor_map = {0: 1, 1: 1, 2: 0, 3: 1}   # glioma, meningioma -> tumor; notumor -> no
y_tr_bin = np.array([tumor_map[v] for v in y_tr])
y_va_bin = np.array([tumor_map[v] for v in y_va])

stage1 = Pipeline([("sc", StandardScaler()),
                   ("clf", SVC(C=10, gamma="scale", kernel="rbf", class_weight="balanced",
                               probability=True, random_state=SEED))])
stage1.fit(X_tr_s, y_tr_bin)
stage1_acc = stage1.score(X_va_s, y_va_bin)

# stage 2: tumor-only 3-class
tumor_idx_tr = np.where(y_tr_bin == 1)[0]
tumor_idx_va = np.where(y_va_bin == 1)[0]
stage2 = tuned["RBF SVM (tuned)"]
stage2.fit(X_tr_s.iloc[tumor_idx_tr], y_tr[tumor_idx_tr])
stage2_acc = stage2.score(X_va_s.iloc[tumor_idx_va], y_va[tumor_idx_va])

y_va_hier = np.where(stage1.predict(X_va_s) == 0, 2,
                     stage2.predict(X_va_s))
row = metrics_row("Hierarchical (SVM+SVM)", "validation", y_va, y_va_hier,
                  stage1.predict_proba(X_va_s), None)
results_rows.append(row)
print(f"  stage1 (tumor/no) acc={stage1_acc:.4f}  stage2 (3-class) acc={stage2_acc:.4f}")
print(f"  hierarchical overall acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")

# ------------------------------------------------------------ ensembles
print("=== 9. ENSEMBLES ===")
soft = build_soft_ensemble()
soft, t_fit = fit_and_time(soft, X_tr_s, y_tr)
y_pred = soft.predict(X_va_s)
row = metrics_row("Ensemble (soft)", "validation", y_va, y_pred,
                  soft.predict_proba(X_va_s), t_fit)
results_rows.append(row)
print(f"  soft voting   acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}")

# validation-derived weights (softmax on val macro-F1)
val_f1s = {}
for mname, m in [("svm", tuned["RBF SVM (tuned)"]), ("rf", tuned["Random Forest (tuned)"]),
                 ("xgb", tuned["XGBoost (tuned)"])]:
    val_f1s[mname] = f1_score(y_va, m.predict(X_va_s), average="macro")
w = np.array([val_f1s["svm"], val_f1s["rf"], val_f1s["xgb"]])
w = w / w.sum() * 3
weighted = build_weighted_ensemble(weights=w.tolist())
weighted, t_fit = fit_and_time(weighted, X_tr_s, y_tr)
y_pred = weighted.predict(X_va_s)
row = metrics_row("Ensemble (weighted)", "validation", y_va, y_pred,
                  weighted.predict_proba(X_va_s), t_fit)
results_rows.append(row)
print(f"  weighted      acc={row['accuracy']:.4f} mf1={row['macro_f1']:.4f}  w={np.round(w,3).tolist()}")

# ------------------------------------------------------------- ablation
print("=== 10. ABLATION STUDY ===")
groups = {
    "intensity": [c for c in keep_cols if c.startswith("int_")],
    "glcm": [c for c in keep_cols if c.startswith("glcm_")],
    "lbp": [c for c in keep_cols if c.startswith("lbp_")],
    "hog": [c for c in keep_cols if c.startswith("hog_")],
    "shape": [c for c in keep_cols if c.startswith("shape_")],
    "edge": [c for c in keep_cols if c.startswith("edge_")],
}
ablation_sets = [
    ("A", "intensity", groups["intensity"]),
    ("B", "intensity+glcm", groups["intensity"] + groups["glcm"]),
    ("C", "int+glcm+lbp", groups["intensity"] + groups["glcm"] + groups["lbp"]),
    ("D", "int+glcm+lbp+hog", groups["intensity"] + groups["glcm"] + groups["lbp"] + groups["hog"]),
    ("E", "all", keep_cols),
    ("F", "all+selected", selected_cols),
]
abl_rows = []
for exp, fsname, cols in ablation_sets:
    for mname, maker in [
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                         random_state=SEED, n_jobs=-1)),
        ("RBF SVM", lambda: Pipeline([("sc", StandardScaler()),
                                      ("clf", SVC(C=10, gamma="scale", class_weight="balanced",
                                                  probability=True, random_state=SEED))])),
    ]:
        model = maker()
        model.fit(X_tr[cols], y_tr)
        yp = model.predict(X_va[cols])
        m = full_metrics(y_va, yp)
        abl_rows.append({"experiment": exp, "feature_set": fsname, "model": mname,
                         "n_features": len(cols), "accuracy": round(m["accuracy"], 4),
                         "macro_precision": round(m["macro_precision"], 4),
                         "macro_recall": round(m["macro_recall"], 4),
                         "macro_f1": round(m["macro_f1"], 4)})
        print(f"  {exp} {fsname:20s} {mname:14s} acc={m['accuracy']:.4f} mf1={m['macro_f1']:.4f}")
pd.DataFrame(abl_rows).to_csv(RESULTS / "ablation_results.csv", index=False)

# ensemble on selected features (experiment G)
g = build_soft_ensemble()
g.fit(X_tr_s, y_tr)
yp = g.predict(X_va_s)
m = full_metrics(y_va, yp)
abl_rows.append({"experiment": "G", "feature_set": "selected+ensemble", "model": "SVM+RF+XGB soft",
                 "n_features": len(selected_cols), "accuracy": round(m["accuracy"], 4),
                 "macro_precision": round(m["macro_precision"], 4),
                 "macro_recall": round(m["macro_recall"], 4),
                 "macro_f1": round(m["macro_f1"], 4)})
print(f"  G selected+ensemble        acc={m['accuracy']:.4f} mf1={m['macro_f1']:.4f}")
pd.DataFrame(abl_rows).to_csv(RESULTS / "ablation_results.csv", index=False)

# ------------------------------------------------- FINAL MODEL SELECTION
print("=== 11. FINAL MODEL SELECTION (validation macro-F1) ===")
val_rows = [r for r in results_rows if r["split"] == "validation"]
val_rows.sort(key=lambda r: r["macro_f1"], reverse=True)
for r in val_rows:
    print(f"  {r['model']:26s} acc={r['accuracy']:.4f} mf1={r['macro_f1']:.4f}")
best_name = val_rows[0]["model"]
print(f"BEST on validation: {best_name}")

# refit candidate pool on train+val, choose by validation only (already done);
# final = best validation model refit on FULL training (train+val)
model_map = {**get_baseline_models(), **get_tuned_models(),
             "Ensemble (soft)": build_soft_ensemble(),
             "Ensemble (weighted)": build_weighted_ensemble(weights=w.tolist()),
             "Hierarchical (SVM+SVM)": None}
final_model = model_map[best_name.replace("Hierarchical (SVM+SVM)", "Hierarchical (SVM+SVM)")]

X_full = pd.concat([X_tr_s, X_va_s])
y_full = np.concatenate([y_tr, y_va])

t0 = time.time()
if best_name.startswith("Hierarchical"):
    final_model = Pipeline([("sc", StandardScaler()),
                            ("clf", SVC(C=10, gamma="scale", kernel="rbf", class_weight="balanced",
                                        probability=True, random_state=SEED))])
    # refit both stages on full training
    stage1.fit(X_full, np.concatenate([y_tr_bin, y_va_bin]))
    tumor_idx_full = np.where(np.concatenate([y_tr_bin, y_va_bin]) == 1)[0]
    stage2.fit(X_full.iloc[tumor_idx_full], y_full[tumor_idx_full])
elif "Ensemble" in best_name:
    final_model.fit(X_full, y_full)
else:
    final_model.fit(X_full, y_full)
fit_time_final = time.time() - t0

# ------------------------------------ FINAL TEST EVALUATION (exactly once)
print("=== 12. FINAL TEST EVALUATION (single run) ===")
t0 = time.time()
if best_name.startswith("Hierarchical"):
    y_pred_te = np.where(stage1.predict(X_te_s) == 0, 2, stage2.predict(X_te_s))
    y_prob_te = None
else:
    y_pred_te = final_model.predict(X_te_s)
    y_prob_te = final_model.predict_proba(X_te_s)
pred_time_final = time.time() - t0

m = full_metrics(y_te, y_pred_te, y_prob_te)
print(f"TEST: acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
      f"mf1={m['macro_f1']:.4f} wf1={m['weighted_f1']:.4f} auc={m.get('roc_auc_ovr_macro', float('nan')):.4f}")

per_class_frame(y_te, y_pred_te).to_csv(METRICS / "final_per_class.csv", index=False)
pd.DataFrame([{
    "model": best_name, "split": "TEST (official, untouched)",
    "n_features": len(selected_cols), "feature_method": best_sel,
    **{k: (round(v, 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()},
    "fit_seconds": round(fit_time_final, 2), "predict_seconds": round(pred_time_final, 4),
}]).to_csv(METRICS / "final_metrics.csv", index=False)

plot_confusion_matrix(y_te, y_pred_te, str(CONF_MAT / "final_confusion_matrix.png"),
                      title=f"Final Model: {best_name}")
if y_prob_te is not None:
    auc_val = plot_roc_curves(y_te, y_prob_te, str(FIGURES / "final_roc_curves.png"))
else:
    auc_val = None

# test predictions for error analysis
pred_out = pd.DataFrame({
    "image_id": test_df["image_id"], "true": y_te, "pred": y_pred_te,
    "correct": (y_te == y_pred_te).astype(int),
})
if y_prob_te is not None:
    pred_out["confidence"] = y_prob_te.max(axis=1)
pred_out.to_csv(PREDICTIONS / "final_test_predictions.csv", index=False)

# ------------------------------------------------- feature importance
print("=== 13. FEATURE IMPORTANCE ===")
rf_imp = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
rf_imp.fit(X_tr_s, y_tr)
imp = pd.DataFrame({"feature": selected_cols, "importance": rf_imp.feature_importances_})
imp["group"] = imp["feature"].str.split("_").str[0].map(
    {"int": "intensity", "glcm": "texture", "lbp": "LBP", "hog": "HOG",
     "shape": "shape", "edge": "gradient"})
imp = imp.sort_values("importance", ascending=False)
imp.to_csv(FEAT_IMP / "top_features.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
top20 = imp.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 7))
colors = {"intensity": "#4C72B0", "texture": "#DD8452", "LBP": "#55A868",
          "HOG": "#C44E52", "shape": "#8172B3", "gradient": "#937860"}
ax.barh(top20["feature"], top20["importance"],
        color=[colors.get(g, "gray") for g in top20["group"]])
ax.set_xlabel("Random Forest importance")
ax.set_title("Top 20 features (validation-selected set)")
fig.tight_layout()
fig.savefig(FEAT_IMP / "top_features.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# permutation importance on validation for the final model (if tree/linear)
from sklearn.inspection import permutation_importance
try:
    pi_model = rf_imp
    r = permutation_importance(pi_model, X_va_s, y_va, n_repeats=5, random_state=SEED,
                               scoring="f1_macro", n_jobs=-1)
    pidf = pd.DataFrame({"feature": selected_cols, "perm_importance": r.importances_mean,
                         "perm_std": r.importances_std}).sort_values("perm_importance", ascending=False)
    pidf.to_csv(FEAT_IMP / "permutation_importance.csv", index=False)
except Exception as e:
    print(f"  permutation importance skipped: {e}")

# ------------------------------------------------ save everything
res_df = pd.DataFrame(results_rows)
res_df.to_csv(METRICS / "all_model_results.csv", index=False)
summary["final_model"] = {"name": best_name, "feature_method": best_sel,
                          "n_features": len(selected_cols),
                          "test_metrics": {k: (round(v, 4) if isinstance(v, (int, float, np.floating)) else v)
                                           for k, v in m.items()},
                          "fit_seconds": round(fit_time_final, 2),
                          "predict_seconds": round(pred_time_final, 4),
                          "roc_auc": auc_val}
summary["ablation"] = abl_rows
save_json(summary, REPORTS_DIR := ROOT / "reports" / "pipeline_summary.json")

# refit final model export
import joblib
joblib.dump({"model": final_model, "stage1": stage1 if best_name.startswith("Hierarchical") else None,
             "stage2": stage2 if best_name.startswith("Hierarchical") else None,
             "selected_cols": selected_cols, "best_name": best_name},
            MODELS_DIR / "final_model.joblib")

print(f"\nDONE in {(time.time()-t_start)/60:.1f} min — final: {best_name}, test acc={m['accuracy']:.4f}")
