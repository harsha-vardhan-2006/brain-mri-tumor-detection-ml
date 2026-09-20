"""Strict evaluation: final model on deduplicated official test set.

Excludes test images that are byte-identical (MD5) to any training image.
The final model is reloaded; the test set is STILL only being evaluated,
never trained on. Produces honest 'leakage-free' comparison numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES_CSV, MODELS_DIR, METRICS, CONF_MAT, FIGURES, CLASSES
from src.utils import md5_of_file, list_images, set_seed
from src.evaluation import full_metrics, per_class_frame, plot_confusion_matrix

set_seed(42)

bundle = joblib.load(MODELS_DIR / "final_model.joblib")
model, selected_cols, best_name = bundle["model"], bundle["selected_cols"], bundle["best_name"]

# find excluded (dupe) test image ids
train_hashes = {md5_of_file(r["path"]) for r in list_images(Path("data/Training"))}
test_recs = list_images(Path("data/Testing"))
exclude_ids = set()
for r in test_recs:
    if md5_of_file(r["path"]) in train_hashes:
        exclude_ids.add(r["image_id"])
print(f"excluding {len(exclude_ids)} test images byte-identical to training images")

df = pd.read_csv(FEATURES_CSV)
test_df = df[df["split"] == "Testing"].reset_index(drop=True)
y_te = test_df["class"].map({c: i for i, c in enumerate(CLASSES)}).values

mask = ~test_df["image_id"].isin(exclude_ids)
sub = test_df[mask].reset_index(drop=True)
X_sub = sub[selected_cols].astype(float)
y_sub = y_te[mask.values]

y_pred = model.predict(X_sub)
y_prob = model.predict_proba(X_sub)
m = full_metrics(y_sub, y_pred, y_prob)
print(f"DEDUP TEST: n={len(sub)} acc={m['accuracy']:.4f} mf1={m['macro_f1']:.4f} auc={m['roc_auc_ovr_macro']:.4f}")

per_class_frame(y_sub, y_pred).to_csv(METRICS / "dedup_per_class.csv", index=False)
plot_confusion_matrix(y_sub, y_pred, str(CONF_MAT / "dedup_confusion_matrix.png"),
                      title=f"Deduplicated test (n={len(sub)}): {best_name}")
row = {"model": best_name, "split": "TEST deduplicated",
       "n": len(sub), "excluded_dupes": len(exclude_ids),
       **{k: round(v, 4) for k, v in m.items()}}
pd.DataFrame([row]).to_csv(METRICS / "dedup_metrics.csv", index=False)

full_m = full_metrics(y_te, model.predict(test_df[selected_cols].astype(float)),
                      model.predict_proba(test_df[selected_cols].astype(float)))
print(f"FULL TEST (same model): acc={full_m['accuracy']:.4f} mf1={full_m['macro_f1']:.4f}")
print("note: this second full-set pass is a consistency check of the saved bundle, "
      "the official single evaluation lives in final_metrics.csv")
