"""Focused check: baseline (resize+normalize) vs full pipeline, ALL features, 250/class."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import TRAIN_DIR, SEED
from src.preprocessing import load_grayscale, preprocess, PreprocessConfig
from src.features import extract_all_features
from src.utils import list_images, save_json, set_seed


def feats_for(recs, cfg):
    rows = []
    for rec in recs:
        img = preprocess(load_grayscale(rec["path"]), cfg)
        f = extract_all_features.__wrapped__(img) if hasattr(extract_all_features, "__wrapped__") else None
        rows.append((img, rec["class"]))
    return rows


def main(n_per_class=250):
    set_seed(SEED)
    from src.features import (intensity_features, glcm_features, lbp_features,
                              hog_features, edge_features)
    from src.segmentation import shape_features

    recs = list_images(TRAIN_DIR)
    rng = np.random.RandomState(SEED)
    sample = []
    for c in sorted(set(r["class"] for r in recs)):
        rs = [r for r in recs if r["class"] == c]
        idx = rng.choice(len(rs), size=min(n_per_class, len(rs)), replace=False)
        sample += [rs[i] for i in idx]
    print(f"sample: {len(sample)} images, full feature set, 2 variants")

    variants = {
        "baseline": PreprocessConfig(denoise=False, clahe=False, morphology=False),
        "full": PreprocessConfig(denoise=True, clahe=True, morphology=True),
    }
    out = {}
    for name, cfg in variants.items():
        rows = []
        for rec in sample:
            img = preprocess(load_grayscale(rec["path"]), cfg)
            f = {}
            f.update(intensity_features(img))
            f.update(glcm_features(img))
            f.update(lbp_features(img))
            f.update(hog_features(img))
            f.update(shape_features(img))
            f.update(edge_features(img))
            f["label"] = rec["class"]
            rows.append(f)
        df = pd.DataFrame(rows)
        X, y = df.drop(columns=["label"]), df["label"].astype("category").cat.codes.values
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(Xtr, ytr)
        acc = rf.score(Xva, yva)
        out[name] = round(acc, 4)
        print(f"  {name}: val_acc={acc:.4f}")

    save_json(out, "reports/preprocessing_fullfeature_check.json")
    print("saved reports/preprocessing_fullfeature_check.json")


if __name__ == "__main__":
    import pandas as pd
    main()
