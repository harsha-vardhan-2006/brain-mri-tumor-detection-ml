"""Compare preprocessing variants on a stratified subsample (time-budget-friendly).

Variants toggle denoise / CLAHE / morphology / background-removal.
Features: intensity + GLCM (fast subset). Model: Random Forest.
Selection uses VALIDATION accuracy only. Writes reports/preprocessing_comparison.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import TRAIN_DIR, SEED, FIGURES
from src.preprocessing import (load_grayscale, resize, normalize_intensity,
                               denoise, apply_clahe, morphology_clean)
from src.segmentation import brain_mask
from src.features import intensity_features, glcm_features
from src.utils import list_images, save_json, set_seed

VARIANTS = {
    "baseline (resize+norm only)": dict(denoise=False, clahe=False, morph=False, bg=False),
    "+background_removal":         dict(denoise=False, clahe=False, morph=False, bg=True),
    "+denoise":                    dict(denoise=True,  clahe=False, morph=False, bg=True),
    "+clahe":                      dict(denoise=True,  clahe=True,  morph=False, bg=True),
    "+morphology (full)":          dict(denoise=True,  clahe=True,  morph=True,  bg=True),
}


def apply_variant(img_gray, v):
    img = resize(img_gray, 192)
    if v["bg"]:
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        out = np.zeros_like(img)
        if n > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            out[labels == largest] = img[labels == largest]
        img = out
    img = normalize_intensity(img)
    if v["denoise"]:
        img = denoise(img)
    if v["clahe"]:
        img = apply_clahe(img)
    if v["morph"]:
        img = morphology_clean(img)
    return img


def main(n_per_class: int = 150):
    set_seed(SEED)
    recs = list_images(TRAIN_DIR)
    # stratified subsample
    by_cls = {c: [r for r in recs if r["class"] == c] for c in set(r["class"] for r in recs)}
    sample = []
    for c, rs in by_cls.items():
        idx = np.random.RandomState(SEED).choice(len(rs), size=min(n_per_class, len(rs)), replace=False)
        sample += [rs[i] for i in idx]
    print(f"subsample: {len(sample)} images x {len(VARIANTS)} variants")

    results = []
    for name, v in VARIANTS.items():
        rows = []
        for rec in sample:
            img = apply_variant(load_grayscale(rec["path"]), v)
            f = {}
            f.update(intensity_features(img))
            f.update(glcm_features(img))
            f["label"] = rec["class"]
            rows.append(f)
        df = pd.DataFrame(rows)
        X, y = df.drop(columns=["label"]), df["label"].astype("category").cat.codes.values
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(Xtr, ytr)
        acc = rf.score(Xva, yva)
        results.append({"variant": name, "val_accuracy": round(acc, 4)})
        print(f"  {name:32s} val_acc={acc:.4f}")

    best = max(results, key=lambda r: r["val_accuracy"])
    print(f"BEST VARIANT (validation only): {best['variant']} ({best['val_accuracy']:.4f})")
    save_json({"results": results, "selected": best}, "reports/preprocessing_comparison.json")

    # save a visual comparison figure for one sample image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(3.2 * len(VARIANTS), 3.6))
    sample_img = load_grayscale(sample[0]["path"])
    for ax, (name, v) in zip(axes, VARIANTS.items()):
        ax.imshow(apply_variant(sample_img, v), cmap="gray")
        ax.set_title(name, fontsize=8)
        ax.axis("off")
    fig.suptitle("Preprocessing variants (sample image)")
    fig.tight_layout()
    fig.savefig(FIGURES / "preprocessing_variants.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved figures/preprocessing_variants.png")


if __name__ == "__main__":
    main()
