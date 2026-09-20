"""EDA + error-analysis figures: class distribution, sample grid, error table figure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import cv2

from src.config import FIGURES, RESULTS, CLASSES, TRAIN_DIR, TEST_DIR, PREDICTIONS
from src.utils import list_images

sns.set_theme(style="whitegrid")

# ---- class distribution
train_recs = list_images(TRAIN_DIR)
test_recs = list_images(TEST_DIR)
tr_counts = [sum(1 for r in train_recs if r["class"] == c) for c in CLASSES]
te_counts = [sum(1 for r in test_recs if r["class"] == c) for c in CLASSES]
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(CLASSES))
ax.bar(x - 0.2, tr_counts, 0.4, label="Training", color="#4C72B0")
ax.bar(x + 0.2, te_counts, 0.4, label="Testing", color="#DD8452")
for i, (a, b) in enumerate(zip(tr_counts, te_counts)):
    ax.text(i - 0.2, a + 15, str(a), ha="center", fontsize=8)
    ax.text(i + 0.2, b + 15, str(b), ha="center", fontsize=8)
ax.set_xticks(x, [c.title() for c in CLASSES])
ax.set_ylabel("Images")
ax.set_title("Class distribution — official splits")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "class_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- sample image grid (raw images)
fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
for i, c in enumerate(CLASSES):
    recs_c = [r for r in train_recs if r["class"] == c][:2]
    for j, rec in enumerate(recs_c):
        img = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE)
        axes[j, i].imshow(img, cmap="gray")
        axes[j, i].set_title(c.title(), fontsize=9)
        axes[j, i].axis("off")
fig.suptitle("Sample MRI images per class")
fig.tight_layout()
fig.savefig(FIGURES / "sample_images.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# ---- error analysis figure/table from final test predictions
pred_path = PREDICTIONS / "final_test_predictions.csv"
if pred_path.exists():
    preds = pd.read_csv(pred_path)
    wrong = preds[preds["correct"] == 0].copy()
    print(f"test errors: {len(wrong)} / {len(preds)}")

    # confusion pairs
    cm_pairs = wrong.groupby(["true", "pred"]).size().reset_index(name="n").sort_values("n", ascending=False)
    cm_pairs.to_csv(RESULTS / "predictions" / "error_pairs.csv", index=False)
    print(cm_pairs.head(10).to_string(index=False))

    # example misclassified images grid (up to 8)
    if len(wrong) > 0:
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
        shown = 0
        for _, row in wrong.head(8).iterrows():
            parts = row["image_id"].split("/")
            img = cv2.imread(str(Path("data") / parts[0] / parts[1] / parts[2]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            ax = axes.flat[shown]
            ax.imshow(img, cmap="gray")
            conf = f", conf={row['confidence']:.2f}" if "confidence" in row and pd.notna(row.get("confidence")) else ""
            ax.set_title(f"true={CLASSES[int(row['true'])]}\npred={CLASSES[int(row['pred'])]}{conf}", fontsize=8)
            ax.axis("off")
            shown += 1
        for k in range(shown, 8):
            axes.flat[k].axis("off")
        fig.suptitle("Example misclassified test images")
        fig.tight_layout()
        fig.savefig(FIGURES / "error_examples.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    print("figures saved")
else:
    print("no predictions file; run pipeline first")
