"""Evaluation helpers: full metric dicts, classification reports, plots."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

from .config import CLASSES, IDX_TO_CLASS


def full_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Complete metric dictionary for one evaluation."""
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    if y_prob is not None:
        try:
            out["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_prob, multi_class="ovr",
                                                     average="macro", labels=list(range(len(CLASSES))))
        except ValueError:
            out["roc_auc_ovr_macro"] = np.nan
    return out


def per_class_frame(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    return pd.DataFrame({
        "class": [IDX_TO_CLASS[i] for i in range(len(CLASSES))],
        "precision": p, "recall": r, "f1": f, "support": s,
    })


def plot_confusion_matrix(y_true, y_pred, out_path: str, title: str = "Confusion Matrix") -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar_kws={"label": "count"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES],
                        columns=[f"pred_{c}" for c in CLASSES])


def plot_roc_curves(y_true, y_prob, out_path: str, title: str = "One-vs-Rest ROC") -> float:
    """Plot OvR ROC curves; returns macro AUC."""
    y_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    aucs = []
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        a = auc(fpr, tpr)
        aucs.append(a)
        ax.plot(fpr, tpr, lw=1.8, label=f"{cls} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return float(np.mean(aucs))


def metrics_row(name: str, split: str, y_true, y_pred, y_prob=None, fit_time=None, pred_time=None) -> dict:
    row = {"model": name, "split": split}
    row.update(full_metrics(y_true, y_pred, y_prob))
    if fit_time is not None:
        row["fit_seconds"] = round(fit_time, 2)
    if pred_time is not None:
        row["predict_seconds"] = round(pred_time, 4)
    return row
