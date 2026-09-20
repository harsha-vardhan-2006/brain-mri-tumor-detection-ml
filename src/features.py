"""Handcrafted biomedical image features (all classical).

Feature groups
  int_*    first-order intensity statistics (mean, percentiles, entropy, ...)
  glcm_*   gray-level co-occurrence texture (multi distance/angle, aggregated)
  lbp_*    local binary pattern histogram (uniform P=8, R=1) + stats
  hog_*    histogram of oriented gradients (compact block-normalized descriptor)
  shape_*  geometry of the localized brain ROI
  edge_*   gradient/edge statistics
"""
import cv2
import numpy as np
import pandas as pd
from scipy import stats as sps
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog

from .preprocessing import load_grayscale, preprocess_path
from .segmentation import shape_features

GLCM_DISTANCES = [1, 2, 3]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_LEVELS = 64
LBP_P, LBP_R = 8, 1


def _safe_float(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def intensity_features(img: np.ndarray) -> dict:
    """First-order statistics on the nonzero (brain) pixels, plus entropy/energy."""
    region = img[img > 0].astype(np.float64)
    if region.size < 10:
        region = img.astype(np.float64).ravel()
    hist, _ = np.histogram(region, bins=64, range=(0, 255), density=True)
    p = hist / (hist.sum() + 1e-12)
    feats = {
        "int_mean": region.mean(),
        "int_median": np.median(region),
        "int_std": region.std(),
        "int_var": region.var(),
        "int_min": region.min(),
        "int_max": region.max(),
        "int_range": region.max() - region.min(),
        "int_p10": np.percentile(region, 10),
        "int_p25": np.percentile(region, 25),
        "int_p75": np.percentile(region, 75),
        "int_p90": np.percentile(region, 90),
        "int_iqr": np.percentile(region, 75) - np.percentile(region, 25),
        "int_skew": _safe_float(sps.skew(region)),
        "int_kurtosis": _safe_float(sps.kurtosis(region)),
        "int_entropy": _safe_float(sps.entropy(p, base=2)),
        "int_energy": float((p ** 2).sum()),
        "int_uniformity": float((p ** 2).sum()),
        "int_smoothness": 1.0 - 1.0 / (1.0 + region.var() / 255.0),
        "int_rms": float(np.sqrt((region ** 2).mean())),
        "int_mad": float(np.mean(np.abs(region - region.mean()))),
    }
    return feats


def glcm_features(img: np.ndarray) -> dict:
    """GLCM properties aggregated (mean & std) over distances x angles."""
    q = np.clip(img.astype(np.float64) / 255.0 * (GLCM_LEVELS - 1), 0, GLCM_LEVELS - 1).astype(np.uint8)
    glcm = graycomatrix(q, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    feats = {}
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy",
                 "correlation", "ASM"]:
        vals = graycoprops(glcm, prop).ravel()
        feats[f"glcm_{prop}_mean"] = _safe_float(vals.mean())
        feats[f"glcm_{prop}_std"] = _safe_float(vals.std())
    # cluster tendency / max probability from the averaged GLCM
    P = glcm.mean(axis=(2, 3))
    i = np.arange(GLCM_LEVELS).reshape(-1, 1)
    j = np.arange(GLCM_LEVELS).reshape(1, -1)
    mu_i = float((P * i).sum())
    mu_j = float((P * j).sum())
    feats["glcm_cluster_shade"] = _safe_float(((i + j - mu_i - mu_j) ** 3 * P).sum())
    feats["glcm_max_prob"] = _safe_float(P.max())
    return feats


def lbp_features(img: np.ndarray) -> dict:
    """Uniform LBP (P=8, R=1) histogram (10 bins) + entropy/energy of the histogram."""
    lbp = local_binary_pattern(img, P=LBP_P, R=LBP_R, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(LBP_P + 3), range=(0, LBP_P + 2))
    hist = hist.astype(np.float64)
    hist /= hist.sum() + 1e-12
    feats = {f"lbp_bin{i}": hist[i] for i in range(len(hist))}
    p = hist[hist > 0]
    feats["lbp_entropy"] = _safe_float(-(p * np.log2(p)).sum())
    feats["lbp_energy"] = float((hist ** 2).sum())
    feats["lbp_mean"] = _safe_float(lbp.mean())
    feats["lbp_std"] = _safe_float(lbp.std())
    return feats


def hog_features(img: np.ndarray, pixels_per_cell: int = 32) -> dict:
    """Compact HOG: average orientation-energy per bin plus global stats."""
    h = hog(img, orientations=9, pixels_per_cell=(pixels_per_cell, pixels_per_cell),
            cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    # aggregate the full descriptor into 9 orientation means to stay compact
    n_cells_side = img.shape[0] // pixels_per_cell
    per_cell = h.reshape(n_cells_side - 1, n_cells_side - 1, 2, 2, 9).mean(axis=(2, 3))
    feats = {f"hog_orient{i}": _safe_float(per_cell[..., i].mean()) for i in range(9)}
    feats["hog_mean"] = _safe_float(h.mean())
    feats["hog_std"] = _safe_float(h.std())
    feats["hog_energy"] = _safe_float((h ** 2).sum())
    feats["hog_max"] = _safe_float(h.max())
    return feats


def edge_features(img: np.ndarray) -> dict:
    """Sobel gradient statistics + Canny edge density."""
    gx = cv2_sobel(img, dx=1, dy=0)
    gy = cv2_sobel(img, dx=0, dy=1)
    mag = np.sqrt(gx.astype(np.float64) ** 2 + gy.astype(np.float64) ** 2)
    edges = cv2.Canny(img, 60, 180)
    feats = {
        "edge_density": float((edges > 0).mean()),
        "edge_grad_mean": float(mag.mean()),
        "edge_grad_std": float(mag.std()),
        "edge_grad_max": float(mag.max()),
        "edge_grad_p90": float(np.percentile(mag, 90)),
        "edge_grad_entropy": _safe_float(sps.entropy(
            np.histogram(mag, bins=32, range=(0, 400), density=True)[0], base=2)),
    }
    return feats


def cv2_sobel(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return cv2.Sobel(img, cv2.CV_64F, dx, dy, ksize=3)


def extract_all_features(path: str, size: int = 192) -> dict:
    """Full feature vector for one image (preprocess -> all groups)."""
    img = preprocess_path(path, size=size)
    feats = {}
    feats.update(intensity_features(img))
    feats.update(glcm_features(img))
    feats.update(lbp_features(img))
    feats.update(hog_features(img))
    feats.update(shape_features(img, size=size))
    feats.update(edge_features(img))
    return feats


FEATURE_GROUPS_ORDER = ["intensity", "glcm", "lbp", "hog", "shape", "edge"]


def extract_dataset(records: list[dict], size: int = 192, log_every: int = 500) -> pd.DataFrame:
    """Extract features for a list of {path, class, image_id} records."""
    rows = []
    for i, rec in enumerate(records):
        try:
            feats = extract_all_features(rec["path"], size=size)
        except Exception as e:  # corrupted image -> record and skip
            feats = {}
            print(f"[WARN] failed {rec['image_id']}: {e}")
        row = {"image_id": rec["image_id"], "class": rec["class"],
               "split": rec["split"], "path": rec["path"]}
        row.update(feats)
        rows.append(row)
        if (i + 1) % log_every == 0:
            print(f"  extracted {i + 1}/{len(records)}")
    return pd.DataFrame(rows)


def feature_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Describe every feature column: group, dtype, n_unique, mean, std."""
    meta_rows = []
    for col in df.columns:
        if col in {"image_id", "class", "split", "path"}:
            meta_rows.append({"feature": col, "group": "identifier", "dtype": str(df[col].dtype),
                              "n_unique": df[col].nunique(), "mean": np.nan, "std": np.nan})
            continue
        group = next((g for g, pre in {
            "intensity": "int_", "glcm": "glcm_", "lbp": "lbp_", "hog": "hog_",
            "shape": "shape_", "edge": "edge_"}.items() if col.startswith(pre)), "other")
        meta_rows.append({"feature": col, "group": group, "dtype": str(df[col].dtype),
                          "n_unique": df[col].nunique(),
                          "mean": _safe_float(df[col].mean()),
                          "std": _safe_float(df[col].std())})
    return pd.DataFrame(meta_rows)
