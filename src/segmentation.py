"""ROI / brain localization (classical image processing).

NOTE: The dataset has no tumor masks. This module performs *brain ROI
localization* (skull/background suppression + largest tissue region), NOT
clinically validated tumor segmentation. Shape features below describe the
localized brain region, not a tumor boundary.
"""
import cv2
import numpy as np

from .preprocessing import PreprocessConfig, resize


def brain_mask(img_gray: np.ndarray) -> np.ndarray:
    """Binary mask of the brain region for an 8-bit grayscale image."""
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    mask = np.zeros_like(th)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask[labels == largest] = 255
    # fill holes so interior darkness doesn't count as background
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return mask


def largest_contour(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def shape_features(img_gray: np.ndarray, size: int = 192) -> dict:
    """Geometric descriptors of the localized brain ROI (scale-normalized)."""
    m = brain_mask(img_gray)
    cnt = largest_contour(m)
    feats = {}
    if cnt is None:
        return {k: 0.0 for k in [
            "shape_area", "shape_perimeter", "shape_circularity",
            "shape_aspect_ratio", "shape_extent", "shape_solidity",
            "shape_equiv_diameter", "shape_bbox_fill", "shape_centroid_x",
            "shape_centroid_y", "shape_ellipse_ecc",
        ]}
    area = cv2.contourArea(cnt)
    per = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    feats["shape_area"] = area / (size * size)
    feats["shape_perimeter"] = per / (4.0 * size)
    feats["shape_circularity"] = 4 * np.pi * area / (per ** 2 + 1e-8)
    feats["shape_aspect_ratio"] = w / (h + 1e-8)
    feats["shape_extent"] = area / (w * h + 1e-8)
    feats["shape_solidity"] = area / (hull_area + 1e-8)
    feats["shape_equiv_diameter"] = 2 * np.sqrt(area / np.pi) / size
    feats["shape_bbox_fill"] = (w * h) / (size * size)
    M = cv2.moments(cnt)
    feats["shape_centroid_x"] = (M["m10"] / (M["m00"] + 1e-8)) / size
    feats["shape_centroid_y"] = (M["m01"] / (M["m00"] + 1e-8)) / size
    if len(cnt) >= 5:
        _, (MA, ma), _ = cv2.fitEllipse(cnt)
        feats["shape_ellipse_ecc"] = float(np.sqrt(1 - (MA / ma) ** 2)) if ma > 0 else 0.0
    else:
        feats["shape_ellipse_ecc"] = 0.0
    return feats


def roi_overlay_figure(paths: list[str], out_path: str, n: int = 5) -> None:
    """Save figure: Original -> Enhanced -> ROI mask for n samples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .preprocessing import preprocess, load_grayscale

    n = min(n, len(paths))
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    if n == 1:
        axes = axes.reshape(3, 1)
    for i in range(n):
        raw = load_grayscale(paths[i])
        proc = preprocess(raw)
        mask = brain_mask(proc)
        overlay = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
        overlay[mask > 0] = (overlay[mask > 0] * 0.45 + np.array([0, 140, 255]) * 0.55).astype(np.uint8)
        axes[0, i].imshow(raw, cmap="gray"); axes[0, i].set_title("Original", fontsize=9)
        axes[1, i].imshow(proc, cmap="gray"); axes[1, i].set_title("Enhanced", fontsize=9)
        axes[2, i].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axes[2, i].set_title("Brain ROI", fontsize=9)
        for r in range(3):
            axes[r, i].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
