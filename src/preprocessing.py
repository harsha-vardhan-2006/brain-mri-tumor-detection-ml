"""Image preprocessing (classical, OpenCV only).

Pipeline stages per image:
  1. load + validate (readable, non-empty)
  2. grayscale conversion
  3. resize to a fixed working resolution
  4. background removal (zero out non-brain pixels using a large-radius threshold)
  5. intensity normalization (robust percentile stretch to [0, 255])
  6. denoising (median filter)
  7. CLAHE contrast enhancement
  8. light morphological opening (removes salt-and-pepper specks)
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    size: int = 192
    # NOTE: defaults chosen by validation comparison (see scripts/compare_preprocessing.py):
    # baseline (denoise/CLAHE/morphology OFF) beat the full chain on 1000-image val split.
    denoise: bool = False
    clahe: bool = False
    morphology: bool = False


def load_grayscale(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError(f"Unreadable or empty image: {path}")
    return img


def resize(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def remove_background(img: np.ndarray) -> np.ndarray:
    """Zero out non-brain background using Otsu threshold + largest component fill."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # keep only the largest connected component (the brain)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(img)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out[labels == largest] = img[labels == largest]
    return out


def normalize_intensity(img: np.ndarray) -> np.ndarray:
    """Robust percentile stretch (1st-99th) to full 8-bit range."""
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    if hi <= lo:
        return np.zeros_like(img)
    out = np.clip((img.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255)
    return out.astype(np.uint8)


def denoise(img: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(img, 3)


def apply_clahe(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def morphology_clean(img: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)


def preprocess(img_gray: np.ndarray, cfg: PreprocessConfig | None = None) -> np.ndarray:
    """Full preprocessing chain. Returns uint8 grayscale image."""
    cfg = cfg or PreprocessConfig()
    out = resize(img_gray, cfg.size)
    out = remove_background(out)
    out = normalize_intensity(out)
    if cfg.denoise:
        out = denoise(out)
    if cfg.clahe:
        out = apply_clahe(out)
    if cfg.morphology:
        out = morphology_clean(out)
    return out


def preprocess_path(path: str, cfg: PreprocessConfig | None = None,
                    size: int | None = None) -> np.ndarray:
    if size is not None:
        cfg = cfg or PreprocessConfig()
        cfg.size = size
    return preprocess(load_grayscale(path), cfg)


def before_after_figure(paths: list[str], out_path: str, n: int = 5) -> None:
    """Save a figure showing original vs preprocessed for n sample images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(paths))
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.5))
    if n == 1:
        axes = axes.reshape(2, 1)
    for i in range(n):
        raw = load_grayscale(paths[i])
        proc = preprocess(raw)
        axes[0, i].imshow(raw, cmap="gray")
        axes[0, i].set_title("Original", fontsize=9)
        axes[1, i].imshow(proc, cmap="gray")
        axes[1, i].set_title("Preprocessed", fontsize=9)
        for r in range(2):
            axes[r, i].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
