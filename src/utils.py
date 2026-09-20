"""Shared utilities."""
import json
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, TRAIN_DIR, TEST_DIR, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def list_images(split_dir: Path) -> list[dict]:
    """Return records for every image file under a split dir (class subfolders)."""
    records = []
    for cls in CLASSES:
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                records.append({
                    "path": str(p),
                    "split": split_dir.name,
                    "class": cls,
                    "image_id": f"{split_dir.name}/{cls}/{p.name}",
                })
    return records


def md5_of_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_df(df: pd.DataFrame, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fmt_pct(x: float) -> str:
    return f"{100 * x:.2f}%"
