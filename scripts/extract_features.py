"""Parallel feature extraction for all images -> results/features.csv."""
import sys
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import TRAIN_DIR, TEST_DIR, FEATURES_CSV, FEATURE_META_CSV
from src.utils import list_images
from src.features import extract_all_features, feature_metadata


def _work(rec):
    try:
        feats = extract_all_features(rec["path"], size=192)
        return {"image_id": rec["image_id"], "class": rec["class"], "split": rec["split"],
                "path": rec["path"], **feats}
    except Exception as e:
        return {"image_id": rec["image_id"], "class": rec["class"], "split": rec["split"],
                "path": rec["path"], "__error__": str(e)[:200]}


def main():
    records = list_images(TRAIN_DIR) + list_images(TEST_DIR)
    print(f"extracting features for {len(records)} images on {min(8, __import__('os').cpu_count())} workers")
    with Pool(processes=8) as pool:
        rows = pool.map(_work, records, chunksize=16)

    errors = [r for r in rows if "__error__" in r]
    if errors:
        print(f"{len(errors)} extraction failures, e.g. {errors[0]}")
    df = pd.DataFrame([r for r in rows if "__error__" not in r])
    print("feature frame:", df.shape)
    df.to_csv(FEATURES_CSV, index=False)

    meta = feature_metadata(df)
    meta.to_csv(FEATURE_META_CSV, index=False)
    print(f"saved {FEATURES_CSV} and {FEATURE_META_CSV}")
    print("feature columns:", df.shape[1] - 4)


if __name__ == "__main__":
    main()
