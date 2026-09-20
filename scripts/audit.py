"""Dataset audit: counts, formats, dimensions, corruption, duplicates, near-dupes."""
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src.config import TRAIN_DIR, TEST_DIR, CLASSES
from src.utils import list_images, md5_of_file, save_json


def ahash(img, size=16):
    img = cv2.resize(img, (size, size))
    return (img > img.mean()).flatten()


def audit():
    findings = {}
    all_records = list_images(TRAIN_DIR) + list_images(TEST_DIR)
    findings["total_images"] = len(all_records)

    # counts per split/class
    counts = {}
    for split_name, recs in [("Training", list_images(TRAIN_DIR)), ("Testing", list_images(TEST_DIR))]:
        counts[split_name] = {c: sum(1 for r in recs if r["class"] == c) for c in CLASSES}
        counts[split_name]["total"] = len(recs)
    findings["class_counts"] = counts

    # formats
    ext = Counter(r["path"].rsplit(".", 1)[-1].lower() for r in all_records)
    findings["formats"] = dict(ext)

    # readability, dimensions, corruption
    dims = Counter()
    corrupted = []
    for rec in all_records:
        img = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            corrupted.append(rec["image_id"])
        else:
            dims[f"{img.shape[1]}x{img.shape[0]}"] += 1
    findings["corrupted_images"] = corrupted
    findings["dimension_counts"] = dict(dims.most_common(10))

    # exact duplicates via md5
    hashes = {}
    dup_groups = []
    for rec in all_records:
        h = md5_of_file(rec["path"])
        hashes.setdefault(h, []).append(rec["image_id"])
    dup_groups = [v for v in hashes.values() if len(v) > 1]
    findings["exact_duplicate_groups"] = len(dup_groups)
    findings["exact_duplicate_examples"] = dup_groups[:10]

    # cross-split exact overlap (leakage check)
    train_h = {md5_of_file(r["path"]) for r in list_images(TRAIN_DIR)}
    overlap = []
    for r in list_images(TEST_DIR):
        if md5_of_file(r["path"]) in train_h:
            overlap.append(r["image_id"])
    findings["train_test_exact_overlap"] = overlap

    # near-duplicates via perceptual hash WITHIN train (sampled for speed)
    train_recs = list_images(TRAIN_DIR)
    phash_map = {}
    near_dupe_groups = []
    for rec in train_recs:
        img = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h = ahash(img).tobytes()
        phash_map.setdefault(h, []).append(rec["image_id"])
    near_dupe_groups = [v for v in phash_map.values() if len(v) > 1]
    n_near_imgs = sum(len(g) for g in near_dupe_groups)
    findings["near_duplicate_groups_train"] = len(near_dupe_groups)
    findings["near_duplicate_images_train"] = n_near_imgs
    findings["near_duplicate_examples"] = near_dupe_groups[:8]

    # cross-split NEAR overlap (hash collision check; stricter: same ahash)
    test_near_overlap = []
    for r in list_images(TEST_DIR):
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h = ahash(img).tobytes()
        if h in phash_map:
            test_near_overlap.append({"test": r["image_id"], "train": phash_map[h][:2]})
    findings["train_test_near_overlap_pairs"] = len(test_near_overlap)
    findings["train_test_near_overlap_examples"] = test_near_overlap[:8]

    save_json(findings, "reports/audit_findings.json")
    print(f"total={findings['total_images']} corrupted={len(corrupted)} "
          f"dup_groups={len(dup_groups)} train/test_exact={len(overlap)} "
          f"train/test_near={len(test_near_overlap)}")
    return findings


if __name__ == "__main__":
    audit()
