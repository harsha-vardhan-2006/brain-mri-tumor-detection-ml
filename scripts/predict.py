"""Single-image prediction: MRI image -> preprocessing -> features -> trained model -> prediction.

Reuses the EXACT trained artifact (models/final_model.joblib) and the same
preprocessing / feature-extraction code (src/) used in the experiment - no
re-training, no methodology change. Classical ML only.

Usage:
    .venv/Scripts/python scripts/predict.py path/to/new_mri.jpg
    .venv/Scripts/python scripts/predict.py path/to/new_mri.jpg --all-probs
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import CLASSES, IDX_TO_CLASS, MODELS_DIR  # noqa: E402
from src.features import extract_all_features  # noqa: E402

DISCLAIMER = ("Research/educational prototype - NOT a medical diagnostic device "
              "and NOT clinically validated.")


def load_bundle(model_path: str | None = None) -> dict:
    """Load the trained final model bundle (model + selected feature list)."""
    path = Path(model_path) if model_path else MODELS_DIR / "final_model.joblib"
    if not path.exists():
        sys.exit(f"[ERROR] Trained model not found: {path}\n"
                 "        Run scripts/extract_features.py and scripts/run_pipeline.py first.")
    return joblib.load(path)


def predict_image(image_path: str, bundle: dict | None = None,
                  all_probs: bool = False) -> dict:
    """Full inference path for one MRI image (same features as training)."""
    bundle = bundle or load_bundle()
    selected_cols = bundle["selected_cols"]

    feats = extract_all_features(image_path)            # identical to training pipeline
    X = pd.DataFrame([feats])[selected_cols].astype(float)

    model = bundle["model"]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    pred_idx = int(model.predict(X)[0])
    pred_class = IDX_TO_CLASS[pred_idx]

    return {
        "image": str(image_path),
        "tumor_detected": pred_class != "notumor",
        "prediction": "TUMOR DETECTED" if pred_class != "notumor" else "NO TUMOR DETECTED",
        "subtype": None if pred_class == "notumor" else pred_class,
        "confidence": round(float(np.max(proba)), 4) if proba is not None else None,
        "class_probabilities": ({CLASSES[i]: round(float(p), 4)
                                 for i, p in enumerate(proba)}
                                if (all_probs and proba is not None) else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Predict on a single brain MRI image "
                    "(classical image-processing + ML pipeline).")
    ap.add_argument("image", help="path to an MRI image (jpg/jpeg/png/bmp/tif)")
    ap.add_argument("--model", default=None,
                    help="path to final_model.joblib (default: models/final_model.joblib)")
    ap.add_argument("--all-probs", action="store_true",
                    help="also print per-class probabilities")
    args = ap.parse_args()

    if not Path(args.image).exists():
        sys.exit(f"[ERROR] Image not found: {args.image}")

    result = predict_image(args.image, all_probs=args.all_probs)

    print("=" * 62)
    print(f"Image                 : {result['image']}")
    print(f"Model prediction      : {result['prediction']}")
    if result["subtype"]:
        print(f"Predicted type        : {result['subtype']}")
    if result["confidence"] is not None:
        print(f"Confidence            : {result['confidence']:.2%}")
    if result["class_probabilities"]:
        print("Per-class probabilities:")
        for cls, p in result["class_probabilities"].items():
            print(f"  P({cls:<11s}) = {p:.4f}")
    print("-" * 62)
    print(DISCLAIMER)
    print("=" * 62)


if __name__ == "__main__":
    main()
