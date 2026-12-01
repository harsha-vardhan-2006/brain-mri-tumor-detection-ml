"""Flask web front-end for the brain-MRI tumor-detection model.

Thin HTTP layer over the exact inference path used by scripts/predict.py:
the same preprocessing (src/preprocessing.py), the same 78 handcrafted
features (src/features.py), and the same fitted artifact
(models/final_model.joblib, 55 selected features). Nothing is retrained here.

Run locally:
    .venv/Scripts/python -m flask --app webapp.app run --port 5000
Or with a production server:
    gunicorn --preload --workers 1 --threads 4 --bind 0.0.0.0:5000 webapp.app:app
"""
import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict import DISCLAIMER, load_bundle, predict_image  # noqa: E402
from src.config import CLASSES  # noqa: E402

MODEL_PATH = ROOT / "models" / "final_model.joblib"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_SIDE = 32  # pixels; smaller images carry no usable texture

MODEL_INFO = {
    "name": "Weighted ensemble (RBF-SVM + Random Forest + XGBoost)",
    "test_accuracy": 0.9527,
    "test_macro_f1": 0.9492,
    "features": 55,
    "classes": CLASSES,
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.json.sort_keys = False

_bundle = None
_bundle_lock = threading.Lock()


def get_bundle() -> dict:
    """Load the 42 MB model bundle once, on first use."""
    global _bundle
    if _bundle is None:
        with _bundle_lock:
            if _bundle is None:
                if not MODEL_PATH.exists():
                    raise RuntimeError(f"Trained model missing: {MODEL_PATH}")
                _bundle = load_bundle(str(MODEL_PATH))
    return _bundle


def _error(message: str, status: int):
    return jsonify({"ok": False, "error": message}), status


@app.get("/")
def index():
    return render_template("index.html", model=MODEL_INFO, disclaimer=DISCLAIMER)


@app.get("/healthz")
def healthz():
    return jsonify({
        "ok": True,
        "model_present": MODEL_PATH.exists(),
        "model_loaded": _bundle is not None,
    })


@app.post("/api/predict")
def api_predict():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return _error("No image uploaded. Send the file in the 'image' field.", 400)

    ext = Path(upload.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return _error(
            "Unsupported file type. Please upload a JPG, PNG, BMP or TIFF image.", 415)

    data = upload.read()
    if not data:
        return _error("The uploaded file is empty.", 400)

    # Validate decodability before touching the feature pipeline.
    buf = np.frombuffer(data, dtype=np.uint8)
    probe = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if probe is None or probe.size == 0:
        return _error("This file could not be read as an image.", 400)
    if min(probe.shape[:2]) < MIN_SIDE:
        return _error(
            f"Image is too small ({probe.shape[1]}x{probe.shape[0]}). "
            f"Use an image at least {MIN_SIDE}x{MIN_SIDE} pixels.", 400)

    try:
        get_bundle()
    except Exception:  # pragma: no cover - deployment misconfiguration
        app.logger.exception("model unavailable")
        return _error("The model is not available on the server.", 503)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        result = predict_image(tmp_path, bundle=get_bundle(), all_probs=True)
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception:  # pragma: no cover - unexpected pipeline failure
        app.logger.exception("prediction failed")
        return _error("Prediction failed while processing this image.", 500)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    probs = result.get("class_probabilities") or {}
    top = max(probs, key=probs.get) if probs else None

    return jsonify({
        "ok": True,
        "prediction": result["prediction"],
        "tumor_detected": result["tumor_detected"],
        "subtype": result["subtype"],
        "confidence": result["confidence"],
        "top_class": top,
        "low_confidence": result["confidence"] is not None and result["confidence"] < 0.60,
        "probabilities": probs,
        "filename": upload.filename,
        "model": {"name": MODEL_INFO["name"], "features": MODEL_INFO["features"]},
        "disclaimer": DISCLAIMER,
    })


@app.errorhandler(413)
def too_large(_):
    return _error("Image is larger than 10 MB. Please upload a smaller file.", 413)


if __name__ == "__main__":
    get_bundle()  # warm up before the first request
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
