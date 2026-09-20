"""Central configuration: paths, classes, constants, seeds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
CONF_MAT = RESULTS / "confusion_matrices"
FEAT_IMP = RESULTS / "feature_importance"
PREDICTIONS = RESULTS / "predictions"
MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
NOTEBOOKS = ROOT / "notebooks"

for d in [DATA_DIR, RESULTS, FIGURES, METRICS, CONF_MAT, FEAT_IMP, PREDICTIONS,
          MODELS_DIR, REPORTS, NOTEBOOKS, RESULTS / "features_tmp"]:
    d.mkdir(parents=True, exist_ok=True)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

SEED = 42
IMG_SIZE = 192            # working resolution for feature extraction
GLCM_LEVELS = 64          # gray-level quantization for GLCM
VAL_FRACTION = 0.20       # of official Training split
FEATURES_CSV = RESULTS / "features.csv"
FEATURE_META_CSV = RESULTS / "feature_metadata.csv"

# Feature group prefixes used for ablation studies
GROUP_PREFIXES = {
    "intensity": "int_",
    "glcm": "glcm_",
    "lbp": "lbp_",
    "hog": "hog_",
    "shape": "shape_",
    "gradient": "edge_",
}
