import json
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[2]

_MODEL_DIR = ROOT_DIR / "models" / "segmentation"
_KERAS_PATH = _MODEL_DIR / "isic_unet_mnv2_best.keras"
_H5_PATH = _MODEL_DIR / "isic_unet_mnv2_best.h5"

# .keras na thakle .h5, tao na thakle puran model
if _KERAS_PATH.is_file():
    SEGMENTATION_MODEL_PATH = _KERAS_PATH
elif _H5_PATH.is_file():
    SEGMENTATION_MODEL_PATH = _H5_PATH
else:
    SEGMENTATION_MODEL_PATH = _MODEL_DIR / "isic_unet_split_best.keras"

# Training er IMAGE_SIZE er sathe same
IMAGE_SIZE = (192, 192)


def _load_threshold(default=0.5):
    for name in ("threshold_report.json", "mnv2_training_report.json"):
        path = _MODEL_DIR / name
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as file:
                    return float(json.load(file)["best_threshold"])
            except Exception:
                pass
    return default


MASK_THRESHOLD = _load_threshold()

# Model input [0,1] expect kore (Rescaling layer model er bhitore ache)
IMAGE_NORMALIZATION = 255.0

# Prediction output directory
OUTPUT_DIR = ROOT_DIR / "segmentation_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)