import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path

from train_segmentation import (
    build_unet,
    BEST_WEIGHTS_PATH,
    BEST_MODEL_PATH,
)


def main():
    if not BEST_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Weights not found: {BEST_WEIGHTS_PATH}")

    # pretrained=False: imagenet download lagbe na, weights file theke load hobe
    model, _ = build_unet(pretrained=False)
    model.load_weights(str(BEST_WEIGHTS_PATH))
    print("Weights loaded:", BEST_WEIGHTS_PATH)

    try:
        model.save(BEST_MODEL_PATH)
        print("Saved:", BEST_MODEL_PATH)
    except Exception as error:
        print("keras save failed:", error)
        h5_path = Path(BEST_MODEL_PATH).with_suffix(".h5")
        model.save(h5_path)
        print("Saved:", h5_path)


if __name__ == "__main__":
    main()