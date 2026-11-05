import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json

import numpy as np

from train_segmentation import (
    build_unet,
    select_folder,
    load_pairs,
    load_arrays,
    BEST_WEIGHTS_PATH,
    OUTPUT_DIR,
)


def predict_probs(model, images):
    x = images.astype("float32") / 255.0
    return model.predict(x, batch_size=8, verbose=1)[..., 0]


def per_image_scores(probs, truth, threshold):
    pred = probs >= threshold
    inter = (pred * truth).sum(axis=(1, 2))
    p_sum = pred.sum(axis=(1, 2))
    t_sum = truth.sum(axis=(1, 2))
    dice = (2 * inter + 1e-6) / (p_sum + t_sum + 1e-6)
    iou = (inter + 1e-6) / (p_sum + t_sum - inter + 1e-6)
    return dice, iou


def main():
    if not BEST_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Weights not found: {BEST_WEIGHTS_PATH}")

    image_dir = select_folder("Select ISIC Task 1 input images folder")
    mask_dir = select_folder("Select ISIC Task 1 ground-truth masks folder")
    pairs = load_pairs(image_dir, mask_dir)

    print("Loading validation and test sets...")
    x_va, y_va = load_arrays(pairs["validation"])
    x_te, y_te = load_arrays(pairs["test"])
    y_va = y_va[..., 0].astype("float32")
    y_te = y_te[..., 0].astype("float32")

    model, _ = build_unet(pretrained=False)
    model.load_weights(str(BEST_WEIGHTS_PATH))

    print("\nPredicting validation...")
    p_va = predict_probs(model, x_va)
    print("Predicting test...")
    p_te = predict_probs(model, x_te)

    # Threshold validation set theke choose hoy (test theke na)
    table = {}
    best_t, best_d = 0.5, 0.0
    for t in np.arange(0.20, 0.81, 0.05):
        dice, _ = per_image_scores(p_va, y_va, t)
        d = float(dice.mean())
        table[round(float(t), 2)] = round(d, 4)
        if d > best_d:
            best_t, best_d = round(float(t), 2), d

    val_dice, val_iou = per_image_scores(p_va, y_va, best_t)
    test_dice, test_iou = per_image_scores(p_te, y_te, best_t)

    report = {
        "best_threshold": best_t,
        "validation_dice_table": table,
        "validation": {
            "dice": round(float(val_dice.mean()), 4),
            "iou": round(float(val_iou.mean()), 4),
        },
        "test": {
            "dice": round(float(test_dice.mean()), 4),
            "iou": round(float(test_iou.mean()), 4),
            "dice_median": round(float(np.median(test_dice)), 4),
            "images_below_dice_0.7": int((test_dice < 0.7).sum()),
            "total_images": int(len(test_dice)),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "threshold_report.json"
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + json.dumps(report, indent=4))
    print("\nSaved:", out_path)
    print(f"\n==> App slider default {best_t} koro.")


if __name__ == "__main__":
    main()