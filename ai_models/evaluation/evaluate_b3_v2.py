import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)

# ---------------- CONFIG ----------------
IMAGE_SIZE = (300, 300)
BATCH_SIZE = 4
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

DATASET_ROOT = Path(r"F:\SkinSense-Datasets\Balance Dataset\HAM10000_Balanced_20261014_000220")
SPLIT_CSV = DATASET_ROOT / "original_lesion_split.csv"
IMG_ROOT = Path(r"C:\Users\HELLO\OneDrive\Desktop\Skin Diseases\HAM10000")

OUT_DIR = Path("outputs_b3_v2")
MODEL_PATH = OUT_DIR / "b3_v2_best.keras"
BIAS_PATH = OUT_DIR / "bias.json"
EVAL_DIR = OUT_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_TO_EVAL = "test"     # "validation" dile val te evaluate hobe


# ---------------- DATA ----------------
def load_split(split):
    df = pd.read_csv(SPLIT_CSV)
    lookup = {}
    for p in IMG_ROOT.rglob("*.jpg"):
        if any(part.startswith("HAM10000_Balanced_") for part in p.parts):
            continue
        lookup[p.stem] = str(p)
    df["path"] = df["image_id"].map(lookup)
    assert df["path"].notna().all(), "Kichu original image paoa jai nai"
    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype("int32")
    return df[df["split"] == split].reset_index(drop=True)


def load_img(path, label):
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    s = tf.minimum(tf.shape(img)[0], tf.shape(img)[1])
    img = tf.image.resize_with_crop_or_pad(img, s, s)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)
    img.set_shape((*IMAGE_SIZE, 3))
    return img, label


def make_ds(df, fn=None):
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    ds = ds.map(load_img, num_parallel_calls=2)
    if fn is not None:
        ds = ds.map(lambda x, y, f=fn: (f(x), y))
    return ds.batch(BATCH_SIZE).prefetch(1)


def predict_plain(model, df):
    return model.predict(make_ds(df), verbose=0)


def predict_tta(model, df):
    fns = [None,
           tf.image.flip_left_right,
           tf.image.flip_up_down,
           lambda x: tf.image.flip_left_right(tf.image.flip_up_down(x))]
    return np.mean([model.predict(make_ds(df, f), verbose=0) for f in fns], axis=0)


# ---------------- PLOTS ----------------
def plot_cm(cm, title, path, normalize=False):
    data = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(data, interpolation="nearest", cmap="Blues",
                   vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted label", ylabel="True label", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thr = data.max() / 2
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]:.2f}" if normalize else str(int(data[i, j]))
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if data[i, j] > thr else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate(name, y, pred, tag):
    acc = accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro", zero_division=0)
    bal = balanced_accuracy_score(y, pred)

    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print(f"Accuracy: {acc * 100:.2f}% | Macro F1: {mf1:.4f} | Balanced Acc: {bal:.4f}")
    print(classification_report(y, pred, labels=range(len(CLASS_NAMES)),
                                target_names=CLASS_NAMES, digits=3, zero_division=0))

    cm = confusion_matrix(y, pred, labels=range(len(CLASS_NAMES)))
    print("Confusion matrix (row = true, col = predicted):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

    plot_cm(cm, f"{name} - counts", EVAL_DIR / f"cm_{tag}_counts.png")
    plot_cm(cm, f"{name} - recall per class", EVAL_DIR / f"cm_{tag}_normalized.png", normalize=True)

    rep = classification_report(y, pred, labels=range(len(CLASS_NAMES)),
                                target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {"accuracy": acc, "macro_f1": mf1, "balanced_accuracy": bal,
            "report": rep, "confusion_matrix": cm.tolist()}


# ---------------- MAIN ----------------
def main():
    print("GPU:", tf.config.list_physical_devices("GPU"))
    df = load_split(SPLIT_TO_EVAL)
    y = df["label"].values
    print(f"{SPLIT_TO_EVAL} images: {len(df)}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    p_plain = predict_plain(model, df)
    p_tta = predict_tta(model, df)

    results = {}
    results["plain"] = evaluate("Plain", y, p_plain.argmax(1), "plain")
    results["tta"] = evaluate("TTA", y, p_tta.argmax(1), "tta")

    pred_final = p_tta.argmax(1)
    if BIAS_PATH.exists():
        bias_dict = json.load(open(BIAS_PATH))["bias"]
        bias = np.array([bias_dict[c] for c in CLASS_NAMES])
        pred_final = (np.log(p_tta + 1e-9) + bias).argmax(1)
        results["tta_bias"] = evaluate("TTA + bias", y, pred_final, "tta_bias")
    else:
        print("\nbias.json paoa jai nai, TTA + bias skip kora holo.")

    # Kon image gulo vul hoyeche seta dekhar jonno
    out = df[["image_id", "lesion_id", "dx"]].copy()
    out["pred"] = [CLASS_NAMES[i] for i in pred_final]
    out["confidence"] = p_tta.max(1).round(4)
    out["correct"] = out["dx"] == out["pred"]
    for i, c in enumerate(CLASS_NAMES):
        out[f"p_{c}"] = p_tta[:, i].round(4)
    out.to_csv(EVAL_DIR / "predictions.csv", index=False)

    with open(EVAL_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nShob output save hoyeche: {EVAL_DIR.resolve()}")


if __name__ == "__main__":
    main()