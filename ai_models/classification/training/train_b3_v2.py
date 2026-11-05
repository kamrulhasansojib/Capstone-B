import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)

# ---------------- CONFIG ----------------
SEED = 42
IMAGE_SIZE = (300, 300)
BATCH_SIZE = 4            # RAM kom, tai 4
HEAD_EPOCHS = 6
FINE_EPOCHS = 30
UNFREEZE_LAST = 80        # 200 theke kom, memory bachbe
SKIP_HEAD = False         # crash er por True koro (head_weights.h5 thakte hobe)
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

DATASET_ROOT = Path(r"F:\SkinSense-Datasets\Balance Dataset\HAM10000_Balanced_20261014_000220")
SPLIT_CSV = DATASET_ROOT / "original_lesion_split.csv"
IMG_ROOT = Path(r"C:\Users\HELLO\OneDrive\Desktop\Skin Diseases\HAM10000")

OUT_DIR = Path("outputs_b3_v2")
OUT_DIR.mkdir(exist_ok=True)
HEAD_W = OUT_DIR / "head_weights.weights.h5"
BEST_W = OUT_DIR / "best_so_far.weights.h5"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass
print("GPU:", tf.config.list_physical_devices("GPU"))


# ---------------- DATA ----------------
def load_frames():
    df = pd.read_csv(SPLIT_CSV)

    lookup = {}
    for p in IMG_ROOT.rglob("*.jpg"):
        if any(part.startswith("HAM10000_Balanced_") for part in p.parts):
            continue
        lookup[p.stem] = str(p)

    df["path"] = df["image_id"].map(lookup)
    assert df["path"].notna().all(), "Kichu original image paoa jai nai"

    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype("int32")
    return {s: df[df["split"] == s].reset_index(drop=True)
            for s in ["train", "validation", "test"]}


def load_img(path, label):
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    s = tf.minimum(tf.shape(img)[0], tf.shape(img)[1])
    img = tf.image.resize_with_crop_or_pad(img, s, s)     # center square crop
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)                         # EfficientNet 0-255 chay
    img.set_shape((*IMAGE_SIZE, 3))
    return img, label


def make_ds(df, train):
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if train:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    return (ds.map(load_img, num_parallel_calls=2)
              .batch(BATCH_SIZE)
              .prefetch(1))


# ---------------- MODEL ----------------
def build_model():
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.5, fill_mode="reflect"),
        tf.keras.layers.RandomZoom(0.15, fill_mode="reflect"),
        tf.keras.layers.RandomContrast(0.15),
    ], name="aug")

    base = tf.keras.applications.EfficientNetB3(
        include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3))
    base.trainable = False

    inp = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = aug(inp)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inp, out), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


class MacroF1(tf.keras.callbacks.Callback):
    """Protita epoch e val macro F1 hishab kore, best weight disk e save kore."""
    def __init__(self, ds, y):
        super().__init__()
        self.ds, self.y = ds, y
        self.best = -1.0

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(self.ds, verbose=0).argmax(1)
        f1 = f1_score(self.y, p, average="macro", zero_division=0)
        logs["val_macro_f1"] = f1
        print(f"  val_macro_f1: {f1:.4f}")
        if f1 > self.best:
            self.best = f1
            self.model.save_weights(str(BEST_W))
            print("  (best weight saved)")
        gc.collect()


def make_callbacks(mf1):
    return [
        mf1,  # sobar age thakte hobe
        tf.keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=6),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max",
                                             factor=0.3, patience=2, min_lr=1e-7, verbose=1),
    ]


# ---------------- INFERENCE ----------------
def predict_tta(model, df):
    fns = [lambda x: x,
           tf.image.flip_left_right,
           tf.image.flip_up_down,
           lambda x: tf.image.flip_left_right(tf.image.flip_up_down(x))]
    probs = []
    for fn in fns:
        ds = make_ds(df, False).map(lambda x, y, f=fn: (f(x), y))
        probs.append(model.predict(ds, verbose=0))
    return np.mean(probs, axis=0)


def tune_bias(probs, y, iters=3, grid=np.linspace(-1.5, 1.5, 31)):
    logp, b = np.log(probs + 1e-9), np.zeros(probs.shape[1])
    best = f1_score(y, (logp + b).argmax(1), average="macro")
    for _ in range(iters):
        for c in range(len(b)):
            for g in grid:
                t = b.copy()
                t[c] = g
                s = f1_score(y, (logp + t).argmax(1), average="macro")
                if s > best:
                    best, b = s, t
    return b, best


def report(name, y, pred):
    print(f"\n=== {name} ===")
    print(f"Acc {accuracy_score(y, pred) * 100:.2f}% | "
          f"macroF1 {f1_score(y, pred, average='macro'):.4f} | "
          f"balAcc {balanced_accuracy_score(y, pred):.4f}")
    print(classification_report(y, pred, labels=range(7),
                                target_names=CLASS_NAMES, digits=2, zero_division=0))
    print(confusion_matrix(y, pred, labels=range(7)))


# ---------------- MAIN ----------------
def main():
    d = load_frames()
    print({k: len(v) for k, v in d.items()})
    print(d["train"]["dx"].value_counts())

    counts = d["train"]["label"].value_counts().sort_index().values
    cw = (len(d["train"]) / (len(CLASS_NAMES) * counts)) ** 0.5
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    print("class_weight:", {CLASS_NAMES[i]: round(w, 2) for i, w in class_weight.items()})

    train_ds = make_ds(d["train"], True)
    val_ds = make_ds(d["validation"], False)
    y_val = d["validation"]["label"].values
    y_test = d["test"]["label"].values

    model, base = build_model()
    mf1 = MacroF1(val_ds, y_val)

    # Phase 1: head
    if SKIP_HEAD and HEAD_W.exists():
        print("\n=== PHASE 1 skip (head weights load) ===")
        model.load_weights(str(HEAD_W))
    else:
        print("\n=== PHASE 1: head ===")
        compile_model(model, 1e-3)
        model.fit(train_ds, epochs=HEAD_EPOCHS, class_weight=class_weight,
                  callbacks=make_callbacks(mf1))
        model.save_weights(str(HEAD_W))
    gc.collect()

    # Phase 2: fine-tune (BN frozen, shesh er layer gulo unfreeze)
    print("\n=== PHASE 2: fine-tune ===")
    mf1.best = -1.0   # phase 2 er best alada track hobe
    base.trainable = True
    for l in base.layers[:-UNFREEZE_LAST]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = False
    compile_model(model, 3e-5)
    model.fit(train_ds, epochs=FINE_EPOCHS, class_weight=class_weight,
              callbacks=make_callbacks(mf1))

    model.load_weights(str(BEST_W))
    print("\nBest val macro F1:", round(mf1.best, 4))
    model.save(OUT_DIR / "b3_v2_best.keras")

    # Test
    p_val = predict_tta(model, d["validation"])
    p_test = predict_tta(model, d["test"])
    b, vf1 = tune_bias(p_val, y_val)
    print("bias:", dict(zip(CLASS_NAMES, b.round(2))), "| val F1 after tune:", round(vf1, 4))

    p_plain = model.predict(make_ds(d["test"], False), verbose=0)
    report("Plain", y_test, p_plain.argmax(1))
    report("TTA", y_test, p_test.argmax(1))
    report("TTA + bias", y_test, (np.log(p_test + 1e-9) + b).argmax(1))

    with open(OUT_DIR / "bias.json", "w") as f:
        json.dump({"bias": dict(zip(CLASS_NAMES, map(float, b)))}, f, indent=2)


if __name__ == "__main__":
    main()