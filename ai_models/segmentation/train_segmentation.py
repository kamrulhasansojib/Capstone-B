import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # oneDNN memory crash avoid kore

import csv
import json
import random
from pathlib import Path
from tkinter import Tk, filedialog

import numpy as np
import tensorflow as tf
from PIL import Image


# ---------------- Configuration ----------------

SEED = 42
IMAGE_SIZE = (192, 192)
BATCH_SIZE = 8               # memory crash hole 4 koro
EPOCHS_FROZEN = 3
EPOCHS_FINETUNE = 12
PATIENCE = 4

RESUME = True                # best.weights.h5 thakle oikhan theke continue
RESUME_BEST_DICE = 0.8687    # epoch 3 er val dice

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

SPLIT_CSV = SCRIPT_DIR / "splits" / "isic_segmentation_split.csv"
OUTPUT_DIR = PROJECT_ROOT / "models" / "segmentation"

BEST_MODEL_PATH = OUTPUT_DIR / "isic_unet_mnv2_best.keras"
BEST_WEIGHTS_PATH = OUTPUT_DIR / "isic_unet_mnv2_best.weights.h5"
LAST_WEIGHTS_PATH = OUTPUT_DIR / "isic_unet_mnv2_last.weights.h5"
PHASE1_WEIGHTS_PATH = OUTPUT_DIR / "isic_unet_mnv2_phase1.weights.h5"


# ---------------- Folder selection ----------------

def select_folder(title):
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    folder = filedialog.askdirectory(title=title)

    root.destroy()

    if not folder:
        raise SystemExit("Folder selection cancelled.")

    return Path(folder)


# ---------------- Load and verify split ----------------

def load_pairs(image_dir, mask_dir):
    if not SPLIT_CSV.is_file():
        raise FileNotFoundError(
            "Split CSV missing. Run split_segmentation_dataset.py first."
        )

    pairs = {
        "train": [],
        "validation": [],
        "test": [],
    }

    with SPLIT_CSV.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required_columns = {"split", "image", "mask"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Split CSV columns are incorrect.")

        for row in reader:
            split = row["split"]

            if split not in pairs:
                raise ValueError(f"Unknown split: {split}")

            image_path = image_dir / row["image"]
            mask_path = mask_dir / row["mask"]

            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path.name}")

            if not mask_path.is_file():
                raise FileNotFoundError(f"Mask not found: {mask_path.name}")

            expected_mask = f"{image_path.stem}_segmentation.png"

            if mask_path.name != expected_mask:
                raise ValueError(f"Image-mask ID mismatch: {image_path.name}")

            pairs[split].append((image_path, mask_path))

    if any(not pairs[name] for name in pairs):
        raise ValueError("One or more splits are empty.")

    split_ids = {
        name: {image.name for image, _ in entries}
        for name, entries in pairs.items()
    }

    if (
        split_ids["train"] & split_ids["validation"]
        or split_ids["train"] & split_ids["test"]
        or split_ids["validation"] & split_ids["test"]
    ):
        raise ValueError("Data leakage detected between splits.")

    total = sum(len(entries) for entries in pairs.values())

    if total != len(set.union(*split_ids.values())):
        raise ValueError("Duplicate image IDs detected.")

    return pairs


# ---------------- Data (RAM e uint8 hishebe load) ----------------

def load_pair(image_path, mask_path):
    with Image.open(image_path) as img:
        img = img.convert("RGB").resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.BILINEAR,
        )
        img = np.asarray(img, dtype=np.uint8)

    with Image.open(mask_path) as m:
        m = m.convert("L").resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.NEAREST,
        )
        m = (np.asarray(m, dtype=np.uint8) >= 128).astype(np.uint8)[..., None]

    return img, m


def load_arrays(pairs):
    images, masks = [], []
    for i, (ip, mp) in enumerate(pairs):
        img, m = load_pair(ip, mp)
        images.append(img)
        masks.append(m)
        if (i + 1) % 500 == 0:
            print(f"  loaded {i + 1}/{len(pairs)}")
    return np.stack(images), np.stack(masks)


def augment(img, mask):
    img = tf.cast(img, tf.float32) / 255.0
    mask = tf.cast(mask, tf.float32)
    x = tf.concat([img, mask], axis=-1)   # image + mask ekshathe transform

    # ---- geometric (image & mask e same transform) ----
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, k=tf.random.uniform([], 0, 4, dtype=tf.int32))

    # random zoom-in
    scale = tf.random.uniform([], 0.75, 1.0)
    oy = tf.random.uniform([], 0.0, 1.0 - scale)
    ox = tf.random.uniform([], 0.0, 1.0 - scale)
    box = tf.reshape(tf.stack([oy, ox, oy + scale, ox + scale]), (1, 4))
    x = tf.image.crop_and_resize(x[None], box, [0], IMAGE_SIZE)[0]

    img, mask = x[..., :3], x[..., 3:]
    mask = tf.cast(mask > 0.5, tf.float32)

    # ---- colour (shudhu image e) ----
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    img = tf.image.random_hue(img, 0.03)
    img = tf.clip_by_value(img, 0.0, 1.0)

    img.set_shape((*IMAGE_SIZE, 3))
    mask.set_shape((*IMAGE_SIZE, 1))
    return img, mask


def plain(img, mask):
    return tf.cast(img, tf.float32) / 255.0, tf.cast(mask, tf.float32)


def make_dataset(images, masks, training):
    ds = tf.data.Dataset.from_tensor_slices((images, masks))
    if training:
        ds = ds.shuffle(len(images), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(plain, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ---------------- Model: U-Net + pretrained MobileNetV2 encoder ----------------

def conv_bn_relu(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.ReLU()(x)


def up_block(x, skip, filters):
    x = tf.keras.layers.UpSampling2D(interpolation="bilinear")(x)
    x = tf.keras.layers.Concatenate()([x, skip])
    x = conv_bn_relu(x, filters)
    return conv_bn_relu(x, filters)


def build_unet(pretrained=True):
    # Model input [0, 1] (app/predict code er sathe same)
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    # [0,1] -> [-1,1] (MobileNetV2 er expected range)
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )

    skip_names = [
        "block_1_expand_relu",    # 1/2
        "block_3_expand_relu",    # 1/4
        "block_6_expand_relu",    # 1/8
        "block_13_expand_relu",   # 1/16
    ]
    outs = [base.get_layer(n).output for n in skip_names]
    outs.append(base.get_layer("block_16_project").output)   # 1/32

    encoder = tf.keras.Model(base.input, outs, name="encoder")

    s1, s2, s3, s4, x = encoder(x)

    x = up_block(x, s4, 256)
    x = up_block(x, s3, 128)
    x = up_block(x, s2, 64)
    x = up_block(x, s1, 32)

    x = tf.keras.layers.UpSampling2D(interpolation="bilinear")(x)   # full res
    x = conv_bn_relu(x, 16)
    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="SkinSense_UNet_MNV2")
    return model, encoder


# ---------------- Loss and metrics (per-sample) ----------------

def dice_bce_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)

    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    )
    dice = (2.0 * inter + 1.0) / (union + 1.0)

    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(y_true, y_pred),
        axis=[1, 2],
    )
    return (1.0 - dice) + bce


def dice_coefficient(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)

    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    )
    return (2.0 * inter + 1e-6) / (union + 1e-6)


def iou_score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)

    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        + tf.reduce_sum(y_pred, axis=[1, 2, 3])
        - inter
    )
    return (inter + 1e-6) / (union + 1e-6)


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=dice_bce_loss,
        metrics=[dice_coefficient, iou_score],
    )


def safe_save_model(model, keras_path):
    """Try .keras first; if h5py breaks, fall back to legacy .h5."""
    keras_path = Path(keras_path)
    try:
        model.save(keras_path)
        print("Saved:", keras_path)
        return keras_path
    except Exception as error:
        print(f"[WARN] .keras save failed: {error}")

    h5_path = keras_path.with_suffix(".h5")
    try:
        model.save(h5_path)
        print("Saved fallback:", h5_path)
        return h5_path
    except Exception as error:
        print(f"[WARN] .h5 save also failed: {error}")
        print("Weights file is still safe:", BEST_WEIGHTS_PATH)
        return None


def find_best_threshold(model, val_ds):
    probs = model.predict(val_ds, verbose=0)[..., 0]
    truth = np.concatenate([m.numpy() for _, m in val_ds])[..., 0]

    best_t, best_d, table = 0.5, 0.0, {}
    for t in np.arange(0.2, 0.81, 0.05):
        pred = probs >= t
        inter = (pred * truth).sum(axis=(1, 2))
        union = pred.sum(axis=(1, 2)) + truth.sum(axis=(1, 2))
        d = float(np.mean((2 * inter + 1e-6) / (union + 1e-6)))
        table[round(float(t), 2)] = d
        if d > best_d:
            best_t, best_d = float(t), d

    return round(best_t, 2), best_d, table


# ---------------- Training ----------------

def main():
    print("Checking split CSV...")

    image_dir = select_folder("Select ISIC Task 1 input images folder")
    mask_dir = select_folder("Select ISIC Task 1 ground-truth masks folder")

    pairs = load_pairs(image_dir, mask_dir)

    print("\n--- Dataset Split ---")
    for name in ("train", "validation", "test"):
        print(f"{name.capitalize()}: {len(pairs[name])}")

    print("\nTest data will not be used for training or model selection.")

    print("\nLoading train/val into RAM...")
    x_tr, y_tr = load_arrays(pairs["train"])
    x_va, y_va = load_arrays(pairs["validation"])
    print("Train:", x_tr.shape, "Val:", x_va.shape)

    train_ds = make_dataset(x_tr, y_tr, training=True)
    val_ds = make_dataset(x_va, y_va, training=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    resumed = RESUME and BEST_WEIGHTS_PATH.is_file()

    # Resume korle imagenet weights download lagbe na
    model, encoder = build_unet(pretrained=not resumed)

    if resumed:
        print("\nResuming from:", BEST_WEIGHTS_PATH)
        model.load_weights(str(BEST_WEIGHTS_PATH))
    else:
        # ---- Phase 1: encoder frozen, decoder train ----
        print("\n=== Phase 1: frozen encoder ===")
        encoder.trainable = False
        compile_model(model, 1e-3)
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS_FROZEN,
            verbose=1,
        )
        model.save_weights(str(PHASE1_WEIGHTS_PATH))
        print("Phase 1 weights saved.")

    # ---- Phase 2: fine-tune everything ----
    print("\n=== Phase 2: fine-tuning ===")
    encoder.trainable = True
    compile_model(model, 5e-5 if resumed else 1e-4)

    checkpoint_kwargs = {}
    if resumed:
        checkpoint_kwargs["initial_value_threshold"] = RESUME_BEST_DICE

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_WEIGHTS_PATH),
            save_weights_only=True,
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            verbose=1,
            **checkpoint_kwargs,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(LAST_WEIGHTS_PATH),      # protita epoch er sheshe
            save_weights_only=True,
            save_best_only=False,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient",
            mode="max",
            patience=PATIENCE,
            restore_best_weights=False,   # best weights file e already ache
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_dice_coefficient",
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(OUTPUT_DIR / "mnv2_training_history.csv"),
            append=resumed,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        callbacks=callbacks,
        verbose=1,
    )

    # Best weights load kore evaluate + full model save
    model.load_weights(str(BEST_WEIGHTS_PATH))
    best_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
    saved_best = safe_save_model(model, BEST_MODEL_PATH)

    best_t, best_d, table = find_best_threshold(model, val_ds)

    report = {
        "dataset": "ISIC 2018 Task 1",
        "train_images": len(pairs["train"]),
        "validation_images": len(pairs["validation"]),
        "test_images_reserved": len(pairs["test"]),
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "resumed": bool(resumed),
        "epochs_this_run": len(history.history["loss"]),
        "best_validation_dice": float(best_metrics["dice_coefficient"]),
        "best_validation_iou": float(best_metrics["iou_score"]),
        "best_validation_loss": float(best_metrics["loss"]),
        "best_threshold": best_t,
        "dice_at_best_threshold": best_d,
        "threshold_table": table,
        "saved_model": str(saved_best),
        "test_used_for_training": False,
    }

    with (OUTPUT_DIR / "mnv2_training_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n--- Training Completed ---")
    print(json.dumps(report, indent=4))
    print("\nBest weights:", BEST_WEIGHTS_PATH)
    print("Best model:", saved_best)


if __name__ == "__main__":
    main()