
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "data" / "splits" / "lesion_level_split.csv"
MODEL_PATH = ROOT / "models" / "skinsense_best.keras"
OUTPUT_DIR = ROOT / "ai_models" / "evaluation" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8

CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# --------------------------------------------------
# Load data and model
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

df = pd.read_csv(CSV_PATH)

df.columns = df.columns.str.strip().str.lower()

required_columns = {"path", "folder_class", "split"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV needs columns {required_columns}. "
        f"Found: {df.columns.tolist()}"
    )

df["folder_class"] = df["folder_class"].astype(str).str.upper()
df["split"] = df["split"].astype(str).str.lower()

test_df = df[df["split"].isin(["test", "testing"])].copy()

if test_df.empty:
    raise ValueError("No test images found in split CSV.")

def resolve_path(row):
    raw = str(row["path"]).strip()
    path = Path(raw)

    if path.is_file():
        return str(path.resolve())

    path = ROOT / raw
    if path.is_file():
        return str(path.resolve())

    filename = Path(raw.replace("\\", "/")).name
    folder = ROOT / "Small HAM" / row["folder_class"]

    candidate = folder / filename
    if candidate.is_file():
        return str(candidate.resolve())

    raise FileNotFoundError(f"Image not found: {raw}")

test_df["resolved_path"] = test_df.apply(resolve_path, axis=1)

test_df = test_df[
    test_df["folder_class"].isin(CLASS_NAMES)
].reset_index(drop=True)

test_df["true_index"] = test_df["folder_class"].map(CLASS_TO_INDEX)

model = tf.keras.models.load_model(MODEL_PATH)

# --------------------------------------------------
# Prepare test images
# --------------------------------------------------

def load_image(path):
    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        antialias=True
    )

    return tf.cast(image, tf.float32)

paths = test_df["resolved_path"].tolist()

dataset = tf.data.Dataset.from_tensor_slices(paths)
dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# --------------------------------------------------
# Predict
# --------------------------------------------------

probabilities = model.predict(dataset, verbose=1)

predicted_indices = np.argmax(probabilities, axis=1)

test_df["predicted_class"] = [
    CLASS_NAMES[index] for index in predicted_indices
]

test_df["confidence_percent"] = (
    np.max(probabilities, axis=1) * 100
).round(2)

test_df["correct"] = (
    test_df["folder_class"] == test_df["predicted_class"]
)

# --------------------------------------------------
# Save incorrect predictions
# --------------------------------------------------

errors = test_df[~test_df["correct"]].copy()

output_csv = OUTPUT_DIR / "misclassified_images.csv"
errors.to_csv(output_csv, index=False)

print("\n" + "=" * 60)
print("SKINSENSE AI - ERROR ANALYSIS")
print("=" * 60)

print(f"Total test images: {len(test_df)}")
print(f"Correct predictions: {int(test_df['correct'].sum())}")
print(f"Incorrect predictions: {len(errors)}")
print(f"Error rate: {len(errors) / len(test_df) * 100:.2f}%")

print("\nMost common confusion pairs:")

if len(errors):
    pairs = (
        errors.groupby(["folder_class", "predicted_class"])
        .size()
        .sort_values(ascending=False)
    )

    print(pairs.head(15).to_string())

print("\nIncorrect prediction examples:")

if len(errors):
    print(
        errors[
            [
                "path",
                "folder_class",
                "predicted_class",
                "confidence_percent",
            ]
        ].head(20).to_string(index=False)
    )
else:
    print("No incorrect predictions found.")

print("\nSaved:", output_csv)
