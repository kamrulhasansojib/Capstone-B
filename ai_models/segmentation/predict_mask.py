
import argparse
import numpy as np
import tensorflow as tf

from PIL import Image

from ai_models.segmentation.config import (
    SEGMENTATION_MODEL_PATH,
    MASK_THRESHOLD,
    OUTPUT_DIR,
)

from ai_models.segmentation.image_preprocessing import (
    preprocess_image,
)


def load_segmentation_model():
    """Load the trained U-Net model."""

    if not SEGMENTATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Segmentation model not found: {SEGMENTATION_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        SEGMENTATION_MODEL_PATH,
        compile=False
    )

    print("U-Net model loaded successfully.")

    return model


def generate_mask(model, input_array):
    """Generate lesion probability and binary mask."""

    prediction = model.predict(
        input_array,
        verbose=0
    )

    probability_map = prediction[0, :, :, 0]

    binary_mask = (
        probability_map >= MASK_THRESHOLD
    ).astype(np.uint8)

    return probability_map, binary_mask


def resize_mask(mask, original_size):
    """Resize binary mask using nearest-neighbor interpolation."""

    mask_image = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    mask_image = mask_image.resize(
        original_size,
        Image.Resampling.NEAREST
    )

    return np.asarray(mask_image)


def create_overlay(original_image, mask):
    """Overlay predicted lesion mask on original image."""

    original = np.asarray(
        original_image,
        dtype=np.float32
    )

    overlay = original.copy()

    lesion_pixels = mask > 0

    # Red overlay for predicted lesion region
    red_color = np.array([255, 0, 0], dtype=np.float32)

    alpha = 0.4

    overlay[lesion_pixels] = (
        (1 - alpha) * original[lesion_pixels]
        + alpha * red_color
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay)


def predict(image_path):
    """Complete U-Net segmentation pipeline."""

    print("\nLoading image...")

    original_image, input_array = preprocess_image(
        image_path
    )

    print("Image preprocessing completed.")

    model = load_segmentation_model()

    print("Generating lesion mask...")

    probability_map, binary_mask = generate_mask(
        model,
        input_array
    )

    # Resize mask to original image dimensions
    original_mask = resize_mask(
        binary_mask,
        original_image.size
    )

    # Resize probability map for visualization
    probability_image = Image.fromarray(
        np.clip(probability_map * 255, 0, 255).astype(
            np.uint8
        )
    )

    probability_image = probability_image.resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )

    # Create overlay
    overlay_image = create_overlay(
        original_image,
        original_mask
    )

    # Output filenames
    image_name = image_path.stem

    original_path = OUTPUT_DIR / f"{image_name}_original.png"
    mask_path = OUTPUT_DIR / f"{image_name}_mask.png"
    overlay_path = OUTPUT_DIR / f"{image_name}_overlay.png"
    probability_path = OUTPUT_DIR / f"{image_name}_probability.png"

    # Save outputs
    original_image.save(original_path)

    Image.fromarray(original_mask).save(mask_path)

    overlay_image.save(overlay_path)

    probability_image.save(probability_path)

    # Statistics
    lesion_pixels = np.count_nonzero(original_mask)
    total_pixels = original_mask.size

    lesion_percentage = (
        lesion_pixels / total_pixels
    ) * 100

    print("\nSEGMENTATION COMPLETED")
    print("-" * 40)

    print(f"Original image: {original_path}")
    print(f"Binary mask: {mask_path}")
    print(f"Overlay: {overlay_path}")
    print(f"Probability map: {probability_path}")

    print(f"\nLesion pixels: {lesion_pixels}")
    print(f"Total pixels: {total_pixels}")
    print(f"Lesion area: {lesion_percentage:.2f}%")

    return {
        "original": original_path,
        "mask": mask_path,
        "overlay": overlay_path,
        "probability": probability_path,
        "lesion_percentage": lesion_percentage,
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SkinSense AI - U-Net Segmentation"
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path of the input skin image"
    )

    args = parser.parse_args()

    image_path = __import__("pathlib").Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    predict(image_path)
