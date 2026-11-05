
import numpy as np
from PIL import Image

from ai_models.segmentation.config import (
    IMAGE_SIZE,
    IMAGE_NORMALIZATION,
)


def preprocess_image(image_path):
    """
    Load and preprocess an image for U-Net prediction.

    Returns:
        original_image: Original RGB image.
        input_array: Preprocessed image with batch dimension.
    """

    original_image = Image.open(image_path).convert("RGB")

    resized_image = original_image.resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = image_array / IMAGE_NORMALIZATION

    input_array = np.expand_dims(image_array, axis=0)

    return original_image, input_array
