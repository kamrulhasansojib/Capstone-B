from pathlib import Path
import base64
import hashlib
import json
from io import BytesIO

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from scipy import ndimage


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
SEG_DIR = MODEL_DIR / "segmentation"

# New B3 v2 model and bias file; old model is fallback.
NEW_CLASSIFIER_PATH = ROOT / "outputs_b3_v2" / "b3_v2_best.keras"
NEW_BIAS_PATH = ROOT / "outputs_b3_v2" / "bias.json"
OLD_CLASSIFIER_PATH = MODEL_DIR / "skinsense_efficientnetb3_balanced_best.keras"

# New MobileNetV2 U-Net; old tiny U-Net is fallback.
NEW_SEGMENTATION_PATH = SEG_DIR / "isic_unet_mnv2_best.keras"
OLD_SEGMENTATION_PATH = SEG_DIR / "isic_unet_split_best.keras"
THRESHOLD_REPORT_PATH = SEG_DIR / "threshold_report.json"

CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

CLASS_DESCRIPTIONS = {
    "AKIEC": "Actinic Keratoses",
    "BCC": "Basal Cell Carcinoma",
    "BKL": "Benign Keratosis-like Lesions",
    "DF": "Dermatofibroma",
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevi",
    "VASC": "Vascular Lesions",
}

CLASSIFICATION_SIZE = (300, 300)
USE_TTA = True
USE_SEGMENTATION_TTA = True

# Mask max side (boro image e slow hoy na)
MAX_MASK_SIDE = 1024

# Segmentation post-processing (image size er sathe scale kore).
USE_MORPHOLOGICAL_CLOSING = True
CLOSING_FRACTION = 0.01        # closing radius = 1% of min(H, W)
FILL_HOLES = True
MIN_COMPONENT_RATIO = 0.005    # image area er 0.5% er chhoto blob remove
KEEP_LARGEST_COMPONENT = False


def load_default_threshold(default=0.5):
    """threshold_report.json theke best threshold, slider step e round kore."""
    if THRESHOLD_REPORT_PATH.is_file():
        try:
            with THRESHOLD_REPORT_PATH.open("r", encoding="utf-8") as file:
                value = float(json.load(file)["best_threshold"])
            return float(np.clip(round(round(value / 0.05) * 0.05, 2), 0.1, 0.9))
        except Exception:
            pass
    return default


DEFAULT_THRESHOLD = load_default_threshold()


# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SkinSense AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================
# 3. HTML RENDER HELPERS
# =====================================================

def _collapse(content):
    """Flatten multiline HTML so Streamlit doesn't show it as code."""
    return " ".join(
        line.strip()
        for line in content.splitlines()
        if line.strip()
    )


def render_html(content):
    st.markdown(_collapse(content), unsafe_allow_html=True)


# =====================================================
# 4. CUSTOM CSS
# =====================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #080f1c; color: #e5edf7; }
.block-container { max-width: 1450px; padding-top: 1.5rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }

.hero {
    background: linear-gradient(120deg, #102c3b, #123e46, #102b39);
    border: 1px solid #24535b;
    border-radius: 22px;
    padding: 32px;
    margin-bottom: 25px;
}
.hero-tag { color: #50e3bd; font-size: 12px; font-weight: 800; letter-spacing: 2px; }
.hero h1 { color: #f0fdfa; font-size: 38px; font-weight: 800; margin: 10px 0; }
.hero p { color: #a8c5cb; font-size: 15px; margin-bottom: 0; }

.section-title { color: #e6f5f2; font-size: 21px; font-weight: 700; margin: 25px 0 15px; }

.panel {
    background: #111d2d;
    border: 1px solid #26384c;
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 18px;
    min-height: 180px;
}
.panel-label { color: #9db3c9; font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; }

.prediction {
    background: linear-gradient(135deg, #103d3a, #123c4c);
    border: 1px solid #236d62;
    border-radius: 17px;
    padding: 26px;
    margin-bottom: 18px;
}
.prediction small { color: #8be5ca; font-weight: 700; letter-spacing: 1px; }
.prediction h2 { color: #ffffff; font-size: 36px; margin: 12px 0; }
.prediction p { color: #b5d9d3; font-size: 15px; margin: 0; }

.metric-card {
    background: #111d2d;
    border: 1px solid #26384c;
    border-radius: 15px;
    padding: 22px 12px;
    text-align: center;
    min-height: 115px;
}
.metric-value { color: #55e0bc; font-size: 27px; font-weight: 800; }
.metric-label { color: #a5b7c9; font-size: 12px; margin-top: 7px; }

div[data-testid="stFileUploader"] {
    background: #111d2d;
    border: 1px dashed #39766f;
    border-radius: 15px;
    padding: 15px;
}

.stButton > button {
    background: linear-gradient(90deg, #059669, #0d9488);
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 48px;
    font-weight: 700;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #047857, #0f766e);
    color: white;
    border: none;
}

div[data-testid="stImage"] { border-radius: 13px; overflow: hidden; }

.image-result-card, .prediction-result-card {
    height: 430px;
    min-height: 430px;
    box-sizing: border-box;
    border-radius: 18px;
    overflow: hidden;
}
.image-result-card {
    background: #050b14;
    border: 1px solid #26384c;
    display: flex;
    align-items: center;
    justify-content: center;
}
.image-result-card img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}
.prediction-result-card {
    background: linear-gradient(135deg, #103d3a, #123c4c);
    border: 1px solid #168b79;
    padding: 26px;
    display: grid;
    grid-template-columns: 1.08fr 0.92fr;
    gap: 24px;
    align-items: stretch;
}
.prediction-info {
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 8px 4px 8px 2px;
}
.prediction-result-card .result-label {
    color: #70f0ce;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.prediction-result-card h2 {
    color: #fff;
    font-size: 58px;
    line-height: 1.05;
    margin: 18px 0 12px;
    font-weight: 800;
}
.prediction-result-card p {
    color: #c2e4df;
    font-size: 17px;
    margin: 0;
}
.prediction-result-card hr {
    border: 0;
    border-top: 1px solid rgba(181, 217, 211, .3);
    margin: 28px 0;
    width: 100%;
}
.prediction-result-card .score {
    color: #fff;
    font-size: 48px;
    line-height: 1.1;
    font-weight: 800;
    margin-top: 14px;
}
.model-input-panel {
    border-left: 1px solid rgba(181, 217, 211, .35);
    padding-left: 24px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.model-input-panel .result-label {
    width: 100%;
    margin-bottom: 18px;
}
.model-input-panel img {
    width: min(100%, 260px);
    height: 260px;
    object-fit: contain;
    border-radius: 14px;
    background: #07131d;
    border: 1px solid rgba(255,255,255,.22);
}
.model-input-caption {
    color: #c2e4df;
    font-size: 13px;
    margin-top: 12px;
    text-align: center;
}
.footer { text-align: center; color: #72869b; font-size: 12px; padding: 30px 0 5px; }

@media (max-width: 900px) {
    .image-result-card, .prediction-result-card { height: auto; min-height: 360px; }
    .prediction-result-card { grid-template-columns: 1fr; }
    .model-input-panel { border-left: 0; border-top: 1px solid rgba(181,217,211,.35); padding: 22px 0 0; }
    .prediction-result-card h2 { font-size: 46px; }
    .prediction-result-card .score { font-size: 40px; }
}
@media (max-width: 768px) {
    .hero { padding: 22px; }
    .hero h1 { font-size: 29px; }
}
</style>
"""

render_html(CSS)


# =====================================================
# 5. HEADER
# =====================================================

render_html("""
<div class="hero">
    <div class="hero-tag">ARTIFICIAL INTELLIGENCE · SKIN ANALYSIS</div>
    <h1>🔬 SkinSense AI</h1>
    <p>Intelligent skin lesion classification and segmentation in one unified workspace.</p>
</div>
""")

st.warning(
    "Research prototype only. Predictions are not a medical diagnosis. "
    "Consult a qualified healthcare professional."
)


# =====================================================
# 6. MODEL LOADING AND CONFIG
# =====================================================

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(str(model_path), compile=False)


@st.cache_data
def load_bias(bias_path):
    path = Path(bias_path)
    if not path.is_file():
        return np.zeros(len(CLASS_NAMES), dtype=np.float32)

    with path.open("r", encoding="utf-8") as file:
        bias_data = json.load(file)

    bias_dict = bias_data.get("bias", {})
    return np.array(
        [float(bias_dict.get(name, 0.0)) for name in CLASS_NAMES],
        dtype=np.float32,
    )


def get_classifier_config():
    """Prefer v2 model; use the previous classifier if v2 is absent."""
    if NEW_CLASSIFIER_PATH.is_file():
        bias = load_bias(str(NEW_BIAS_PATH))
        return NEW_CLASSIFIER_PATH, bias, "EfficientNetB3 v2", USE_TTA

    return (
        OLD_CLASSIFIER_PATH,
        np.zeros(len(CLASS_NAMES), dtype=np.float32),
        "EfficientNetB3 (balanced v1)",
        False,
    )


def get_segmentation_path():
    """Prefer new MobileNetV2 U-Net (.keras, then .h5); fall back to old."""
    if NEW_SEGMENTATION_PATH.is_file():
        return NEW_SEGMENTATION_PATH
    h5_path = NEW_SEGMENTATION_PATH.with_suffix(".h5")
    if h5_path.is_file():
        return h5_path
    return OLD_SEGMENTATION_PATH


# =====================================================
# 7. IMAGE PREPROCESSING
# =====================================================

def prepare_classification_image(image):
    # Match v2 training: center-crop square, then resize.
    image = ImageOps.fit(
        image.convert("RGB"),
        CLASSIFICATION_SIZE,
        method=Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def prepare_segmentation_image(image, size_hw):
    # Model input [0, 1]. size_hw = (height, width) taken from the model.
    height, width = size_hw
    image = image.convert("RGB").resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


# =====================================================
# 8. CLASSIFICATION
# =====================================================

def classify_image(image):
    model_path, bias, model_name, use_tta = get_classifier_config()

    if not model_path.is_file():
        raise FileNotFoundError(f"Classifier model not found: {model_path}")

    classifier = load_model(model_path)
    x = prepare_classification_image(image)

    if use_tta:
        views = [
            x,
            x[:, :, ::-1, :],       # horizontal flip
            x[:, ::-1, :, :],       # vertical flip
            x[:, ::-1, ::-1, :],    # both flips
        ]
        views = [np.ascontiguousarray(view) for view in views]
        probs = np.mean(
            [classifier.predict(view, verbose=0)[0] for view in views],
            axis=0,
        )
    else:
        probs = classifier.predict(x, verbose=0)[0]

    if probs.ndim != 1 or len(probs) != len(CLASS_NAMES):
        raise ValueError("Model output does not match the 7 configured classes.")

    # Apply optional class bias in log-probability space.
    logits = np.log(np.clip(probs, 1e-9, 1.0)) + bias
    logits -= logits.max()
    adjusted = np.exp(logits)
    adjusted /= adjusted.sum()

    index = int(np.argmax(adjusted))
    predicted_class = CLASS_NAMES[index]

    return {
        "class": predicted_class,
        "description": CLASS_DESCRIPTIONS[predicted_class],
        "score": float(adjusted[index]) * 100,
        "model_name": model_name,
        "tta": use_tta,
    }


# =====================================================
# 9. SEGMENTATION POST-PROCESSING
# =====================================================

def postprocess_mask(probability_array, threshold):
    """
    Size-relative cleanup:
    - close small gaps (radius scales with image size)
    - fill holes
    - remove very small components (relative to image area)
    - optionally keep the largest component (disabled by default)
    """
    mask = probability_array >= threshold
    h, w = mask.shape

    if USE_MORPHOLOGICAL_CLOSING:
        iters = max(1, int(round(min(h, w) * CLOSING_FRACTION)))

        # Pad so lesions touching the image border are not eroded.
        padded = np.pad(mask, iters, mode="constant", constant_values=False)
        padded = ndimage.binary_closing(
            padded,
            structure=ndimage.generate_binary_structure(2, 1),
            iterations=iters,
        )
        mask = padded[iters:-iters, iters:-iters]

    if FILL_HOLES:
        mask = ndimage.binary_fill_holes(mask)

    labeled, component_count = ndimage.label(mask)
    if component_count > 0:
        component_sizes = np.bincount(labeled.ravel())
        keep = component_sizes >= max(20, int(MIN_COMPONENT_RATIO * h * w))
        keep[0] = False
        mask = keep[labeled]

    if KEEP_LARGEST_COMPONENT:
        labeled, component_count = ndimage.label(mask)
        if component_count > 0:
            component_sizes = np.bincount(labeled.ravel())
            component_sizes[0] = 0
            mask = labeled == int(np.argmax(component_sizes))

    return mask.astype(np.uint8)


# =====================================================
# 10. SEGMENTATION
# =====================================================

def predict_segmentation_probability(segmenter, image):
    """Flip-TTA averaged probability map at the model's native size."""
    size_hw = tuple(segmenter.input_shape[1:3])
    x = prepare_segmentation_image(image, size_hw)

    flips = [(0, 0)]
    if USE_SEGMENTATION_TTA:
        flips = [(0, 0), (1, 0), (0, 1), (1, 1)]

    probs = []
    for flip_h, flip_v in flips:
        view = x
        if flip_h:
            view = view[:, :, ::-1, :]
        if flip_v:
            view = view[:, ::-1, :, :]

        p = segmenter.predict(np.ascontiguousarray(view), verbose=0)

        if p.ndim != 4 or p.shape[-1] != 1:
            raise ValueError(f"Unexpected segmentation output shape: {p.shape}")

        p = p[0, :, :, 0]

        # Undo the flip on the prediction.
        if flip_v:
            p = p[::-1, :]
        if flip_h:
            p = p[:, ::-1]

        probs.append(p)

    return np.mean(probs, axis=0)


def segment_image(image, threshold):
    seg_path = get_segmentation_path()

    if not seg_path.is_file():
        raise FileNotFoundError(f"Segmentation model not found: {seg_path}")

    segmenter = load_model(seg_path)
    probabilities = predict_segmentation_probability(segmenter, image)

    # Working size (boro image hole max side 1024 e namiye nei)
    width, height = image.size
    scale = min(1.0, MAX_MASK_SIDE / max(width, height))
    target_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )

    base_image = image.convert("RGB")
    if scale < 1.0:
        base_image = base_image.resize(target_size, Image.Resampling.LANCZOS)

    # Resize probability map BEFORE thresholding.
    probability_image = Image.fromarray(probabilities.astype(np.float32))
    probability_image = probability_image.resize(
        target_size,
        Image.Resampling.BILINEAR,
    )
    probability_array = np.asarray(probability_image, dtype=np.float32)
    probability_array = np.clip(probability_array, 0.0, 1.0)

    # Raw U-Net prediction
    raw_mask = (probability_array >= threshold).astype(np.uint8)

    # Post-processed prediction
    processed_mask = postprocess_mask(probability_array, threshold)

    raw_mask_image = Image.fromarray((raw_mask * 255).astype(np.uint8))
    mask_image = Image.fromarray((processed_mask * 255).astype(np.uint8))

    # Overlay processed mask on image
    original_array = np.asarray(base_image).copy()
    mask_pixels = processed_mask > 0
    overlay = original_array.copy()

    red = np.array([255, 55, 65], dtype=np.float32)
    overlay[mask_pixels] = (
        0.60 * original_array[mask_pixels]
        + 0.40 * red
    ).astype(np.uint8)

    overlay_image = Image.fromarray(overlay)

    processed_area = float(processed_mask.mean() * 100)
    raw_area = float(raw_mask.mean() * 100)

    probability_display = Image.fromarray(
        (probability_array * 255).astype(np.uint8)
    )

    return {
        "base_image": base_image,
        "raw_mask": raw_mask_image,
        "mask": mask_image,
        "overlay": overlay_image,
        "probability": probability_display,
        "area": processed_area,
        "raw_area": raw_area,
    }


# =====================================================
# 11. IMAGE UPLOAD WORKSPACE
# =====================================================

render_html('<div class="section-title">📤 Image Analysis Workspace</div>')

upload_col, setting_col = st.columns([1.7, 1])

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload a dermoscopic skin image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG or PNG image.",
        key="skin_image_upload",
    )

with setting_col:
    st.markdown("**Segmentation Settings**")
    threshold = st.slider(
        "Mask threshold",
        min_value=0.1,
        max_value=0.9,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help=(
            "Adjust the threshold used to generate the lesion mask. "
            "Default is the best value found on the validation set."
        ),
    )


# =====================================================
# 12. HANDLE UPLOADED IMAGE
# =====================================================

if uploaded_file is None:
    # File remove hole puran result clear
    st.session_state.pop("analysis_results", None)
    st.session_state.pop("image_hash", None)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image_hash = hashlib.md5(image_bytes).hexdigest()

    if st.session_state.get("image_hash") != image_hash:
        st.session_state["image_hash"] = image_hash
        st.session_state.pop("analysis_results", None)

    # EXIF rotation fix (phone photo ulte thakle thik hobe)
    image = ImageOps.exif_transpose(
        Image.open(BytesIO(image_bytes))
    ).convert("RGB")

    preview_col, info_col = st.columns([1, 1.55], gap="medium")

    # Original upload preview (left card).
    original_buffer = BytesIO()
    image.save(original_buffer, format="PNG")
    original_base64 = base64.b64encode(original_buffer.getvalue()).decode("ascii")

    # Exact center-crop + resize used by EfficientNetB3 classification.
    model_input_image = ImageOps.fit(
        image.convert("RGB"),
        CLASSIFICATION_SIZE,
        method=Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )
    model_buffer = BytesIO()
    model_input_image.save(model_buffer, format="PNG")
    model_base64 = base64.b64encode(model_buffer.getvalue()).decode("ascii")

    with preview_col:
        render_html(f"""
        <div class="image-result-card">
            <img src="data:image/png;base64,{original_base64}" alt="Uploaded original skin image">
        </div>
        """)
        st.caption("Uploaded Original Skin Image")

    with info_col:
        current_results = st.session_state.get("analysis_results")
        current_classification = (
            current_results.get("classification") if current_results else None
        )
        current_classification_error = (
            current_results.get("classification_error") if current_results else None
        )

        if current_classification is not None:
            class_name = current_classification["class"]
            class_description = current_classification["description"]
            score_text = f'{current_classification["score"]:.2f}%'
            prediction_heading = "Predicted Class"
        elif current_classification_error:
            class_name = "Unavailable"
            class_description = "Classification could not be completed."
            score_text = "—"
            prediction_heading = "Prediction Error"
        else:
            class_name = "Ready"
            class_description = "Click Analyze Image to get the prediction."
            score_text = "—"
            prediction_heading = "Predicted Class"

        render_html(f"""
        <div class="prediction-result-card">
            <div class="prediction-info">
                <div class="result-label">{prediction_heading}</div>
                <h2>{class_name}</h2>
                <p>{class_description}</p>
                <hr>
                <div class="result-label">Confidence Score</div>
                <div class="score">{score_text}</div>
            </div>
            <div class="model-input-panel">
                <div class="result-label">Model Input (Resized)</div>
                <img src="data:image/png;base64,{model_base64}" alt="Processed model input image">
                <div class="model-input-caption">Processed Image ({CLASSIFICATION_SIZE[0]} × {CLASSIFICATION_SIZE[1]})</div>
            </div>
        </div>
        """)

    analyze = st.button(
        "🔬 Analyze Image",
        type="primary",
        use_container_width=True,
        key="analyze_button",
    )

    if analyze:
        st.session_state.pop("analysis_results", None)

        classification_result = None
        segmentation_result = None
        classification_error = None
        segmentation_error = None

        progress = st.progress(0)
        status = st.empty()

        try:
            status.info("Running EfficientNetB3 classification...")
            classification_result = classify_image(image)
        except Exception as error:
            classification_error = str(error)

        progress.progress(50)

        try:
            status.info("Running U-Net lesion segmentation...")
            segmentation_result = segment_image(image, threshold)
        except Exception as error:
            segmentation_error = str(error)

        progress.progress(100)
        status.success("Analysis process completed.")

        st.session_state["analysis_results"] = {
            "classification": classification_result,
            "segmentation": segmentation_result,
            "classification_error": classification_error,
            "segmentation_error": segmentation_error,
            "threshold": threshold,
        }

        # Prediction card ta notun result diye refresh korar jonno
        st.rerun()


# =====================================================
# 13. DISPLAY RESULTS
# =====================================================

results = (
    st.session_state.get("analysis_results")
    if uploaded_file is not None
    else None
)

if results is not None:
    st.markdown("---")
    render_html('<div class="section-title">📊 AI Analysis Results</div>')

    classification = results["classification"]
    if classification is not None:
        st.caption(
            f'Model: {classification["model_name"]}'
            f'{" + TTA" if classification["tta"] else ""}. '
            "Confidence is a model score, not calibrated diagnostic certainty."
        )
    elif results["classification_error"]:
        st.error(f'Classification failed: {results["classification_error"]}')

    # ---------------- SEGMENTATION ----------------

    st.markdown("---")
    render_html('<div class="section-title">🎯 Skin Lesion Segmentation</div>')

    segmentation = results["segmentation"]

    if segmentation is not None:
        c1, c2, c3 = st.columns(3)

        with c1:
            st.image(
                segmentation["base_image"],
                caption="Original Image",
                use_container_width=True,
            )

        with c2:
            st.image(
                segmentation["mask"],
                caption="Processed Lesion Mask",
                use_container_width=True,
            )

        with c3:
            st.image(
                segmentation["overlay"],
                caption="Lesion Overlay",
                use_container_width=True,
            )

        m1, m2, m3 = st.columns(3)

        with m1:
            render_html(f"""
            <div class="metric-card">
                <div class="metric-value">{segmentation["area"]:.2f}%</div>
                <div class="metric-label">Processed Mask Area</div>
            </div>
            """)

        with m2:
            render_html(f"""
            <div class="metric-card">
                <div class="metric-value">{segmentation["raw_area"]:.2f}%</div>
                <div class="metric-label">Original U-Net Mask Area</div>
            </div>
            """)

        with m3:
            render_html(f"""
            <div class="metric-card">
                <div class="metric-value">{results["threshold"]:.2f}</div>
                <div class="metric-label">Mask Threshold</div>
            </div>
            """)

        with st.expander("Compare Original and Processed Masks"):
            compare1, compare2 = st.columns(2)

            with compare1:
                st.image(
                    segmentation["raw_mask"],
                    caption="Original U-Net Prediction",
                    use_container_width=True,
                )

            with compare2:
                st.image(
                    segmentation["mask"],
                    caption="Post-processed Mask",
                    use_container_width=True,
                )

        with st.expander("View Segmentation Probability Map"):
            st.image(
                segmentation["probability"],
                caption="Pixel-wise Segmentation Probability",
                use_container_width=True,
            )

        st.caption(
            "Post-processing closes small gaps, fills holes and removes "
            "very small components. It cannot recover lesion pixels that "
            "the U-Net did not predict. Compare raw and processed masks."
        )

    else:
        st.error(
            f'Segmentation failed: {results["segmentation_error"]}'
        )


# =====================================================
# 14. EMPTY STATE
# =====================================================

elif uploaded_file is None:
    st.info("👆 Upload a skin image to start classification and segmentation.")


# =====================================================
# 15. FOOTER
# =====================================================

render_html("""
<div class="footer">
    SkinSense AI · Research Prototype · AI-assisted Skin Lesion Analysis
</div>
""")