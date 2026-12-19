"""Streamlit web app: classify a photo as a cat or a dog.

Run locally with:  streamlit run app.py
"""
import json
from pathlib import Path

import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"
CONFIG_PATH = ARTIFACTS_DIR / "preprocessing_config.json"
LOW_CONFIDENCE = 0.75   # below this the app warns the user


@st.cache_resource
def load_artifacts():
    """Load the model and preprocessing settings once per server."""
    config = json.loads(CONFIG_PATH.read_text())
    model = keras.models.load_model(MODEL_PATH)
    return model, config


def preprocess(image, image_size):
    """Same steps as load_image() in the notebook."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)[np.newaxis, ...]


def predict(model, config, image):
    """Return a dictionary {class name: probability}."""
    batch = preprocess(image, config["image_size"])
    dog_probability = float(model.predict(batch, verbose=0)[0][0])
    cat_name, dog_name = config["class_names"]
    return {cat_name: 1 - dog_probability, dog_name: dog_probability}


def show_result(probabilities):
    label = max(probabilities, key=probabilities.get)
    confidence = probabilities[label]
    icon = "🐱" if label == "Cat" else "🐶"
    st.subheader(f"{icon} Prediction: {label}")
    st.metric("Confidence", f"{confidence:.1%}")
    for class_name, probability in probabilities.items():
        st.progress(probability, text=f"{class_name}: {probability:.1%}")
    if confidence < LOW_CONFIDENCE:
        st.warning("The model is not sure. Try a clearer photo with one animal.")


def main():
    st.set_page_config(page_title="Cat or Dog?", page_icon="🐾")
    st.title("🐾 Cat or Dog Classifier")
    st.write("Upload a photo or take one with your camera.")

    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        st.error("Model files are missing. Put the notebook output in the `artifacts/` folder.")
        st.stop()
    model, config = load_artifacts()

    upload_tab, camera_tab = st.tabs(["Upload", "Camera"])
    with upload_tab:
        uploaded_file = st.file_uploader("Image file", type=["jpg", "jpeg", "png", "webp"])
    with camera_tab:
        use_camera = st.toggle("Turn on camera")
        camera_file = st.camera_input("Take a photo") if use_camera else None

    source = camera_file or uploaded_file
    if source is not None:
        try:
            image = ImageOps.exif_transpose(Image.open(source))
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error("This file could not be read as an image.")
            st.stop()
        image_column, result_column = st.columns(2)
        image_column.image(image, caption="Your image", width="stretch")
        with result_column, st.spinner("Classifying..."):
            show_result(predict(model, config, image))

    st.caption("The model only knows cats and dogs: any other picture is still labelled as one of them.")


if __name__ == "__main__":
    main()
