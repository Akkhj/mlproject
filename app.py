import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


APP_TITLE = "Mango Leaf Disease Detector"
MODEL_PATH = "mango_leaf_model.keras"
CLASSES_PATH = "classes.json"


@st.cache_resource(show_spinner=False)
def load_resources():
    # Some Keras model files saved with a different Keras/TensorFlow version may fail to deserialize.
    # `compile=False` avoids loading optimizer/loss objects and reduces incompatibility issues.
    model = load_model(MODEL_PATH, compile=False)
    classes_path = Path(CLASSES_PATH)
    class_map = json.loads(classes_path.read_text(encoding="utf-8"))


    # classes.json format (example): {"Anthracnose": 0, "Bacterial_Canker": 1, ...}
    # We need labels ordered by index.
    ordered = [None] * len(class_map)
    for label, idx in class_map.items():
        ordered[int(idx)] = label

    if any(x is None for x in ordered):
        raise ValueError("classes.json has gaps or inconsistent indices")

    return model, ordered


def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_topk(model, ordered_labels, image: Image.Image, k: int = 3):
    x = preprocess(image)
    preds = model.predict(x, verbose=0)[0]

    top_idx = np.argsort(preds)[::-1][:k]
    results = [(ordered_labels[i], float(preds[i])) for i in top_idx]
    return results


def main():
    st.set_page_config(page_title=APP_TITLE, layout="centered")
    st.title(APP_TITLE)
    st.caption("Upload a mango leaf image to predict the disease class.")

    model, ordered_labels = load_resources()

    uploaded = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if not uploaded:
        return

    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_column_width=True)

    with st.spinner("Predicting..."):
        top3 = predict_topk(model, ordered_labels, image, k=3)

    st.subheader("Top predictions")
    for label, prob in top3:
        st.write(f"**{label}** : {prob:.4f}")


if __name__ == "__main__":
    main()

