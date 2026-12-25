
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path

from PIL import Image

st.set_page_config(
    page_title="AI Crop Guardian 2.0",
    page_icon="🌿",
    layout="wide"
)

PROJECT_DIR = str(Path(__file__).resolve().parent)

@st.cache_resource
def load_ai_model():
    model = tf.keras.models.load_model(
        f"{PROJECT_DIR}/models/best_model.keras"
    )

    with open(f"{PROJECT_DIR}/models/class_names.json") as f:
        classes = json.load(f)

    return model, classes

model, class_names = load_ai_model()

st.title("🌿 AI Crop Guardian 2.0")
st.subheader("Intelligent Plant Disease Detection")

st.write(
    "Upload a leaf image to identify possible crop diseases "
    "using Artificial Intelligence."
)

uploaded_file = st.file_uploader(
    "Upload a leaf photograph",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_batch = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_batch, verbose=0)

    predicted_class = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_class]) * 100

    st.image(image, caption="Uploaded leaf image", width=350)

    st.success(
        f"Prediction: {class_names[predicted_class].replace('___', ' - ').replace('_', ' ')}"
    )

    st.metric("Prediction confidence", f"{confidence:.2f}%")

    # Grad-CAM
    base_model = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    pool_layer = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)
    )

    dropout_layer = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dropout)
    )

    classifier_layer = model.layers[-1]

    with tf.GradientTape() as tape:
        feature_maps = base_model(image_batch, training=False)
        tape.watch(feature_maps)

        x = pool_layer(feature_maps)
        x = dropout_layer(x, training=False)
        output = classifier_layer(x)

        score = output[:, predicted_class]

    gradients = tape.gradient(score, feature_maps)

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    st.subheader("🔍 Grad-CAM Explainability")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title("Disease Heatmap")
    axes[1].axis("off")

    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "AI Crop Guardian 2.0 | AI-assisted crop disease screening. "
    "Confirm important diagnoses with an agricultural expert."
)
