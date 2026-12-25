from google import genai
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Crop Guardian 2.0",
    page_icon="🌿",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

# ---------------- PREMIUM DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at top left, #214c35 0%, transparent 45%),
        linear-gradient(135deg, #071b13, #102b1d 55%, #071810);
    color: #f0f7ef;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    color: #f0f7ef !important;
}

.hero {
    padding: 35px;
    border: 1px solid #426d50;
    border-radius: 24px;
    background: linear-gradient(120deg, #183e2a, #10291c);
    margin-bottom: 25px;
    box-shadow: 0 12px 35px #00000040;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #d8f5d2;
}

.hero-subtitle {
    font-size: 16px;
    color: #b6d6b8;
}

.panel {
    background: #153323;
    border: 1px solid #355d42;
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 18px;
}

.result-title {
    color: #b8f5a9;
    font-size: 27px;
    font-weight: 800;
}

.metric {
    background: #1d432d;
    border: 1px solid #497654;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
}

.metric-value {
    font-size: 32px;
    font-weight: 800;
    color: #b7f5a7;
}

.metric-label {
    color: #c0d9c2;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #64b85c, #a0d977);
    color: #092012;
    border: none;
    border-radius: 12px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #b5ef91;
    color: #092012;
}

[data-testid="stFileUploader"] {
    background: #173b28;
    border: 1px dashed #8bc77e;
    border-radius: 18px;
    padding: 20px;
}

.stProgress > div > div > div > div {
    background-color: #8bd878;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_ai_model():

    model = tf.keras.models.load_model(
        PROJECT_DIR / "best_model.keras"
    )

    with open(PROJECT_DIR / "class_names.json") as f:
        classes = json.load(f)

    return model, classes


# ---------------- GRAD-CAM ----------------

def generate_gradcam(model, image_array, predicted_class):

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

        feature_maps = base_model(
            image_array,
            training=False
        )

        tape.watch(feature_maps)

        x = pool_layer(feature_maps)
        x = dropout_layer(x, training=False)
        output = classifier_layer(x)

        score = output[:, predicted_class]

    gradients = tape.gradient(score, feature_maps)

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    return heatmap


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="hero-title">🌿 AI Crop Guardian 2.0</div>
    <div class="hero-subtitle">
        Smart Agriculture • Artificial Intelligence • Plant Health
    </div>
    <br>
    <p>
        Protect your crops with intelligent plant disease detection
        and explainable artificial intelligence.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------

try:
    model, class_names = load_ai_model()
    detected_disease = None
except Exception as e:
    st.error(f"Assistant error: {type(e).__name__}: {e}")
# ---------------- UPLOAD ----------------

st.markdown("## 🔬 Plant Disease Scanner")

st.markdown("""
<div class="panel">
    <h3>Upload your leaf photograph</h3>
    <p>Choose a clear JPG or PNG image of a plant leaf.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- PREDICTION ----------------

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_batch = np.expand_dims(
        image_array,
        axis=0
    )

    with st.spinner("AI is examining your leaf..."):

        predictions = model.predict(
            image_batch,
            verbose=0
        )[0]

        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class]) * 100

        heatmap = generate_gradcam(
            model,
            image_batch,
            predicted_class
        )

    disease = (
        class_names[predicted_class]
        .replace("___", " - ")
        .replace("_", " ")
    )
    detected_disease = disease

    st.markdown("---")
    st.markdown("## 🌱 Diagnosis Results")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(image, caption="Uploaded leaf photograph",
                 use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="panel">
            <p style="color:#b6d6b8;">AI PREDICTION</p>
            <div class="result-title">{disease}</div>
            <br>
            <div class="metric">
                <div class="metric-value">{confidence:.2f}%</div>
                <div class="metric-label">Model confidence</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence / 100)

    # TOP PREDICTIONS

    st.markdown("### 📊 Top 3 Predictions")

    top_indices = np.argsort(predictions)[-3:][::-1]

    for index in top_indices:
        name = (
            class_names[index]
            .replace("___", " - ")
            .replace("_", " ")
        )

        score = float(predictions[index])

        st.write(f"**{name}** — {score * 100:.2f}%")
        st.progress(score)

    # GRAD CAM

    st.markdown("---")
    st.markdown("## 🔍 Explainable AI — Grad-CAM")

    st.markdown("""
    <div class="panel">
        The heatmap highlights image regions that influenced
        the model's prediction. It is an explanation aid,
        not proof of disease location.
    </div>
    """, unsafe_allow_html=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Leaf")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )
    axes[1].set_title("AI Attention Heatmap")
    axes[1].axis("off")

    fig.patch.set_facecolor("#153323")

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "AI predictions are screening results. "
        "Consult an agricultural expert before treatment."
    )

else:

    st.markdown("""
    <div class="panel">
        <h3>🌾 Ready to protect your crops?</h3>
        <p>
            Upload a plant leaf photograph above to begin
            your AI-powered disease analysis.
        </p>
        <p>
            ✓ 38 crop and disease categories<br>
            ✓ Deep learning detection<br>
            ✓ Confidence scores<br>
            ✓ Grad-CAM explainability
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#a8c9ad; padding:20px;">
    🌿 <b>AI Crop Guardian 2.0</b><br>
    Intelligent Agriculture for a Healthier Future
</div>
""", unsafe_allow_html=True)

# ==================================================
# AI AGRICULTURAL ASSISTANT - GOOGLE GEMINI
# AI CROP GUARDIAN 2.0
# ==================================================

st.markdown("---")

st.markdown("""
<div class="hero">
    <div class="hero-title">
        🤖 AI Agricultural Assistant
    </div>
    <div class="hero-subtitle">
        Your intelligent farming companion
    </div>
</div>
""", unsafe_allow_html=True)

st.write(
    "Get help with plant diseases, crop treatment, "
    "prevention and farming practices."
)

# Language selection
language = st.selectbox(
    "Choose your language / زبان منتخب کریں",
    ["English", "اردو"],
    key="gemini_language"
)

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Clear conversation
if st.button("🗑️ Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

# Chat input
question = st.chat_input(
    "Ask your farming question..."
    if language == "English"
    else "اپنا زرعی سوال پوچھیں..."
)

if question:

    # Show farmer's question
    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    try:
        # Read Gemini API key securely
        api_key = st.secrets["GEMINI_API_KEY"]

        # Connect to Google Gemini
        client = genai.Client(api_key=api_key)

        # Get current detected disease, if available
        disease_context = globals().get(
            "detected_disease",
            None
        )

        if not disease_context:
            disease_context = (
                "No plant disease has been detected yet."
            )

        # Prepare conversation history
        conversation = ""

        # Send recent messages to keep the prompt manageable
        for message in st.session_state.chat_history[-12:]:
            role = (
                "Farmer"
                if message["role"] == "user"
                else "Assistant"
            )

            conversation += (
                f"\n{role}: {message['content']}\n"
            )

        # Instructions for Gemini
        prompt = f"""
You are AI Crop Guardian 2.0, a helpful agricultural assistant.

YOUR RESPONSIBILITIES:
1. Explain plant diseases and their symptoms.
2. Suggest safe disease prevention methods.
3. Explain organic and conventional treatment options.
4. Help with crop care and irrigation.
5. Provide general soil and fertilizer guidance.
6. Help farmers understand agricultural problems.

CURRENT DETECTED DISEASE:
{disease_context}

IMPORTANT RULES:
- Reply in {"Urdu" if language == "اردو" else "English"}.
- Use simple language that farmers can understand.
- Give practical advice in clear steps.
- Use headings and bullet points when helpful.
- Never pretend an uncertain diagnosis is confirmed.
- Never invent pesticide doses or chemical instructions.
- Advise farmers to follow product labels and local
  agricultural expert guidance before using chemicals.
- Explain that AI advice does not replace an agricultural expert.

CONVERSATION:
{conversation}

Answer the farmer's latest question.
"""

        # Generate response
        with st.chat_message("assistant"):

            with st.spinner(
                "🌱 Gemini is preparing agricultural advice..."
            ):

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                answer = response.text

                if not answer:
                    answer = (
                        "Sorry, I could not generate an answer. "
                        "Please try again."
                    )

            st.markdown(answer)

        # Save response
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:

        st.error(
            f"Gemini Assistant Error: {type(e).__name__}: {e}"
        )

