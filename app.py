import streamlit as st
import pickle
import numpy as np
from PIL import Image
import cv2

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Image Classification App",
    layout="centered"
)

# ------------------ LOAD MODEL -------------------
with open("image_model.pkl", "rb") as f:
    model = pickle.load(f)

# ------------------ TITLE ------------------------
st.title("Image Classification System")

# ------------------ MODEL SCOPE ------------------
st.info(
    "This image classification model is trained to recognize **ONLY** the following categories:\n\n"
    "• Shoes\n"
    "• Battery\n"
    "• Plastic\n\n"
    "⚠️ Uploading images outside these categories may result in incorrect predictions."
)

# ------------------ FILE UPLOAD ------------------
uploaded_file = st.file_uploader(
    " Upload an image (JPG / PNG)",
    type=["jpg", "jpeg", "png"]
)

# ------------------ PREDICTION -------------------
if uploaded_file is not None:
    # Load image using PIL
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded Image", width=350)

    # Preprocess image (must match training)
    img = np.array(image)
    img = cv2.resize(img, (64, 64))
    img_flat = img.reshape(1, -1)

    # Predict (categorical output)
    predicted_class = model.predict(img_flat)[0]

    # Display result
    st.subheader("Prediction Result")
    st.success(f"Predicted Class: **{predicted_class.upper()}**")

