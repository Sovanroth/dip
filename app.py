# app.py
import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from skimage import color
import os

from model import DnCNN
from denoise_pipeline import cnn_denoise, adaptive_selective_nlm, unsharp_mask
from utils import estimate_noise_sigma, compute_metrics

# =========================
# Streamlit Config
# =========================
st.set_page_config(page_title="DnCNN Image Denoising", layout="wide")
st.title("🧠 DnCNN Image Denoising Pipeline")

# =========================
#️# Load Model (SAFE MODE)
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DnCNN(channels=1, num_of_layers=17).to(device)

weights_path = "dncnn_gray.pth"
weights_loaded = False

if os.path.exists(weights_path):
    try:
        checkpoint = torch.load(weights_path, map_location=device)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            checkpoint = checkpoint["model"]

        new_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith("model."):
                new_k = k.replace("model.", "dncnn.")
            else:
                new_k = k
            new_state_dict[new_k] = v

        model.load_state_dict(new_state_dict, strict=False)
        model.eval()
        weights_loaded = True
        st.success("✅ Pretrained model loaded (partial compatibility).")

    except Exception as e:
        st.warning("⚠️ Pretrained weights incompatible. Using random weights.")
else:
    st.warning("⚠️ dncnn_gray.pth not found. Using random weights.")

# =========================
# File Upload
# =========================
uploaded = st.file_uploader(
    "Upload a noisy image (PNG / JPG)",
    type=["png", "jpg", "jpeg"]
)

if uploaded is not None:

    # =========================
    # Image Preparation
    # =========================
    img = np.array(Image.open(uploaded))

    if img.ndim == 3:
        img_gray = (color.rgb2gray(img) * 255).astype(np.uint8)
    else:
        img_gray = img

    # =========================
    # Noise Estimation (Input)
    # =========================
    sigma_noisy = estimate_noise_sigma(img_gray)
    st.info(f"Estimated input noise σ ≈ {sigma_noisy:.2f}")

    # =========================
    # Denoising Pipeline
    # =========================
    denoised = cnn_denoise(model, img_gray, device)
    refined, mask = adaptive_selective_nlm(denoised, img_gray, sigma_noisy)
    final = unsharp_mask(
        refined,
        radius=1.0 if sigma_noisy < 30 else 1.5,
        amount=0.7
    )

    # =========================
    # Noise Estimation per Stage
    # =========================
    sigma_cnn = estimate_noise_sigma(denoised)
    sigma_nlm = estimate_noise_sigma(refined)
    sigma_final = estimate_noise_sigma(final)

    # =========================
    # Display Images
    # =========================
    st.subheader("🖼️ Pipeline Stages")

    col1, col2, col3, col4 = st.columns(4)
    col1.image(img_gray, caption="Noisy Input", clamp=True)
    col2.image(denoised, caption="DnCNN Output", clamp=True)
    col3.image(refined, caption="Refined (Adaptive NLM)", clamp=True)
    col4.image(final, caption="Final Output (Unsharp Mask)", clamp=True)

    # =========================
    # Difference Analysis
    # =========================
    st.subheader("📊 Difference Analysis")

    diff = np.abs(img_gray.astype(np.int16) - final.astype(np.int16))

    colA, colB = st.columns(2)

    # Histogram of Differences
    with colA:
        fig1, ax1 = plt.subplots()
        ax1.hist(diff.flatten(), bins=50)
        ax1.set_title("Histogram of |Noisy − Final|")
        ax1.set_xlabel("Pixel Difference")
        ax1.set_ylabel("Count")
        st.pyplot(fig1)

    # Intensity Profile
    with colB:
        h, w = img_gray.shape
        row = h // 2
        fig2, ax2 = plt.subplots()
        ax2.plot(img_gray[row], label="Noisy", linewidth=1)
        ax2.plot(final[row], label="Final", linewidth=1)
        ax2.set_title("Intensity Profile (Middle Row)")
        ax2.legend()
        st.pyplot(fig2)

    # =========================
    # Noise Reduction Analysis
    # =========================
    st.subheader("🔉 Noise Reduction per Stage")

    noise_table = {
        "Stage": ["Noisy", "DnCNN", "NLM", "Final"],
        "Estimated σ": [
            round(sigma_noisy, 2),
            round(sigma_cnn, 2),
            round(sigma_nlm, 2),
            round(sigma_final, 2),
        ],
    }

    st.table(noise_table)

    fig3, ax3 = plt.subplots()
    ax3.bar(
        ["Noisy", "DnCNN", "NLM", "Final"],
        [sigma_noisy, sigma_cnn, sigma_nlm, sigma_final],
    )
    ax3.set_ylabel("Estimated Noise σ")
    ax3.set_title("Noise Level Across Pipeline Stages")
    st.pyplot(fig3)

    # =========================
    # Optional Metrics (Reference Image)
    # =========================
    with st.expander("📐 Quality Metrics (Optional Reference Image)"):
        ref_upload = st.file_uploader(
            "Upload clean reference image",
            type=["png", "jpg", "jpeg"],
            key="ref"
        )

        if ref_upload:
            ref = np.array(Image.open(ref_upload))
            if ref.ndim == 3:
                ref = (color.rgb2gray(ref) * 255).astype(np.uint8)

            metrics = compute_metrics(ref, img_gray, final)
            st.json(metrics)
