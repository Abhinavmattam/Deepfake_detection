import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf
from PIL import Image
import tempfile
import os
import mediapipe as mp

# ======================================================
# GLOBAL UTILS
# ======================================================
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# ======================================================
# CONFIGURATION
# ======================================================
MODEL_DIR = r"D:\deepfake\models"
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================================================
# MODEL ARCHITECTURES
# ======================================================
class FrequencyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 28 * 28, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


class YCbCrCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 28 * 28, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


# ======================================================
# LOAD MODELS (CACHED)
# ======================================================
@st.cache_resource
def load_ensemble():
    mobilenet = tf.keras.models.load_model(os.path.join(MODEL_DIR, "final_fake_face_detector_FULL.h5"))
    xception  = tf.keras.models.load_model(os.path.join(MODEL_DIR, "xception_finetuned_AB.h5"))
    swin      = tf.keras.models.load_model(os.path.join(MODEL_DIR, "swin_checkpoint"))

    freq_model = FrequencyCNN().to(DEVICE)
    freq_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "frequency_domain_model.pth"), map_location=DEVICE))
    freq_model.eval()

    ycbcr_model = YCbCrCNN().to(DEVICE)
    ycbcr_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "ycbcr_chrominance_model.pth"), map_location=DEVICE))
    ycbcr_model.eval()

    return mobilenet, xception, swin, freq_model, ycbcr_model


# ======================================================
# PREDICTION LOGIC (FINAL VERSION)
# ======================================================
def process_and_predict(img_array, models):
    m_net, xcept, swin, f_mod, y_mod = models

    # ---------- RGB preprocessing ----------
    img_res = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    img_rgb = img_res / 255.0
    img_batch = np.expand_dims(img_rgb, axis=0)

    # RGB models output P(REAL)
    p_mnet_real = m_net.predict(img_batch, verbose=0)[0][0]
    p_xcept_real = xcept.predict(img_batch, verbose=0)[0][0]
    p_swin_real = swin.predict(img_batch, verbose=0)[0][0]

    # Convert to P(FAKE)
    p_mnet_fake = 1 - p_mnet_real
    p_xcept_fake = 1 - p_xcept_real
    p_swin_fake = 1 - p_swin_real

    # ---------- Frequency preprocessing ----------
    gray = cv2.cvtColor(img_res, cv2.COLOR_RGB2GRAY)
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log(np.abs(f) + 1e-8)
    mag = (mag - mag.min()) / (mag.max() - mag.min())
    img_f = torch.tensor(mag).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    # ---------- YCbCr preprocessing ----------
    img_ycc = cv2.cvtColor(img_res, cv2.COLOR_RGB2YCrCb)
    _, Cr, Cb = cv2.split(img_ycc)
    chroma = np.stack([Cb, Cr], axis=0) / 255.0
    img_y = torch.tensor(chroma).unsqueeze(0).float().to(DEVICE)

    with torch.no_grad():
        p_freq_fake = torch.softmax(f_mod(img_f), dim=1)[0][1].item()
        p_ycbcr_fake = torch.softmax(y_mod(img_y), dim=1)[0][1].item()

    # ======================================================
    # FINAL FREQUENCY-AWARE ADAPTIVE ENSEMBLE
    # ======================================================
    fake_rgb = (
        p_mnet_fake * 0.25 +
        p_xcept_fake * 0.35 +
        p_swin_fake * 0.40
    )

    fake_freq = (
        p_freq_fake * 0.6 +
        p_ycbcr_fake * 0.4
    )

    if fake_freq > 0.5:
        final_fake_score = 0.6 * fake_freq + 0.4 * fake_rgb
    else:
        final_fake_score = 0.7 * fake_rgb + 0.3 * fake_freq

    is_fake = final_fake_score > 0.5
    prediction = "FAKE FACE" if is_fake else "REAL FACE"

    return prediction, [
        p_mnet_real,
        p_xcept_real,
        p_swin_real,
        1 - p_freq_fake,
        1 - p_ycbcr_fake
    ]


# ======================================================
# STREAMLIT PAGE
# ======================================================
def run_image_page(navigate_fn=None):
    from ui_utils import apply_global_styles
    apply_global_styles()

    st.markdown("<h1 style='text-align: center;'>Image Forensic Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.6); margin-top: -1rem;'>Spatial Artifact & Frequency Domain Inspection</p>", unsafe_allow_html=True)

    # Initialize a flag to track if analysis has been performed
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False

    with st.container():
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Asset Acquisition")
        uploaded_file = st.file_uploader("Upload high-resolution target image...", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Current Forensic Subject", use_container_width=True)

            # --- ACTION: RUN ANALYSIS ---
            if st.button("Execute Neural Ensemble Scan", type="primary", use_container_width=True):
                with st.spinner("Analyzing spatial and frequency artifacts..."):
                    # Save to temp file for report
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
                        image.save(tmp_file.name)
                        temp_path = tmp_file.name

                    models = load_ensemble()
                    prediction, scores_list = process_and_predict(np.array(image), models)
                    
                    # --- ADDED: FACE DETECTION FOR PDF BOX ---
                    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                    h, w, _ = img_bgr.shape
                    results = face_detector.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                    face_coords = None
                    if results.detections:
                        bbox = results.detections[0].location_data.relative_bounding_box
                        face_coords = (int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h))

                    labels = ["MobileNet", "Xception", "Swin", "Frequency", "YCbCr"]
                    
                    st.session_state.report_data = {
                        "verdict": "FAKE" if "FAKE" in prediction.upper() else "REAL",
                        "image_path": temp_path,
                        "scores": dict(zip(labels, scores_list)),
                        "prediction_text": prediction,
                        "face_coords": face_coords
                    }
                    st.session_state.analysis_done = True
        st.markdown("</div>", unsafe_allow_html=True)

    # --- DISPLAY RESULTS ---
    if st.session_state.analysis_done:
        data = st.session_state.report_data
        
        accent_color = "#F5E6BE" if data["verdict"] == "FAKE" else "#800000"
        st.markdown(f"<div class='glass-card' style='border-left: 5px solid {accent_color};'>", unsafe_allow_html=True)
        
        if data["verdict"] == "FAKE":
            st.error(f"SCAN COMPLETE: {data['prediction_text']}")
        else:
            st.success(f"SCAN COMPLETE: {data['prediction_text']}")

        st.markdown("### Ensemble Authenticity Metrics")
        cols = st.columns(5)
        for i, (name, val) in enumerate(data["scores"].items()):
            with cols[i]:
                st.metric(name, f"{val*100:.1f}%")
                st.markdown(f"<div style='height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px;'><div style='width: {val*100}%; height: 100%; background: {accent_color}; border-radius: 2px;'></div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Generate Certified PDF Documentation", use_container_width=True):
            st.switch_page("pages/4_report_page.py")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- NAVIGATION ---
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Return to Command Center", use_container_width=True):
        st.session_state.analysis_done = False
        if navigate_fn: navigate_fn('Home')
        else: st.switch_page("app.py")
