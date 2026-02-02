import streamlit as st
import cv2
import torch
import torch.nn as nn
import numpy as np
import mediapipe as mp
from torchvision import models, transforms
from torchvision.models.video import r2plus1d_18
from PIL import Image
import os
import tempfile
import time
import random
import string

# =========================================================
# 1. CONFIGURATION (MATCHED TO YOUR ENSEMBLE EVALUATION)
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_LEN = 32
W_LSTM = 0.40   # Weights from your ensemble_video.py
W_R2P1D = 0.60
MODEL_DIR = r"D:\deepfake\models"

# =========================================================
# 2. FACE DETECTION & TRANSFORMS
# =========================================================
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

transform_lstm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_r2p1d = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989])
])

# =========================================================
# 3. ARCHITECTURES (FROM YOUR SCRIPTS)
# =========================================================
class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return (weights * x).sum(dim=1)

class CNN_LSTM_Attn(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.lstm = nn.LSTM(1280, 256, batch_first=True)
        self.attn = TemporalAttention(256)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256, 2)
    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        f = self.cnn(x)
        f = self.pool(f).squeeze(-1).squeeze(-1)
        f = f.view(b, t, -1)
        lstm_out, _ = self.lstm(f)
        out = self.attn(lstm_out)
        return self.fc(self.dropout(out))

# =========================================================
# 4. PROCESSING LOGIC
# =========================================================
def get_face_crop(frame):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)
    if results.detections:
        bbox = results.detections[0].location_data.relative_bounding_box
        x, y, bw, bh = int(bbox.xmin*w), int(bbox.ymin*h), int(bbox.width*w), int(bbox.height*h)
        # Apply your specific 20% margin
        mw, mh = int(0.2*bw), int(0.2*bh)
        x1, y1, x2, y2 = max(0, x-mw), max(0, y-mh), min(w, x+bw+mw), min(h, y+bh+mh)
        face = frame[y1:y2, x1:x2]
        return face if face.size > 0 else frame
    return frame

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < CLIP_LEN:
        cap.release()
        return None
    
    # Uniform sampling of 32 frames (from your inference script)
    idxs = np.linspace(0, total_frames - 1, CLIP_LEN).astype(int)
    frames = []
    
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: break
        face = get_face_crop(frame)
        frames.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    
    cap.release()
    return frames if len(frames) == CLIP_LEN else None

# =========================================================
# 5. STREAMLIT INTERFACE
# =========================================================
@st.cache_resource
def load_video_ensemble():
    m_lstm = CNN_LSTM_Attn().to(DEVICE)
    m_lstm.load_state_dict(torch.load(os.path.join(MODEL_DIR, "cnn_lstm.pth"), map_location=DEVICE))
    m_lstm.eval()

    m_r2p1d = r2plus1d_18()
    m_r2p1d.fc = nn.Linear(m_r2p1d.fc.in_features, 2)
    m_r2p1d.load_state_dict(torch.load(os.path.join(MODEL_DIR, "r2plus1d.pth"), map_location=DEVICE))
    m_r2p1d.to(DEVICE).eval()
    return m_lstm, m_r2p1d

def run_video_page(navigate_fn=None):
    from ui_utils import apply_global_styles
    apply_global_styles()

    st.markdown("<h1 style='text-align: center;'>Video Temporal Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.6); margin-top: -1rem;'>Spatiotemporal Artifact & Temporal Consistency Audit</p>", unsafe_allow_html=True)

    # 1. Initialize session state for this page
    if "video_analysis_done" not in st.session_state:
        st.session_state.video_analysis_done = False

    with st.container():
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Asset Acquisition")
        uploaded_file = st.file_uploader("Upload video asset for frame-by-frame analysis...", type=["mp4", "avi", "mov"], label_visibility="collapsed")

        if uploaded_file:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            st.video(uploaded_file)
            
            if st.button("Execute Spatiotemporal Scan", type="primary", use_container_width=True):
                with st.spinner("Extracting frames and analyzing temporal consistency..."):
                    m_lstm, m_r2p1d = load_video_ensemble()
                    raw_frames = process_video(tfile.name)
                    
                    if raw_frames:
                        inp_lstm = torch.stack([transform_lstm(Image.fromarray(f)) for f in raw_frames]).unsqueeze(0).to(DEVICE)
                        inp_r2p1d = torch.stack([transform_r2p1d(Image.fromarray(f)) for f in raw_frames]).permute(1, 0, 2, 3).unsqueeze(0).to(DEVICE)
                        
                        with torch.no_grad():
                            prob_lstm = torch.softmax(m_lstm(inp_lstm), dim=1)[0][1].item()
                            prob_r2p1d = torch.softmax(m_r2p1d(inp_r2p1d), dim=1)[0][1].item()
                            final_fake_prob = (prob_lstm * W_LSTM) + (prob_r2p1d * W_R2P1D)
                        
                        # Prepare unique forensic directory for this run
                        run_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
                        temp_root = tempfile.gettempdir()
                        forensic_dir = os.path.join(temp_root, f"forensic_{run_id}")
                        os.makedirs(forensic_dir, exist_ok=True)
                        
                        frame_paths = []
                        cap = cv2.VideoCapture(tfile.name)
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        sample_indices = [int(total_frames * i / 4) for i in range(4)]
                        
                        for i, idx in enumerate(sample_indices):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                            success, frame = cap.read()
                            if success:
                                # High-reliability absolute paths
                                f_full_path = os.path.normpath(os.path.abspath(os.path.join(forensic_dir, f"v_storyboard_{i}_full.png")))
                                f_crop_path = os.path.normpath(os.path.abspath(os.path.join(forensic_dir, f"v_storyboard_{i}_crop.png")))
                                
                                # Process specific frame
                                f_copy = frame.copy()
                                rgb_frame = cv2.cvtColor(f_copy, cv2.COLOR_BGR2RGB)
                                face_res = face_detector.process(rgb_frame)
                                
                                if face_res.detections:
                                    bbox = face_res.detections[0].location_data.relative_bounding_box
                                    h_f, w_f, _ = f_copy.shape
                                    xf, yf = int(bbox.xmin*w_f), int(bbox.ymin*h_f)
                                    wf, hf = int(bbox.width*w_f), int(bbox.height*h_f)
                                    
                                    # Create high-detail evidence crop
                                    mw, mh = int(0.2*wf), int(0.2*hf)
                                    x1, y1 = max(0, xf-mw), max(0, yf-mh)
                                    x2, y2 = min(w_f, xf+wf+mw), min(h_f, yf+hf+mh)
                                    face_crop = f_copy[y1:y2, x1:x2].copy()
                                    
                                    if face_crop.size > 0:
                                        if cv2.imwrite(f_crop_path, face_crop):
                                            frame_paths.append(f_crop_path)

                                    # Forensic Overlay (Red Highlight on Full Frame)
                                    if final_fake_prob > 0.5:
                                        cv2.rectangle(f_copy, (xf, yf), (xf+wf, yf+hf), (0, 0, 255), 15)

                                # Save full sequence frame (always)
                                if cv2.imwrite(f_full_path, f_copy):
                                    frame_paths.append(f_full_path)
                        
                        cap.release()

                        st.session_state.report_data = {
                            "verdict": "FAKE" if final_fake_prob > 0.5 else "REAL",
                            "image_path": frame_paths[1] if len(frame_paths) > 1 else (frame_paths[0] if frame_paths else None), 
                            "multi_frames": frame_paths,
                            "scores": {
                                "CNN-LSTM": (1 - prob_lstm),
                                "R(2+1)D": (1 - prob_r2p1d)
                            },
                            "prediction_text": f"FAKE DETECTED ({final_fake_prob:.1%} certainty)" if final_fake_prob > 0.5 else f"REAL VIDEO ({(1 - final_fake_prob):.1%} authenticity)"
                        }
                        st.session_state.video_analysis_done = True
                    else:
                        st.warning("Video asset duration insufficient for sequence analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- DISPLAY RESULTS ---
    if st.session_state.video_analysis_done:
        data = st.session_state.report_data
        accent_color = "#F5E6BE" if data["verdict"] == "FAKE" else "#800000"
        st.markdown(f"<div class='glass-card' style='border-left: 5px solid {accent_color};'>", unsafe_allow_html=True)
        
        if data["verdict"] == "FAKE":
            st.error(f"SCAN COMPLETE: {data['prediction_text']}")
        else:
            st.success(f"SCAN COMPLETE: {data['prediction_text']}")
        
        st.markdown("###Spatiotemporal Authenticity Breakdown")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("CNN-LSTM", f"{data['scores']['CNN-LSTM']*100:.1f}%")
            st.markdown(f"<div style='height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px;'><div style='width: {data['scores']['CNN-LSTM']*100}%; height: 100%; background: {accent_color}; border-radius: 2px;'></div></div>", unsafe_allow_html=True)
        with col2:
            st.metric("R(2+1)D", f"{data['scores']['R(2+1)D']*100:.1f}%")
            st.markdown(f"<div style='height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px;'><div style='width: {data['scores']['R(2+1)D']*100}%; height: 100%; background: {accent_color}; border-radius: 2px;'></div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Generate Certified PDF Documentation", use_container_width=True):
            st.switch_page("pages/4_report_page.py")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- NAVIGATION ---
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Return to Command Center", use_container_width=True):
        st.session_state.video_analysis_done = False
        if navigate_fn: navigate_fn('Home')
        else: st.switch_page("app.py")
