import streamlit as st
import librosa
import numpy as np
import torch
import torch.nn as nn
import os
import tempfile

# =========================================================
# 1. CONFIGURATION (MATCHED TO YOUR SCRIPTS)
# =========================================================
SR = 16000
N_MELS = 64
MAX_LEN = 400
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = r"D:\deepfake\models"

# =========================================================
# 2. MODEL ARCHITECTURES (FROM YOUR UPLOADS)
# =========================================================
class CNN_BiLSTM(nn.Module):
    def __init__(self):
        super(CNN_BiLSTM, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Calculation: N_MELS (64) / 2 / 2 / 2 (three MaxPools) = 8.
        # But your model checkpoint says the input to LSTM weight is 128.
        # This happens if the Reshape/Permute logic uses specific dimensions.
        self.lstm = nn.LSTM(128, 128, bidirectional=True, batch_first=True, num_layers=2)
        
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 128), # Changed from 64 to 128 to match your error [128, 256]
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)        # Changed from 64 to 128 to match your error [2, 128]
        )

    def forward(self, x):
        x = x.unsqueeze(1) 
        x = self.cnn(x)
        # To get the input size of 128 for the LSTM as your checkpoint requires:
        x = x.mean(dim=2) # Pool across the frequency dimension
        x = x.permute(0, 2, 1) # (Batch, Time, Channels) -> (B, T, 128)
        x, _ = self.lstm(x)
        return self.fc(x[:, -1, :])

class CNN_Transformer(nn.Module):
    def __init__(self, n_mels=64, nhead=4, num_layers=2, hidden_dim=64):
        super().__init__()
        # CNN front-end - Matches your trained cnn_transformer.py exactly
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            # Use AdaptiveAvgPool2d to match the spatial dimensions expected
            nn.AdaptiveAvgPool2d((n_mels, 400 // 4)) 
        )

        # Transformer Encoder - Matches d_model=64 and nhead=4
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim * 2
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head - Linear(64, 2)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        x = self.cnn(x)              # [B, 64, 64, 100]
        x = x.mean(2)                # [B, 64, 100]
        x = x.permute(2, 0, 1)       # [100, B, 64]
        x = self.transformer(x)      # [100, B, 64]
        x = x.mean(0)                # [B, 64]
        return self.fc(x)

# =========================================================
# 3. FEATURE EXTRACTION
# =========================================================
def extract_mel(audio_path):
    y, sr = librosa.load(audio_path, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Standardize length to 400 (from your training code)
    if mel_db.shape[1] < MAX_LEN:
        mel_db = np.pad(mel_db, ((0, 0), (0, MAX_LEN - mel_db.shape[1])), mode='constant')
    else:
        mel_db = mel_db[:, :MAX_LEN]
        
    return torch.tensor(mel_db).unsqueeze(0).float().to(DEVICE)

# =========================================================
# 4. STREAMLIT INTERFACE
# =========================================================
@st.cache_resource
def load_audio_ensemble():
    m1 = CNN_BiLSTM().to(DEVICE)
    m1.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_cnn_bilstm.pth"), map_location=DEVICE))
    m1.eval()

    m2 = CNN_Transformer().to(DEVICE)
    m2.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_cnn_transformer.pth"), map_location=DEVICE))
    m2.eval()
    return m1, m2

def run_audio_page(navigate_fn=None, *args, **kwargs):
    from ui_utils import apply_global_styles
    apply_global_styles()

    st.markdown("<h1 style='text-align: center;'>Audio Forensic Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.6); margin-top: -1rem;'>Spectral Feature Inspection & Voice Clone Auditing</p>", unsafe_allow_html=True)

    # Initialize session state for analysis tracking
    if 'audio_analysis_done' not in st.session_state:
        st.session_state.audio_analysis_done = False

    with st.container():
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Asset Acquisition")
        uploaded_file = st.file_uploader("Upload audio file for spectral forensic scan (.wav, .flac, .mp3)", type=["wav", "flac", "mp3"], label_visibility="collapsed")

        if uploaded_file:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            tfile.write(uploaded_file.read())
            st.audio(uploaded_file)
            
            if st.button("Execute Neural Speech Audit", type="primary", use_container_width=True):
                with st.spinner("Extracting Mel-Spectrogram and identifying spectral anomalies..."):
                    m_bilstm, m_trans = load_audio_ensemble()
                    features = extract_mel(tfile.name)
                    
                    with torch.no_grad():
                        prob_bilstm = torch.softmax(m_bilstm(features), dim=1)[0]
                        trans_features = features.unsqueeze(0) if features.dim() == 3 else features
                        prob_trans = torch.softmax(m_trans(trans_features), dim=1)[0]
                        avg_fake_prob = (prob_bilstm[1].item() + prob_trans[1].item()) / 2
                    
                    st.session_state.report_data = {
                        "verdict": "FAKE" if avg_fake_prob > 0.5 else "REAL",
                        "audio_path": tfile.name,
                        "scores": {
                            "CNN-BiLSTM": (1 - prob_bilstm[1].item()),
                            "CNN-Transformer": (1 - prob_trans[1].item())
                        }
                    }
                    st.session_state.audio_analysis_done = True
        st.markdown("</div>", unsafe_allow_html=True)

    # --- DISPLAY RESULTS ---
    if st.session_state.audio_analysis_done:
        data = st.session_state.report_data
        accent_color = "#F5E6BE" if data["verdict"] == "FAKE" else "#800000"
        st.markdown(f"<div class='glass-card' style='border-left: 5px solid {accent_color};'>", unsafe_allow_html=True)
        
        if data["verdict"] == "FAKE":
            st.error(f"SCAN COMPLETE: FAKE / SPOOFED AUDIO ({(1 - data['scores']['CNN-BiLSTM']):.1%} Neural Suspicion)")
        else:
            st.success(f"SCAN COMPLETE: REAL / BONAFIDE ({data['scores']['CNN-BiLSTM']*100:.1f}% Authenticity)")
        
        st.markdown("### Spectral Authenticity Metrics")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("CNN-BiLSTM", f"{data['scores']['CNN-BiLSTM']*100:.1f}%")
            st.markdown(f"<div style='height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px;'><div style='width: {data['scores']['CNN-BiLSTM']*100}%; height: 100%; background: {accent_color}; border-radius: 2px;'></div></div>", unsafe_allow_html=True)
        with c2:
            st.metric("CNN-Transformer", f"{data['scores']['CNN-Transformer']*100:.1f}%")
            st.markdown(f"<div style='height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px;'><div style='width: {data['scores']['CNN-Transformer']*100}%; height: 100%; background: {accent_color}; border-radius: 2px;'></div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Generate Certified PDF Documentation", use_container_width=True):
            st.switch_page("pages/4_report_page.py")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- NAVIGATION ---
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Return to Command Center", use_container_width=True):
        st.session_state.audio_analysis_done = False
        if navigate_fn: navigate_fn('Home')
        else: st.switch_page("app.py")
