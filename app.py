import streamlit as st
from image_detection import run_image_page
from video_detection import run_video_page
from audio_detection import run_audio_page
from ui_utils import apply_global_styles, card, show_loader

# 1. Page Configuration
st.set_page_config(page_title="Deepfake Detector | Forensic Suite", layout="wide", initial_sidebar_state="collapsed")

# 2. Apply Premium Styles & Loader
apply_global_styles()
show_loader()

# 3. Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'Home'
if 'report_data' not in st.session_state:
    st.session_state.report_data = None

def navigate(page):
    st.session_state.page = page
    st.rerun()

# 4. Global Sidebar (Sleek Branding)
with st.sidebar:
    st.markdown("### 🛡️ Forensic Suite")
    st.info("System Status: Operational")
    if st.session_state.page != 'Home':
        if st.button("🏠 Return Home", use_container_width=True):
            st.session_state.report_data = None
            st.session_state.analysis_done = False
            navigate('Home')

# 5. Routing logic
if st.session_state.page == 'Home':
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center;'>Deepfake Detection Suite</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.4rem; color: rgba(255,255,255,0.7); margin-bottom: 4rem;'>Advanced Neural Ensemble for Digital Media Authenticity Verification</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        card("Image Analysis", "Scan for face-swaps, frequency anomalies, and chrominance shifts using our five-model deep ensemble.", "🖼️")
        if st.button("Initialize Image Forensic", key="btn_image", use_container_width=True): navigate('Image')

    with col2:
        card("Video Analysis", "Temporal consistency audit using spatiotemporal R(2+1)D and CNN-LSTM architectures.", "🎥")
        if st.button("Initialize Video Forensic", key="btn_video", use_container_width=True): navigate('Video')

    with col3:
        card("Audio Analysis", "Voice cloning detection through spectral feature inspection and transformer attention.", "🔊")
        if st.button("Initialize Audio Forensic", key="btn_audio", use_container_width=True): navigate('Audio')
    
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; color: rgba(255,255,255,0.3);'>PRO GRADE FORENSIC ANALYSIS ENGINE v2.4.0</div>", unsafe_allow_html=True)

elif st.session_state.page == 'Image':
    run_image_page(navigate)
    
elif st.session_state.page == 'Video':
    run_video_page(navigate)
    
elif st.session_state.page == 'Audio':
    run_audio_page(navigate)
