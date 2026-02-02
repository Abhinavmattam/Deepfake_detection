import streamlit as st
import time

def apply_global_styles():
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=Playfair+Display:wght@700;900&display=swap');

            :root {
                --primary: #800000; /* Rich Maroon */
                --secondary: #F5E6BE; /* Rich Cream background */
                --accent: #4A0404; /* Deep Burgundy */
                --text-dark: #2D0B0B;
                --glass: rgba(128, 0, 0, 0.03);
                --glass-border: rgba(128, 0, 0, 0.1);
                --glow: 0 0 20px rgba(128, 0, 0, 0.1);
            }

            * {
                font-family: 'Outfit', sans-serif;
            }

            /* Elegant Animated Cream Silk Background */
            .stApp {
                background: linear-gradient(-45deg, #F5E6BE, #FDF5E6, #FFF8DC, #FAF0E6);
                background-size: 400% 400%;
                animation: gradientBG 15s ease infinite;
                color: var(--primary);
            }
            
            @keyframes gradientBG {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }

            /* Subtle Maroon Dust Particles */
            .stApp::after {
                content: "";
                position: fixed;
                top: 0; left: 0; width: 100%; height: 100%;
                background-image: 
                    radial-gradient(circle at 20% 30%, rgba(128, 0, 0, 0.03) 0%, transparent 8%),
                    radial-gradient(circle at 80% 70%, rgba(128, 0, 0, 0.03) 0%, transparent 8%);
                pointer-events: none;
                z-index: 0;
            }

            /* Elegant Glassmorphism (Dark glass on Light) */
            .glass-card {
                background: var(--glass);
                backdrop-filter: blur(25px);
                -webkit-backdrop-filter: blur(25px);
                border-radius: 30px;
                padding: 3rem;
                border: 1px solid var(--glass-border);
                margin-bottom: 2.5rem;
                transition: all 0.5s cubic-bezier(0.23, 1, 0.32, 1);
                box-shadow: 0 10px 40px rgba(128, 0, 0, 0.05);
                position: relative;
                overflow: hidden;
            }
            .glass-card:hover {
                transform: translateY(-8px) scale(1.01);
                border: 1px solid rgba(128, 0, 0, 0.3);
                box-shadow: 0 20px 50px rgba(128, 0, 0, 0.1);
            }

            /* Burgundy & Cream Buttons */
            div.stButton > button {
                background: transparent !important;
                color: var(--primary) !important;
                border: 1px solid var(--primary) !important;
                border-radius: 8px !important;
                padding: 1rem 2.5rem !important;
                font-weight: 700 !important;
                text-transform: uppercase;
                letter-spacing: 3px;
                transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            }
            div.stButton > button:hover {
                background-color: var(--primary) !important;
                color: white !important;
                border: 1px solid white !important;
                box-shadow: 0 0 30px rgba(128, 0, 0, 0.2);
                transform: scale(1.03);
            }
            div.stButton > button:hover p {
                color: white !important;
            }

            /* Metric Display */
            [data-testid="stMetricValue"] {
                color: var(--primary) !important;
                font-size: 3.2rem !important;
                font-weight: 800 !important;
                font-family: 'Playfair Display', serif !important;
            }
            [data-testid="stMetricLabel"] {
                color: rgba(128, 0, 0, 0.6) !important;
                font-weight: 600 !important;
                text-transform: uppercase;
                letter-spacing: 1px;
            }

            /* Typography Overhaul */
            h1 {
                font-family: 'Playfair Display', serif !important;
                font-size: 5rem !important;
                font-weight: 900 !important;
                background: linear-gradient(135deg, #2D0B0B 20%, #800000 100%);
                -webkit-background-clip: text !important;
                -webkit-text-fill-color: transparent !important;
                letter-spacing: -3px !important;
            }
            
            p, span, label {
                color: var(--text-dark) !important;
            }

            /* Loader Overlay */
            .loader-wrapper {
                position: fixed;
                top: 0; left: 0; width: 100%; height: 100%;
                background: #FDF5E6;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                z-index: 99999;
            }
            
            .hologram-ring {
                width: 250px;
                height: 250px;
                border-radius: 50%;
                border: 2px solid var(--primary);
                position: absolute;
                animation: ringPulse 3s infinite ease-out;
            }
            .hologram-ring:nth-child(2) { animation-delay: 1s; }
            .hologram-ring:nth-child(3) { animation-delay: 2s; }

            @keyframes ringPulse {
                0% { transform: scale(0.6); opacity: 0.6; }
                100% { transform: scale(1.4); opacity: 0; }
            }

            .neural-nodes {
                width: 60px;
                height: 60px;
                background: var(--primary);
                border-radius: 50%;
                box-shadow: 0 0 40px rgba(128, 0, 0, 0.3);
                animation: breath 2.5s infinite ease-in-out;
            }
            @keyframes breath {
                0%, 100% { transform: scale(1); opacity: 0.8; }
                50% { transform: scale(1.1); opacity: 1; }
            }

            .loader-text {
                margin-top: 5rem;
                font-family: 'Playfair Display', serif;
                font-size: 2rem;
                color: var(--primary);
                letter-spacing: 8px;
                text-align: center;
                animation: fade 2s infinite;
            }
            @keyframes fade { 0%, 100% { opacity: 0.5; } 50% { opacity: 1; } }

            /* Hidden Streamlit UI */
            [data-testid="stSidebarNav"] { display: none; }
            footer { visibility: hidden; }
            #MainMenu { visibility: hidden; }
            
            /* File Uploader styling for Light Mode */
            [data-testid="stFileUploader"] section {
                background: #2D0B0B !important; /* Dark background for dropzone */
                border: 1px dashed rgba(245, 230, 190, 0.2);
                border-radius: 12px;
                padding: 1.5rem;
            }
            /* Label visible on cream background */
            [data-testid="stFileUploader"] label p {
                color: var(--primary) !important;
            }
            /* Text inside dark dropzone */
            [data-testid="stFileUploader"] section div div span {
                color: white !important;
            }
            /* "Browse files" button text - Maroon on White button */
            [data-testid="stFileUploader"] button {
                color: var(--primary) !important;
                border-color: var(--primary) !important;
            }
        </style>
    """, unsafe_allow_html=True)

def show_loader():
    if 'loader_shown' not in st.session_state:
        placeholder = st.empty()
        with placeholder:
            st.markdown("""
                <div class="loader-wrapper">
                    <div class="hologram-ring"></div>
                    <div class="hologram-ring"></div>
                    <div class="hologram-ring"></div>
                    <div class="neural-nodes"></div>
                    <div class="loader-text">AUTHENTICATING_ENVOY</div>
                    <div style="margin-top: 1.5rem; color: rgba(128,0,0,0.4); font-family: 'Outfit'; letter-spacing: 2px;">
                        ESTABLISHING SECURE FORENSIC PROTOCOL
                    </div>
                </div>
            """, unsafe_allow_html=True)
            time.sleep(5)
        placeholder.empty()
        st.session_state.loader_shown = True

def card(title, description, icon="🛡️"):
    st.markdown(f"""
        <div class="glass-card">
            <div style="font-size: 3.5rem; margin-bottom: 2rem; filter: sepia(1.5) saturate(3) hue-rotate(320deg);">{icon}</div>
            <h2 style="margin: 0; font-family: 'Playfair Display', serif; font-size: 2.2rem; color: var(--primary);">{title}</h2>
            <div style="height: 1px; width: 60px; background: var(--primary); margin: 1.5rem 0; opacity: 0.3;"></div>
            <p style="color: var(--text-dark); font-size: 1.2rem; line-height: 1.8; font-weight: 400; opacity: 0.8;">{description}</p>
        </div>
    """, unsafe_allow_html=True)
