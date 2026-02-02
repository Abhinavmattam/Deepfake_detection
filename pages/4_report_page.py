# import streamlit as st
# import base64
# import os
# from report_generator import generate_report
# from video_report_generator import generate_video_report

# # set_page_config MUST be the very first Streamlit command
# st.set_page_config(page_title="Official Detection Report", layout="wide")

# # 1. Navigation & Safety Check
# if st.button("⬅️ Exit Report & Return Home"):
#     st.switch_page("app.py")

# if "report_data" not in st.session_state or st.session_state.report_data is None:
#     st.error("No analysis data found. Please run a detection first.")
#     if st.button("Go Back"):
#         st.switch_page("app.py")
#     st.stop()

# data = st.session_state.report_data
# st.title("🛡️ Official Analysis Report Preview")

# # 2. Logic to Switch Between Image and Video Generators
# with st.spinner("Preparing your official document..."):
#     # Check if this is a video analysis (contains multiple frames)
#     if "multi_frames" in data and data["multi_frames"]:
#         report_file = generate_video_report(
#             verdict=data['verdict'], 
#             multi_frames=data['multi_frames'], 
#             scores=data['scores']
#         )
#     else:
#         # Fallback to standard Image report
#         report_file = generate_report(
#             verdict=data['verdict'], 
#             image_path=data['image_path'], 
#             scores=data['scores'], 
#             face_coords=data.get('face_coords') 
#         )

# # 3. Display PDF Preview
# if os.path.exists(report_file):
#     with open(report_file, "rb") as f:
#         pdf_bytes = f.read()
#         base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')

#     pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
#     st.markdown(pdf_display, unsafe_allow_html=True)

#     # 4. Download Button
#     st.divider()
#     st.download_button(
#         label="📥 Download Official PDF Report",
#         data=pdf_bytes,
#         file_name=report_file,
#         mime="application/pdf",
#         use_container_width=True,
#         type="primary"
#     )
# else:
#     st.error("Failed to generate the report file. Please try the analysis again.")

import streamlit as st
import base64
import os
from report_generator import generate_report
from video_report_generator import generate_video_report
from audio_report_generator import generate_audio_report
from ui_utils import apply_global_styles

# 1. Page Configuration
st.set_page_config(page_title="Official Forensic Report", layout="wide")
apply_global_styles()

# 2. Safety Check
if "report_data" not in st.session_state or st.session_state.report_data is None:
    st.error("No analysis data found. Redirecting...")
    st.switch_page("app.py")
    st.stop()

data = st.session_state.report_data
st.markdown("<h1 style='text-align: center;'>Official Forensic Documentation</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: rgba(255,255,255,0.6); margin-top: -1rem;'>Certified Analysis Report & Metadata Trace</p>", unsafe_allow_html=True)

with st.container():
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    
    # Generate Report Logic
    with st.spinner("Compiling forensic artifacts into official document..."):
        if "audio_path" in data:
            report_file = generate_audio_report(data['verdict'], data['audio_path'], data['scores'])
        elif "multi_frames" in data and data["multi_frames"]:
            report_file = generate_video_report(data['verdict'], data['multi_frames'], data['scores'])
        else:
            report_file = generate_report(data['verdict'], data['image_path'], data['scores'], data.get('face_coords'))

    # Display & Download
    if os.path.exists(report_file):
        with open(report_file, "rb") as f:
            pdf_bytes = f.read()
            base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')

        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" style="border-radius: 12px; border: 2px solid rgba(255,255,255,0.1); box-shadow: 0 10px 30px rgba(0,0,0,0.5);"></iframe>'
        st.markdown(pdf_display, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button(
            label=f" Download Certified {data['verdict']} Report",
            data=pdf_bytes,
            file_name=report_file,
            mime="application/pdf",
            use_container_width=True,
            type="primary"
        )
    else:
        st.error("Document compilation failed. Artifacts inaccessible.")
    
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
if st.button(" Return to Command Center", use_container_width=True):
    st.switch_page("app.py")