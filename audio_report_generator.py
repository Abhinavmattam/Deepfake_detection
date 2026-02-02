import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
from datetime import datetime
import tempfile

class AudioDeepfakeReport(FPDF):
    def __init__(self, verdict):
        super().__init__()
        self.verdict = verdict.upper()

    def add_security_watermark(self):
        self.set_font("helvetica", 'B', 15)
        self.set_text_color(235, 235, 235) 
        for y in range(0, 300, 25):
            for x in range(-50, 250, 40):
                with self.rotation(angle=30, x=x, y=y):
                    self.text(x, y, self.verdict)

    def header(self):
        self.add_security_watermark()
        # Side accent bar
        self.set_fill_color(36, 36, 62) # Deep blue
        self.rect(0, 0, 10, 297, 'F')
        
        if self.page_no() == 1:
            self.set_xy(15, 10)
            self.set_font("helvetica", "B", 12)
            self.set_text_color(100, 100, 100)
            self.cell(0, 10, "OFFICIAL FORENSIC ANALYSIS REPORT", ln=True, align='L')
            
            self.set_font("helvetica", "B", 24)
            color = (200, 30, 30) if self.verdict == "FAKE" else (30, 150, 30)
            self.set_text_color(*color)
            self.cell(0, 15, f"AUDIO VERDICT: {self.verdict}", ln=True, align='L')
            
            self.set_font("helvetica", "I", 9)
            self.set_text_color(150, 150, 150)
            self.cell(0, 5, f"Analysis Case ID: A-{datetime.now().strftime('%Y%m%d%H%M')}", ln=0, align='L')
            self.cell(0, 5, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='R')
            self.ln(5)
            self.set_draw_color(230, 230, 230)
            self.line(15, 45, 200, 45)
            self.ln(5)

def generate_audio_report(verdict, audio_path, scores):
    pdf = AudioDeepfakeReport(verdict)
    pdf.add_page()
    temp_dir = tempfile.gettempdir()

    # --- 1. FORENSIC SUMMARY SECTION ---
    pdf.set_xy(20, 50)
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, "I. Forensic Analysis Summary", ln=True)
    
    pdf.set_fill_color(250, 250, 252)
    pdf.rect(20, 62, 180, 25, 'F')
    pdf.set_font("helvetica", "", 11)
    pdf.set_xy(25, 65)
    pdf.multi_cell(170, 6, 
        f"The subject acoustic asset has been processed through a spectral forensic ensemble. "
        f"Mel-spectrogram decomposition and sequential temporal patterns were analyzed to identify synthetic speech footprints.",
        align='L'
    )
    
    # --- 2. SPECTRAL FORENSIC ANALYSIS ---
    pdf.set_xy(20, 95)
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "II. Spectral Forensic Visualization", ln=True)
    
    # --- SPECTROGRAM & WAVEFORM GENERATION ---
    y, sr = librosa.load(audio_path)
    plt.figure(figsize=(10, 8), facecolor='#fafafc')
    
    # 1. Waveform Plot
    plt.subplot(2, 1, 1)
    librosa.display.waveshow(y, sr=sr, color='#3a7bd5', alpha=0.7)
    plt.title("Acoustic Waveform Analysis", fontsize=12, fontweight='bold')
    plt.xlabel("Time (s)", fontsize=10)
    plt.ylabel("Amplitude", fontsize=10)

    # 2. Mel-Spectrogram
    plt.subplot(2, 1, 2)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    plt.title("Spectral Density Artifact Scan", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plot_path = os.path.join(temp_dir, "audio_visuals_enhanced.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()

    # Add the visuals to the PDF (centered)
    disp_w = 170
    pdf.image(plot_path, x=(210-disp_w)/2 + 5, y=108, w=disp_w)
    y_next = 108 + 136 + 15 # 136 is approx height of 10:8 ratio at 170w

    # --- 3. NEURAL ENSEMBLE CONFIDENCE METRICS ---
    if y_next > 230:
        pdf.add_page()
        y_next = 20
        
    pdf.set_xy(20, y_next)
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, "III. Neural Ensemble Confidence Metrics", ln=True)
    
    pdf.set_font("helvetica", "", 11)
    pdf.set_draw_color(240, 240, 240)
    for model, score in scores.items():
        pdf.set_x(25)
        s_col = (0, 120, 0) if score > 0.7 else (200, 140, 0) if score > 0.4 else (200, 0, 0)
        pdf.set_text_color(80, 80, 80)
        pdf.cell(40, 10, f"Analysis Model:", border='B')
        pdf.set_font("helvetica", "B", 11)
        pdf.cell(60, 10, model, border='B')
        pdf.set_font("helvetica", "", 11)
        pdf.cell(30, 10, "Authenticity:", border='B')
        pdf.set_text_color(*s_col)
        pdf.set_font("helvetica", "B", 11)
        pdf.cell(40, 10, f"{score*100:.2f}%", border='B', ln=True)
        pdf.set_font("helvetica", "", 11)

    # --- 4. DISTRIBUTION ANALYSIS ---
    if pdf.get_y() > 190:
        pdf.add_page()
        pdf.set_y(20)
        
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(50, 50, 50)
    pdf.set_x(20)
    pdf.cell(0, 10, "IV. Authenticity Distribution Analysis", ln=True)

    plt.figure(figsize=(6, 3))
    plt.style.use('ggplot')
    names = list(scores.keys())
    values = [s * 100 for s in scores.values()]
    colors = ['#27ae60' if v > 50 else '#e74c3c' for v in values]
    
    plt.bar(names, values, color=colors, alpha=0.8, edgecolor='#34495e', linewidth=1)
    plt.axhline(y=50, color='#34495e', linestyle='--', linewidth=1, alpha=0.5)
    plt.title("Authenticity Probability Distribution", fontsize=10, fontweight='bold')
    plt.ylabel("Authenticity %", fontsize=9)
    plt.ylim(0, 105)
    
    bar_path = os.path.join(temp_dir, "audio_graph_enhanced.png")
    plt.savefig(bar_path, dpi=150, facecolor='#fafafc')
    plt.close()

    pdf.image(bar_path, x=(210-140)/2 + 5, y=pdf.get_y() + 5, w=140)

    # --- FOOTER ---
    pdf.set_y(275)
    pdf.set_font("helvetica", "I", 8)
    pdf.set_text_color(180, 180, 180)
    pdf.cell(0, 10, "Disclaimer: This report is an AI-generated forensic analysis. Findings should be cross-verified by a human expert.", align='C')

    report_name = f"Deepfake_Audio_Report_{verdict}.pdf"
    pdf.output(report_name)
    return report_name
