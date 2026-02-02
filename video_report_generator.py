import os
import cv2
import tempfile
import matplotlib.pyplot as plt
from fpdf import FPDF
import numpy as np
from datetime import datetime

class VideoDeepfakeReport(FPDF):
    def __init__(self, verdict):
        super().__init__()
        self.verdict = verdict.upper()

    def add_security_watermark(self):
        # More subtle and dense watermark
        self.set_font("helvetica", 'B', 15)
        self.set_text_color(235, 235, 235) 
        for y in range(0, 300, 25):
            for x in range(-50, 250, 40):
                with self.rotation(angle=30, x=x, y=y):
                    self.text(x, y, self.verdict)

    def header(self):
        self.add_security_watermark()
        # Side accent bar - should be on every page
        self.set_fill_color(36, 36, 62) # Deep blue
        self.rect(0, 0, 10, 297, 'F')
        
        # Only draw the full header text on the first page
        if self.page_no() == 1:
            self.set_xy(15, 10)
            self.set_font("helvetica", "B", 12)
            self.set_text_color(100, 100, 100)
            self.cell(0, 10, "OFFICIAL FORENSIC ANALYSIS REPORT", ln=True, align='L')
            
            self.set_font("helvetica", "B", 24)
            color = (200, 30, 30) if self.verdict == "FAKE" else (30, 150, 30)
            self.set_text_color(*color)
            self.cell(0, 15, f"VIDEO VERDICT: {self.verdict}", ln=True, align='L')
            
            self.set_font("helvetica", "I", 9)
            self.set_text_color(150, 150, 150)
            self.cell(0, 5, f"Analysis Case ID: V-{datetime.now().strftime('%Y%m%d%H%M')}", ln=0, align='L')
            self.cell(0, 5, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='R')
            self.ln(5)
            # Thin divider
            self.set_draw_color(230, 230, 230)
            self.line(15, 45, 200, 45)
            self.ln(5)

def generate_video_report(verdict, multi_frames, scores):
    pdf = VideoDeepfakeReport(verdict)
    pdf.add_page()
    
    # --- 1. FORENSIC SUMMARY SECTION ---
    pdf.set_xy(20, 50)
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, "I. Forensic Analysis Summary", ln=True)
    
    # Background Box for Summary
    pdf.set_fill_color(250, 250, 252)
    pdf.rect(20, 62, 180, 25, 'F')
    pdf.set_font("helvetica", "", 11)
    pdf.set_xy(25, 65)
    pdf.multi_cell(170, 6, 
        f"The subject video asset has been processed through a spatiotemporal neural ensemble. "
        f"Key temporal frames were extracted for artifact detection and consistency verification across the sequence.",
        align='L'
    )
    
    # --- 2. TEMPORAL ARTIFACT VISUALIZATION (STORYBOARD) ---
    pdf.set_xy(20, 95)
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "II. Neural Analysis Visualization (Full vs. Crop Sequence)", ln=True)
    
    # Forensic Sequence Pairing
    f_full_map = {}
    f_crop_map = {}
    
    for p in multi_frames:
        bn = os.path.basename(p)
        if "v_storyboard_" in bn:
            try:
                # v_storyboard_{index}_{type}.png
                parts = bn.split('_')
                idx = int(parts[2])
                if "full" in parts[3]:
                    f_full_map[idx] = p
                elif "crop" in parts[3]:
                    f_crop_map[idx] = p
            except: continue

    sorted_indices = sorted(f_full_map.keys())
    
    if sorted_indices:
        # Layout Definition
        frame_w = 82
        spacing = 6
        start_x = (210 - (2 * frame_w + spacing)) / 2 + 5
        current_y = 108
        
        # Detect Aspect Ratio
        sample_img_path = f_full_map[sorted_indices[0]]
        asp_r = 0.5625 # Default
        if os.path.exists(sample_img_path):
            test_cv = cv2.imread(sample_img_path)
            if test_cv is not None:
                th, tw = test_cv.shape[:2]
                asp_r = th / tw
        
        frame_h = frame_w * asp_r
        if frame_h > 55:
            frame_h = 55
            frame_w = frame_h / asp_r
            start_x = (210 - (2 * frame_w + spacing)) / 2 + 5

        # Render Storyboard Sequence
        for i in sorted_indices:
            # Page Overflow Protection
            if current_y + frame_h + 15 > 275:
                pdf.add_page()
                current_y = 35 
                
            full_p = f_full_map[i]
            if os.path.exists(full_p):
                # Column 1: Full Sequence Context
                pdf.image(full_p, x=start_x, y=current_y, w=frame_w, h=frame_h)
                pdf.set_draw_color(36, 36, 62)
                pdf.set_line_width(0.3)
                pdf.rect(start_x, current_y, frame_w, frame_h)
                
                # Column 2: Target Evidence Crop
                crop_p = f_crop_map.get(i)
                if crop_p and os.path.exists(crop_p):
                    cx = start_x + frame_w + spacing
                    pdf.image(crop_p, x=cx, y=current_y, w=frame_w, h=frame_h)
                    pdf.rect(cx, current_y, frame_w, frame_h)
                
                # Forensic Sequence Labeling
                pdf.set_font("helvetica", "B", 8)
                pdf.set_text_color(130, 130, 130)
                
                # Label for Full Context (Left Column)
                pdf.set_xy(start_x, current_y + frame_h + 1)
                pdf.cell(frame_w, 5, f"FRAME {i+1}: FULL CONTEXT", align='C')
                
                # Label for Target Crop (Right Column)
                pdf.set_xy(start_x + frame_w + spacing, current_y + frame_h + 1)
                pdf.cell(frame_w, 5, f"FRAME {i+1}: TARGET CROP", align='C')
                
                current_y += frame_h + 12
        
        y_next = current_y + 8
    else:
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 10, "Error: Forensic visual anchors unavailable in analyze cache.", ln=True)
        y_next = pdf.get_y() + 15

    # --- 3. CONFIDENCE SCORING ---
    # Check if we have enough space for section III
    if y_next > 230:
        pdf.add_page()
        y_next = 20 # Lower margin on new pages
    
    pdf.set_xy(20, y_next)
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, "III. Neural Ensemble Confidence Metrics", ln=True)
    
    # Detailed breakdown table-like structure
    pdf.set_font("helvetica", "", 11)
    pdf.set_draw_color(240, 240, 240)
    for model, score in scores.items():
        pdf.set_x(25)
        # Visual color indicator for scores
        if score > 0.7: s_col = (0, 120, 0) # Real
        elif score > 0.4: s_col = (200, 140, 0) # Uncertain
        else: s_col = (200, 0, 0) # Fake suspicious
        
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

    # --- 4. DISTRIBUTION CHART ---
    # Check if we have enough space for chart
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
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    
    temp_graph = os.path.join(tempfile.gettempdir(), "video_graph_enhanced.png")
    plt.savefig(temp_graph, bbox_inches='tight', dpi=150, facecolor='#fafafc')
    plt.close()

    pdf.image(temp_graph, x=(210-140)/2 + 5, y=pdf.get_y() + 5, w=140)
    
    # --- FOOTER ---
    pdf.set_y(275)
    pdf.set_font("helvetica", "I", 8)
    pdf.set_text_color(180, 180, 180)
    pdf.cell(0, 10, "Disclaimer: This report is an AI-generated forensic analysis. Findings should be cross-verified by a human expert.", align='C')

    report_name = f"Deepfake_Video_Report_{verdict}.pdf"
    pdf.output(report_name)
    return report_name
