import os
import cv2
import numpy as np
from fpdf import FPDF
import matplotlib.pyplot as plt
import tempfile
from datetime import datetime

class DeepfakeReport(FPDF):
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
            self.cell(0, 15, f"IMAGE VERDICT: {self.verdict}", ln=True, align='L')
            
            self.set_font("helvetica", "I", 9)
            self.set_text_color(150, 150, 150)
            self.cell(0, 5, f"Analysis Case ID: I-{datetime.now().strftime('%Y%m%d%H%M')}", ln=0, align='L')
            self.cell(0, 5, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='R')
            self.ln(5)
            self.set_draw_color(230, 230, 230)
            self.line(15, 45, 200, 45)
            self.ln(5)

def generate_report(verdict, image_path, scores, face_coords=None):
    pdf = DeepfakeReport(verdict)
    pdf.add_page()
    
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
        f"The subject visual asset has been processed through a multi-domain neural ensemble. "
        f"Spatial texture analysis and frequency-domain decomposition were used to identify synthesis artifacts.",
        align='L'
    )
    
    # --- 2. IMAGE ARTIFACT ANALYSIS (SIDE-BY-SIDE) ---
    pdf.set_xy(20, 95)
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "II. Neural Analysis Visualization (Full vs. Crop)", ln=True)
    
    img = cv2.imread(image_path)
    if img is not None:
        h_img, w_img = img.shape[:2]
        
        # --- PREPARE FULL IMAGE ---
        img_full = img.copy()
        if face_coords:
            x_f, y_f, w_f, h_f = face_coords
            # Bright Red Box (BGR: 0, 0, 255)
            cv2.rectangle(img_full, (x_f, y_f), (x_f+w_f, y_f+h_f), (0, 0, 255), 15)
        
        cv2.rectangle(img_full, (0, 0), (img_full.shape[1], img_full.shape[0]), (36, 36, 62), 20)
        temp_full_path = os.path.join(tempfile.gettempdir(), "result_full.png")
        cv2.imwrite(temp_full_path, img_full)

        # --- PREPARE CROP IMAGE ---
        temp_crop_path = None
        if face_coords:
            x_f, y_f, w_f, h_f = face_coords
            # Apply 20% margin for context in crop
            mw, mh = int(0.2*w_f), int(0.2*h_f)
            x1, y1 = max(0, x_f-mw), max(0, y_f-mh)
            x2, y2 = min(w_img, x_f+w_f+mw), min(h_img, y_f+h_f+mh)
            
            img_crop = img[y1:y2, x1:x2].copy()
            if img_crop.size > 0:
                # Forensic border for aesthetic
                cv2.rectangle(img_crop, (0, 0), (img_crop.shape[1], img_crop.shape[0]), (36, 36, 62), 20)
                temp_crop_path = os.path.join(tempfile.gettempdir(), "result_crop.png")
                cv2.imwrite(temp_crop_path, img_crop)

        # --- DRAW ON PDF ---
        start_y_img = 108
        if temp_crop_path:
            # Side-by-side layout
            frame_w = 85
            spacing = 5
            start_x_full = (210 - (2 * frame_w + spacing)) / 2 + 5
            
            # Draw Full
            asp_full = h_img / w_img
            fh_full = frame_w * asp_full
            if fh_full > 85: # Cap height
                fh_full = 85
                fw_adj = fh_full / asp_full
                pdf.image(temp_full_path, x=start_x_full + (frame_w - fw_adj)/2, y=start_y_img, w=fw_adj, h=fh_full)
            else:
                pdf.image(temp_full_path, x=start_x_full, y=start_y_img, w=frame_w, h=fh_full)
            
            # Draw Crop
            img_c_data = cv2.imread(temp_crop_path)
            hc, wc = img_c_data.shape[:2]
            asp_crop = hc / wc
            fh_crop = frame_w * asp_crop
            if fh_crop > 85: # Cap height
                fh_crop = 85
                fw_adj_c = fh_crop / asp_crop
                pdf.image(temp_crop_path, x=start_x_full + frame_w + spacing, y=start_y_img, w=fw_adj_c, h=fh_crop)
            else:
                pdf.image(temp_crop_path, x=start_x_full + frame_w + spacing, y=start_y_img, w=frame_w, h=fh_crop)
                
            y_next = start_y_img + max(fh_full, fh_crop) + 15
        else:
            # Single centered image (Fall-back or REAL image with no face detected)
            disp_w = 110
            asp = h_img / w_img
            disp_h = disp_w * asp
            if disp_h > 90:
                disp_h = 90
                disp_w = disp_h / asp
            start_x_img = (210 - disp_w) / 2 + 5
            pdf.image(temp_full_path, x=start_x_img, y=start_y_img, w=disp_w, h=disp_h)
            y_next = start_y_img + disp_h + 15
    else:
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 10, "Error: Forensic asset inaccessible.", ln=True)
        y_next = 120

    # --- 3. ENSEMBLE CONFIDENCE METRICS ---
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
    
    temp_graph_path = os.path.join(tempfile.gettempdir(), "image_graph_enhanced.png")
    plt.savefig(temp_graph_path, bbox_inches='tight', dpi=150, facecolor='#fafafc')
    plt.close()

    pdf.image(temp_graph_path, x=(210-140)/2 + 5, y=pdf.get_y() + 5, w=140)
    
    pdf.set_y(275)
    pdf.set_font("helvetica", "I", 8)
    pdf.set_text_color(180, 180, 180)
    pdf.cell(0, 10, "Disclaimer: This report is an AI-generated forensic analysis. Findings should be cross-verified by a human expert.", align='C')

    report_name = f"Deepfake_Report_{verdict}.pdf"
    pdf.output(report_name)
    return report_name
