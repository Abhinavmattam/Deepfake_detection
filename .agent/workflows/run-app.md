---
description: how to run the Deepfake Detection Suite
---

To run the Deepfake Detection Suite, follow these steps:

1.  **Open a Terminal** (PowerShell or Command Prompt).
2.  **Navigate** to the `d:\deepfake` directory.
3.  **Ensure Dependencies are installed**:
    You will need the following libraries:
    - streamlit
    - torch
    - tensorflow
    - opencv-python (cv2)
    - mediapipe
    - torchvision
    - pillow (PIL)
    - librosa
    - fpdf2 (used in report generators)
    - matplotlib
    - numpy
4.  **Run the application**:
    // turbo
    ```powershell
    streamlit run d:\deepfake\app.py
    ```
5.  **Access the UI**:
    Streamlit will provide a local URL (usually `http://localhost:8501`) which you can open in your browser.
