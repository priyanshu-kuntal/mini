# Team SkyForge-87 | AI-Assisted ESP32 Tiny Drone
## Computer Vision Pipeline Subsystem

Welcome to the Computer Vision repository for the **AI-Assisted ESP32 Tiny Drone** project by **Team SkyForge-87**.

This subsystem is responsible for real-time video stream acquisition, OpenCV-based image preprocessing (resizing and CLAHE contrast enhancement), feeding normalized frames to deep learning models (YOLOv8n / U-Net), and displaying annotated detection telemetry.

---

## 📁 Project Structure

```text
SkyForge-87/
│
├── main.py               # Main pipeline orchestration script
├── camera.py             # Video frame acquisition (Webcam + ESP32-CAM)
├── preprocessing.py      # OpenCV resizing and LAB-space CLAHE enhancement
├── inference.py          # AI model interface (YOLOv8n + Teammate Mock Adapter)
├── visualization.py      # Drone HUD telemetry, bounding box drawing & disk saving
├── config.py             # Centralized settings & hardware parameters
├── requirements.txt      # Python dependencies
│
├── frames_raw/           # Captured raw camera frames
├── frames_processed/     # Contrast-enhanced & standardized frames
├── results/              # Final annotated AI detection images
│
└── experiments/          # Research, experiments, and CLAHE parameter tuning
    └── clahe_comparison.py
```

---

## 🚀 Key Computer Vision Pipeline Steps

```
[ Camera (Webcam / ESP32-CAM) ]
               │
               ▼
[ Video Acquisition (camera.py) ]
  • DirectShow backend on Windows (eliminates startup delay)
  • Single-frame buffer to eliminate drone stream lag
               │
               ▼
[ Preprocessing (preprocessing.py) ]
  • LAB Color Space conversion
  • CLAHE applied strictly to L (Lightness) channel
  • Preserves natural colors without chromatic noise
  • Dimension standardization (640x640)
               │
               ▼
[ AI Model Inference (inference.py) ]
  • YOLOv8n / U-Net adapter interface
  • Standalone Mock fallback for offline verification
               │
               ▼
[ Visualization & Telemetry (visualization.py) ]
  • Real-time Moving Average FPS
  • Heads-Up Display (HUD) overlay
  • Triple-panel comparison dashboard
  • One-touch frame logging ([S] key)
```

---

## 🛠️ Installation & Setup (Windows)

### 1. Ensure Dependencies are Installed
From PowerShell or Command Prompt inside the `SkyForge-87` directory:
```bash
pip install -r requirements.txt
```

### 2. Run with Laptop Integrated Webcam (Default)
```bash
python main.py
```

### 3. Run with Command-Line Options
```bash
# Connect to an ESP32-CAM stream directly:
python main.py --source http://192.168.4.1/stream

# Launch with separate OpenCV windows instead of combined dashboard:
python main.py --view multi

# Start with custom YOLO weights:
python main.py --weights path/to/drone_best.pt
```

---

## 🎮 Real-Time Keyboard Controls

While the live video window is active:

| Key | Action | Description |
| :---: | :--- | :--- |
| **`Q`** or **`ESC`** | **Quit** | Safely stops video stream and closes all windows. |
| **`S`** | **Save Frame** | Saves the current raw, preprocessed, and AI result triplet into `frames_raw/`, `frames_processed/`, and `results/`. |
| **`C`** | **Toggle CLAHE** | Enables or disables CLAHE enhancement in real time for live demo comparisons. |
| **`M`** | **Toggle View Mode** | Switches between the **Combined Dashboard** and **Individual Windows**. |

---

## 🔬 CLAHE Contrast Enhancement: Why and How

### Why CLAHE over Standard Histogram Equalization (`cv2.equalizeHist`)?
1. **Global Equalization Flaw**: Global histogram equalization calculates one histogram for the entire image. For aerial drone cameras, this washes out the sky completely and blows up noise in dark ground shadows.
2. **Tile-Based Equalization**: CLAHE divides the frame into small grids (e.g. 8x8 tiles) and equalizes each locally.
3. **Contrast Limiting**: The `clipLimit` (set to `2.0`) prevents noise amplification in uniform regions (like sky or flat walls).

### Why the LAB Color Space?
Applying equalization to BGR channels directly produces harsh, unnatural color shifts (purple/green chromatic distortion). In **LAB**:
- **`L`** represents **Lightness** (Luminance).
- **`A`** and **`B`** represent chromatic color channels.

By isolating the **`L` channel**, applying CLAHE, and recombining with unchanged `A` and `B`, the drone obtains enhanced dynamic range while maintaining true-to-life colors.

### Run the CLAHE Experiment Script
To generate a comparative analysis figure for your project report or presentation:
```bash
python experiments/clahe_comparison.py
```
This script saves `clahe_experiment_comparison.jpg` into `results/`.

---

## 📡 Integrating the ESP32-CAM (Future Hardware Hand-off)

The codebase is 100% ready for ESP32-CAM integration without modifying code architecture:

1. Flash your ESP32-CAM board using the Arduino IDE example:  
   `File -> Examples -> ESP32 -> Camera -> CameraWebServer`
2. Connect your laptop to the ESP32 Access Point Wi-Fi (e.g. `ESP32-CAM-Drone`).
3. Note the IP address displayed in the Arduino Serial Monitor (typically `http://192.168.4.1/stream` or `http://192.168.1.xxx:81/stream`).
4. In `config.py`, update:
   ```python
   CAMERA_SOURCE = "http://192.168.4.1:81/stream"
   ```
   Or run directly from terminal:
   ```bash
   python main.py --source http://192.168.4.1:81/stream
   ```

---

## 🤝 Teammate Collaboration Guide (YOLOv8n / U-Net)

Your teammate developing the AI model only needs to provide:
1. **YOLOv8n**: Provide the trained weights file (e.g., `best.pt`). Place it in the `SkyForge-87` directory and set `YOLO_MODEL_PATH = "best.pt"` in `config.py`.
2. **U-Net / Custom PyTorch Model**: The `preprocessing.preprocess_frame()` function already produces a normalized float32 tensor of shape `(3, 640, 640)` scaled between `[0.0, 1.0]`. In `inference.py`, plug your PyTorch model into `load_ai_model()` and format detections into the standard dictionary:
   ```python
   [
       {
           "box": [x1, y1, x2, y2],
           "confidence": 0.85,
           "class_name": "landing_pad",
           "class_id": 0
       }
   ]
   ```

