# AI-Assisted ESP32 Tiny Drone with Camouflage Image Processing
### Team SkyForge-87 | BTech AIML Mini-Project

This repository contains the real-time computer vision and camouflage detection pipeline for the **AI-Assisted ESP32 Tiny Drone**, developed by Priyanshu (Vision-Pipeline Owner).

---

## 📁 Folder Structure

```text
miniproject aiml/
│
├── config.py            # Central configuration hub (SOURCE, MODEL, RESIZE, USE_CLAHE, EVERY_N)
├── pipeline.py          # Unified end-to-end vision runner with CLI, telemetry, and logging
├── preprocess.py        # Centralized preprocessing (320x240 resize + optional CLAHE on LAB L-channel)
├── stream.py            # FrameSource abstraction with 3-retry reconnect and FPS telemetry
├── heatmap.py           # Single-pass explainability heatmap overlay (COLORMAP_JET) & predict_with_prob()
├── predict.py           # U-Net camouflage segmentation model interface (teammate's model)
├── predict_person.py    # Plan B YOLOv8n person tracking wrapper (matching predict.py interface)
│
├── eval_clahe.py        # Quantitative benchmark across 12 CAMO test images at different CLAHE clips
├── analysis_clahe.py    # Statistical analysis of eval_results.csv (improved, worse, median/mean changes)
├── make_evidence.py     # Generates qualitative evaluation strips and pipeline results
│
├── test_preprocess.py   # Pytest: output shape (240, 320, 3), uint8, unchanged on CLAHE off
├── test_stream.py       # Pytest: folder reading, video writing, fast dead URL (<1s), missing file
├── test_pipeline.py     # Pytest: folder stream acquisition & mock predict_fn pipeline integration
├── test_heatmap.py      # Pytest: colormap blending, JET color dominance, and single-pass parity
├── test_yolo.py         # Pytest: YOLOv8n model loading, output shape, and confidence range
├── test_enhance.py      # Pytest: legacy enhance() verification
│
├── requirements.txt     # Pinned Python package dependencies (including lapx)
├── pytest.ini           # Pytest configuration ignoring external folders
├── .gitignore           # Ignores virtual environments, temporary results, weights, and videos
│
├── test_images/         # 12 CAMO evaluation images
├── test_masks/          # Matching ground-truth binary camouflage masks
├── evidence/            # Qualitative evidence images for project report and viva
│   ├── before_after/    # Side-by-side before/after pairs and 4-panel CLAHE comparison strips
│   └── results/         # 3-panel pipeline triptychs (Input | Annotated U-Net | Heatmap)
│
├── eval_results.csv     # Raw per-image IoU, Precision, Recall metrics across CLAHE clip limits
├── clahe_analysis.md    # Formatted statistical summary of CLAHE evaluation
├── run_summary.csv      # Log of completed benchmark runs with latency, FPS, and hardware specs
└── results_log.csv      # Snapshot metadata log recorded on pressing 'S'
```

> **IMPORTANT NOTE ON MODEL WEIGHTS:**  
> The trained U-Net model weights (`best_model.pth`, ~57 MB) and YOLOv8n weights (`yolov8n.pt`, ~6 MB) must be obtained directly from your teammate / project team repository before running inference.

---

## 🛠️ Installation

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Windows Command Prompt:
   .\.venv\Scripts\activate.bat
   ```

2. Install pinned dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run `pipeline.py`

`pipeline.py` supports flexible command-line arguments:

```text
Options:
  --source SOURCE       Input source: 0 (webcam), folder path, video path, or URL (default: test.mp4)
  --heatmap {on,off}    Enable JET explainability heatmap overlay (default: off)
  --bench BENCH         Number of frames to benchmark (default: 150)
  --save-raw            Save raw received frames to frames_raw/ with timestamp (survives Wi-Fi drops)
  --model {unet,yolo}   Model architecture: 'unet' (Camouflage) or 'yolo' (Plan B Person Tracking)
```

### Examples:

1. **Default Run (U-Net on test video without heatmap):**
   ```powershell
   python pipeline.py
   ```

2. **Benchmark U-Net with Single-Pass Explainability Heatmap:**
   ```powershell
   python pipeline.py --source test.mp4 --heatmap on --bench 150
   ```

3. **Benchmark Plan B YOLOv8n Person Tracking:**
   ```powershell
   python pipeline.py --source test.mp4 --model yolo --bench 150
   ```

4. **Live Laptop Webcam or ESP32-CAM Stream:**
   ```powershell
   # Laptop Webcam:
   python pipeline.py --source 0
   
   # ESP32-CAM MJPEG Stream (with raw frame saving for drop resilience):
   python pipeline.py --source http://192.168.4.1:81/stream --save-raw
   ```

### Keyboard Controls During Live Execution:
- **`S`** $\rightarrow$ Save the current annotated detection frame and activation heatmap to `results/`.
- **`ESC`** $\rightarrow$ Safely stop video acquisition, release the camera hardware, append run telemetry to `run_summary.csv`, and display the final performance summary.

---

## 🧪 Verification & Unit Tests

Run all unit tests with `pytest`:

```powershell
pytest -v
```

This validates:
- `test_enhance.py`: Resolution standardization (320x240) and CLAHE preservation of chroma.
- `test_stream.py`: FrameSource behavior on video files, image folders, and broken network streams.
- `test_heatmap.py`: Heatmap blending, JET color dominance, and single-pass `predict_with_prob()` output parity with `predict()`.
- `test_yolo.py`: YOLOv8n Plan B wrapper loading, bounding box annotation, and confidence output.

---

## 📊 Evaluation & Evidence Generation

1. **Run Quantitative CLAHE Evaluation Benchmark:**
   ```powershell
   python eval_clahe.py
   ```
   Computes IoU, Precision, and Recall across Plain, CLAHE 1.0, CLAHE 2.0, and CLAHE 4.0, saving to `eval_results.csv`.

2. **Generate Quantitative Statistical Analysis:**
   ```powershell
   python analysis_clahe.py
   ```
   Parses `eval_results.csv` and outputs `clahe_analysis.md`.

3. **Generate Qualitative Evidence Images:**
   ```powershell
   python make_evidence.py
   ```
   Produces before/after pairs, 4-panel strips, and 3-panel pipeline result images inside `evidence/`.
