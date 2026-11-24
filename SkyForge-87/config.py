"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: config.py
Description: Centralized Configuration for the Computer Vision Pipeline.
==============================================================================
"""

import sys
from pathlib import Path

# ------------------------------------------------------------------------------
# 1. Project Directory Paths (Cross-Platform & Windows Safe)
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Directory for storing raw frames from camera
DIR_RAW = BASE_DIR / "frames_raw"

# Directory for storing resized & CLAHE preprocessed frames
DIR_PROCESSED = BASE_DIR / "frames_processed"

# Directory for storing final annotated AI detection results
DIR_RESULTS = BASE_DIR / "results"

# Directory for experiments and algorithm tuning scripts
DIR_EXPERIMENTS = BASE_DIR / "experiments"

# Create directories automatically if they do not exist
for folder in [DIR_RAW, DIR_PROCESSED, DIR_RESULTS, DIR_EXPERIMENTS]:
    folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 2. Camera & Video Stream Settings
# ------------------------------------------------------------------------------
# Default Camera Source:
# - Integer (e.g. 0): Uses the laptop integrated/USB webcam.
# - String (e.g. "http://192.168.4.1/stream"): ESP32-CAM MJPEG/HTTP stream.
CAMERA_SOURCE = 0

# Optional example for ESP32-CAM stream:
# CAMERA_SOURCE = "http://192.168.4.1:81/stream"

# Input frame resolution requested from camera hardware
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
TARGET_FPS = 30

# Buffer size for OpenCV VideoCapture (1 eliminates buffering lag in drone streams)
BUFFER_SIZE = 1

# ------------------------------------------------------------------------------
# 3. Image Preprocessing & CLAHE Settings
# ------------------------------------------------------------------------------
# Standard input dimensions for AI model inference (width, height)
# (YOLOv8 default is 640x640; U-Net typically uses 256x256 or 320x320)
TARGET_WIDTH = 640
TARGET_HEIGHT = 640
TARGET_SIZE = (TARGET_WIDTH, TARGET_HEIGHT)

# Contrast Limited Adaptive Histogram Equalization (CLAHE) settings:
# - clip_limit: Threshold for contrast limiting. Higher values increase contrast
#   but might amplify noise. 2.0 to 3.0 is optimal for drone cameras.
# - tile_grid_size: Neighborhood tile size for local histogram equalization (8x8 typical).
ENABLE_CLAHE = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Optional Gaussian blur denoising for low-cost drone sensors (e.g., OV2640)
ENABLE_DENOISE = False
DENOISE_KERNEL_SIZE = (3, 3)

# ------------------------------------------------------------------------------
# 4. AI Inference Model Settings (Teammate Interface)
# ------------------------------------------------------------------------------
# Model selection:
# - "yolo": Use Ultralytics YOLOv8n object detection (recommended).
# - "opencv": Use OpenCV computer vision detector (no weights needed).
# - "auto": Automatically use YOLOv8n if available; fallback to OpenCV.
MODEL_MODE = "auto"

# Model weights path (absolute path to yolov8n.pt inside project directory)
YOLO_MODEL_PATH = str(BASE_DIR / "yolov8n.pt")

# Confidence threshold for detections (0.0 to 1.0)
CONFIDENCE_THRESHOLD = 0.35

# Target classes to monitor (None = detect all standard COCO classes like person, phone, bottle, etc.)
# Example for drone obstacle/landing: ["person", "car", "chair", "airplane"]
TARGET_CLASSES = None

# ------------------------------------------------------------------------------
# 5. UI, Visualization & Keyboard Controls
# ------------------------------------------------------------------------------
# Display mode:
# - "dashboard": Side-by-side single window showing Raw -> Preprocessed -> AI Detection.
# - "multi": Separate OpenCV windows for each stage.
DEFAULT_VIEW_MODE = "dashboard"

# Window Titles
WINDOW_TITLE_DASHBOARD = "SkyForge-87 Drone CV Pipeline (Raw | Preprocessed | AI Result)"
WINDOW_TITLE_RAW = "SkyForge-87 | Raw Camera Feed"
WINDOW_TITLE_PREPROCESSED = "SkyForge-87 | CLAHE Preprocessed"
WINDOW_TITLE_RESULTS = "SkyForge-87 | AI Detection Results"

# Keyboard Shortcuts
KEY_QUIT = ord('q')            # Quit application
KEY_SAVE_FRAME = ord('s')      # Save current batch of frames to disk
KEY_TOGGLE_CLAHE = ord('c')    # Toggle CLAHE on/off in real-time
KEY_TOGGLE_VIEW = ord('m')     # Toggle between dashboard and multi-window views

# Color Palette (BGR format for OpenCV)
COLOR_GREEN = (0, 255, 0)
COLOR_CYAN = (255, 255, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK_GRAY = (40, 40, 40)

