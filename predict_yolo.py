"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone with Camouflage Image Processing
Module: predict_yolo.py
Description: Plan B Model Wrapper for YOLOv8n Person Tracking.
             Matches teammate's day1.py parameters:
             - classes=[0] (Person class only)
             - conf=0.4
             - imgsz=320
             - persist=True
             Returns (annotated_frame, confidence) where confidence is the
             maximum confidence among detected persons (or 0.0 if none detected).
==============================================================================
"""

from typing import Tuple, Optional
import os
import numpy as np
from ultralytics import YOLO

_model: Optional[YOLO] = None


def load_model(path: str = "yolov8n.pt"):
    """
    Load YOLOv8 model weights from file.
    """
    global _model
    _model = YOLO(path)


def predict(frame: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Run YOLOv8n person detection and tracking on a single frame.

    :param frame: Input BGR image (H, W, 3).
    :return: (annotated_frame, confidence)
             annotated_frame: Frame with YOLO bounding boxes and tracking IDs.
             confidence: Highest person detection confidence score in [0.0, 1.0],
                         or 0.0 if no persons are detected.
    """
    global _model
    if _model is None:
        load_model("yolov8n.pt")

    results = _model.track(
        frame,
        classes=[0],       # 0 = Person class in COCO dataset
        conf=0.4,          # Confidence threshold matching day1.py
        persist=True,      # Track persistence across frames
        imgsz=320,         # Drone inference resolution matching day1.py
        verbose=False      # Suppress verbose terminal outputs
    )

    res = results[0]
    annotated_frame = res.plot()

    # Extract maximum detection confidence for person class
    if res.boxes is not None and len(res.boxes) > 0 and len(res.boxes.conf) > 0:
        conf = float(res.boxes.conf.max().item())
    else:
        conf = 0.0

    return annotated_frame, conf
