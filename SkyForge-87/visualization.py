"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: visualization.py
Description: Visual Telemetry HUD, Detection Annotation, and Frame Saving.
==============================================================================
"""

import time
from datetime import datetime
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
import config


def get_class_color(class_id: int) -> Tuple[int, int, int]:
    """
    Generate a distinct, consistent BGR color for different object classes.
    """
    palette = [
        (0, 255, 0),     # Bright Green (e.g. Landing Pad / Safe Zone)
        (0, 165, 255),   # Orange (e.g. Obstacle / Warning)
        (255, 255, 0),   # Cyan (e.g. Human / Target)
        (0, 200, 255),   # Amber
        (255, 0, 128),   # Magenta
        (0, 255, 255),   # Yellow
    ]
    return palette[class_id % len(palette)]


def draw_detections(frame: np.ndarray,
                    detections: List[Dict[str, Any]],
                    conf_threshold: float = config.CONFIDENCE_THRESHOLD) -> np.ndarray:
    """
    Draw sleek bounding boxes, class labels, and confidence percentages.

    :param frame: BGR image on which to draw.
    :param detections: List of detection dicts with keys: 'box', 'confidence', 'class_name', 'class_id'.
    :param conf_threshold: Minimum confidence to draw.
    :return: Annotated BGR frame.
    """
    annotated = frame.copy()

    for det in detections:
        conf = det["confidence"]
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = det["box"]
        class_name = det.get("class_name", "object")
        class_id = det.get("class_id", 0)
        color = get_class_color(class_id)

        # 1. Draw main bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # 2. Draw drone-style corner accents
        corner_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
        if corner_len > 0:
            # Top-left corner
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, 4)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, 4)
            # Top-right corner
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, 4)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, 4)
            # Bottom-left corner
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, 4)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, 4)
            # Bottom-right corner
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, 4)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, 4)

        # 3. Label tag with solid background for clear readability
        label_text = f"{class_name.upper()} {int(conf * 100)}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        tag_y1 = max(0, y1 - text_h - 8)
        tag_y2 = y1

        cv2.rectangle(annotated, (x1, tag_y1), (x1 + text_w + 10, tag_y2), color, -1)
        # Draw text in black or dark gray on bright tag
        cv2.putText(annotated, label_text, (x1 + 5, y1 - 4),
                    font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)

    return annotated


def draw_telemetry_hud(frame: np.ndarray,
                       fps: float,
                       frame_count: int,
                       source_info: str,
                       clahe_active: bool,
                       save_notification_text: str = "") -> np.ndarray:
    """
    Overlay a professional drone Heads-Up Display (HUD) with real-time telemetry.

    :param frame: Input BGR image.
    :param fps: Measured real-time frames per second.
    :param frame_count: Cumulative processed frame counter.
    :param source_info: Active camera source string.
    :param clahe_active: Whether CLAHE enhancement is currently active.
    :param save_notification_text: Temporary status message (e.g. "Saved frame #10").
    :return: Frame with HUD overlay.
    """
    hud_frame = frame.copy()
    h, w = hud_frame.shape[:2]

    # --- Top Banner Background ---
    banner_height = 36
    cv2.rectangle(hud_frame, (0, 0), (w, banner_height), (20, 20, 20), -1)
    cv2.line(hud_frame, (0, banner_height), (w, banner_height), (0, 165, 255), 1)

    # --- Title & Team Name ---
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(hud_frame, "SkyForge-87 | Drone CV Subsystem", (10, 23),
                font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # --- FPS Counter with Color Grading ---
    # Green >= 25 FPS, Yellow 15-24 FPS, Red < 15 FPS
    if fps >= 25.0:
        fps_color = (0, 255, 0)
    elif fps >= 15.0:
        fps_color = (0, 255, 255)
    else:
        fps_color = (0, 0, 255)

    fps_text = f"FPS: {fps:4.1f}"
    cv2.putText(hud_frame, fps_text, (w - 110, 23),
                font, 0.55, fps_color, 2, cv2.LINE_AA)

    # --- Bottom Status Strip ---
    bottom_y = h - 10
    # CLAHE status badge
    clahe_str = "CLAHE: ON (LAB)" if clahe_active else "CLAHE: OFF"
    clahe_badge_color = (0, 255, 0) if clahe_active else (140, 140, 140)
    cv2.putText(hud_frame, clahe_str, (10, bottom_y),
                font, 0.45, clahe_badge_color, 1, cv2.LINE_AA)

    # Keyboard Controls Guide
    controls_str = "[Q] Quit  [S] Save Frame  [C] Toggle CLAHE  [M] View Mode"
    cv2.putText(hud_frame, controls_str, (w - 470, bottom_y),
                font, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    # Save Notification Toast (if active)
    if save_notification_text:
        cv2.rectangle(hud_frame, (w // 2 - 140, 45), (w // 2 + 140, 75), (0, 180, 0), -1)
        cv2.putText(hud_frame, save_notification_text, (w // 2 - 120, 66),
                    font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return hud_frame


def create_dashboard_view(raw_frame: np.ndarray,
                          processed_frame: np.ndarray,
                          result_frame: np.ndarray,
                          panel_height: int = 360) -> np.ndarray:
    """
    Combine the 3 stages into a single horizontal comparison dashboard:
    [ Raw Frame ] -> [ CLAHE Enhanced ] -> [ AI Detection ]

    This provides a comprehensive visual demonstration for project evaluations.

    :param raw_frame: Original image captured from camera.
    :param processed_frame: Resized & CLAHE contrast-enhanced image.
    :param result_frame: AI annotated frame.
    :param panel_height: Standardized height for all panels in pixels.
    :return: A single horizontal dashboard image.
    """
    # Helper to resize keeping aspect ratio to panel_height
    def resize_to_height(img, target_h):
        h, w = img.shape[:2]
        new_w = int(w * (target_h / h))
        return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

    p1 = resize_to_height(raw_frame, panel_height)
    p2 = resize_to_height(processed_frame, panel_height)
    p3 = resize_to_height(result_frame, panel_height)

    # Helper to add a clean label header to each panel
    def add_header(img, title):
        labeled = img.copy()
        cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 26), (30, 30, 30), -1)
        cv2.putText(labeled, title, (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return labeled

    p1_labeled = add_header(p1, "STAGE 1: Raw Camera Frame")
    p2_labeled = add_header(p2, "STAGE 2: CLAHE Preprocessed (LAB)")
    p3_labeled = add_header(p3, "STAGE 3: AI Inference Detection")

    # Stack panels horizontally
    dashboard = np.hstack([p1_labeled, p2_labeled, p3_labeled])
    return dashboard


def save_pipeline_results(raw_frame: np.ndarray,
                          processed_frame: np.ndarray,
                          result_frame: np.ndarray,
                          prefix: str = "drone") -> Dict[str, str]:
    """
    Save the current raw, preprocessed, and AI detection frames to their respective directories.

    Directories:
    - frames_raw/
    - frames_processed/
    - results/

    :param raw_frame: Raw frame.
    :param processed_frame: Preprocessed frame.
    :param result_frame: Annotated result frame.
    :param prefix: Filename prefix.
    :return: Dictionary containing file paths of saved images.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    filename = f"{prefix}_{timestamp}.jpg"

    raw_path = config.DIR_RAW / f"raw_{filename}"
    proc_path = config.DIR_PROCESSED / f"proc_{filename}"
    res_path = config.DIR_RESULTS / f"res_{filename}"

    cv2.imwrite(str(raw_path), raw_frame)
    cv2.imwrite(str(proc_path), processed_frame)
    cv2.imwrite(str(res_path), result_frame)

    print(f"[Storage] Saved frame triplet with timestamp '{timestamp}'")
    return {
        "raw": str(raw_path),
        "processed": str(proc_path),
        "result": str(res_path)
    }

