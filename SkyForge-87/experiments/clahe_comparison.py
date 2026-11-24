"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Experiment: clahe_comparison.py
Description: Comparative Study of Global Histogram Equalization vs CLAHE.
==============================================================================
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Ensure parent directory is in sys.path to import config and preprocessing
PARENT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PARENT_DIR))

import config
from preprocessing import apply_clahe


def apply_global_equalization(frame: np.ndarray) -> np.ndarray:
    """
    Apply standard global histogram equalization on the Y channel (YCrCb).
    This serves as the baseline comparison against CLAHE.
    """
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    merged = cv2.merge([y_eq, cr, cb])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def run_clahe_experiment(image_path: str = None) -> Path:
    """
    Generate a 5-panel comparative study showing:
    1. Original Frame
    2. Global Histogram Equalization (Over-amplifies noise & washes out highlights)
    3. CLAHE with Clip Limit 1.0 (Mild contrast enhancement)
    4. CLAHE with Clip Limit 2.0 (Balanced, recommended for drone cameras)
    5. CLAHE with Clip Limit 4.0 (Aggressive contrast enhancement)

    :param image_path: Optional path to an image. If None, captures 1 frame from webcam or generates test frame.
    :return: Path to saved comparison image in results/.
    """
    print("[Experiment] Starting CLAHE parameter tuning experiment...")

    frame = None
    if image_path and Path(image_path).exists():
        print(f"[Experiment] Loading input image from: {image_path}")
        frame = cv2.imread(image_path)

    if frame is None:
        # Check if any raw frame exists in frames_raw/
        raw_files = list(config.DIR_RAW.glob("*.jpg"))
        if raw_files:
            print(f"[Experiment] Found saved raw frame: {raw_files[0]}")
            frame = cv2.imread(str(raw_files[0]))

    if frame is None:
        # Try capturing one frame from webcam
        print("[Experiment] Attempting to capture a single frame from webcam...")
        try:
            from camera import initialize_camera, read_frame, release_camera
            cap = initialize_camera(source=config.CAMERA_SOURCE)
            ret, captured = read_frame(cap)
            release_camera(cap)
            if ret and captured is not None:
                frame = captured
        except Exception:
            frame = None

    if frame is None:
        # Fallback: create a synthetic low-contrast simulated aerial gradient image
        print("[Experiment] Generating synthetic low-contrast test image...")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for r in range(480):
            val = int(40 + (r / 480.0) * 80)
            frame[r, :, 0] = val
            frame[r, :, 1] = int(val * 1.1)
            frame[r, :, 2] = int(val * 0.9)
        # Add simulated terrain shapes
        cv2.circle(frame, (320, 240), 90, (70, 95, 60), -1)
        cv2.rectangle(frame, (100, 100), (220, 200), (90, 80, 75), -1)

    # Resize base image to standard 360px height
    h, w = frame.shape[:2]
    target_h = 360
    target_w = int(w * (target_h / h))
    base = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # 1. Original
    img_orig = base.copy()

    # 2. Global Equalization
    img_global = apply_global_equalization(base)

    # 3. CLAHE Clip Limit 1.0
    img_clahe_1 = apply_clahe(base, clip_limit=1.0, tile_grid_size=(8, 8))

    # 4. CLAHE Clip Limit 2.0 (Recommended)
    img_clahe_2 = apply_clahe(base, clip_limit=2.0, tile_grid_size=(8, 8))

    # 5. CLAHE Clip Limit 4.0
    img_clahe_4 = apply_clahe(base, clip_limit=4.0, tile_grid_size=(8, 8))

    # Helper function to annotate panel with title and notes
    def annotate_panel(img, title, subtitle):
        canvas = img.copy()
        # Top banner
        cv2.rectangle(canvas, (0, 0), (target_w, 48), (25, 25, 25), -1)
        cv2.putText(canvas, title, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, subtitle, (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        return canvas

    p1 = annotate_panel(img_orig, "1. Original Frame", "Raw sensor exposure")
    p2 = annotate_panel(img_global, "2. Global EqualizeHist", "Over-amplifies noise")
    p3 = annotate_panel(img_clahe_1, "3. CLAHE (Clip=1.0)", "Mild local enhancement")
    p4 = annotate_panel(img_clahe_2, "4. CLAHE (Clip=2.0) [RECOMMENDED]", "Optimal dynamic range")
    p5 = annotate_panel(img_clahe_4, "5. CLAHE (Clip=4.0)", "High contrast / noisy")

    # Combine into 2 rows: Row 1 (Original, Global, CLAHE 1.0), Row 2 (CLAHE 2.0, CLAHE 4.0, Blank/Legend)
    row1 = np.hstack([p1, p2, p3])

    # For row 2, create a summary card
    summary_card = np.zeros_like(p1)
    cv2.rectangle(summary_card, (0, 0), (target_w, 48), (25, 25, 25), -1)
    cv2.putText(summary_card, "CONCLUSION FOR DRONE", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    lines = [
        "Team SkyForge-87 Findings:",
        "- Global EqualizeHist causes",
        "  severe washout in skies.",
        "- CLAHE in LAB space isolates",
        "  Lightness from Chroma.",
        "- ClipLimit=2.0 prevents noise",
        "  in low-cost OV2640 sensors."
    ]
    y_pos = 75
    for line in lines:
        cv2.putText(summary_card, line, (12, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        y_pos += 28

    row2 = np.hstack([p4, p5, summary_card])
    grid = np.vstack([row1, row2])

    output_file = config.DIR_RESULTS / "clahe_experiment_comparison.jpg"
    cv2.imwrite(str(output_file), grid)
    print(f"[Experiment Complete] Comparison report saved to: {output_file}")
    return output_file


if __name__ == "__main__":
    run_clahe_experiment()

