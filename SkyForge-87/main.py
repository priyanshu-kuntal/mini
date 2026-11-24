"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: main.py
Description: Main Computer Vision Pipeline Runner.
Orchestrates: Acquisition -> CLAHE Preprocessing -> AI Inference -> Visualization.
==============================================================================
"""

import sys
import time
import argparse
from pathlib import Path
import cv2

# Project Modules
import config
from camera import initialize_camera, read_frame, release_camera, get_source_description
from preprocessing import preprocess_frame
from inference import load_ai_model
from visualization import (
    draw_detections,
    draw_telemetry_hud,
    create_dashboard_view,
    save_pipeline_results
)


def parse_arguments():
    """
    Parse optional command-line arguments for flexible execution.
    Allows easy switching to ESP32-CAM without changing code files.
    """
    parser = argparse.ArgumentParser(
        description="Team SkyForge-87: Drone Computer Vision Pipeline"
    )
    parser.add_argument(
        "--source",
        default=config.CAMERA_SOURCE,
        help="Video source: integer index for laptop webcam (e.g. 0) or URL for ESP32-CAM stream (e.g. http://192.168.4.1/stream)"
    )
    parser.add_argument(
        "--view",
        choices=["dashboard", "multi"],
        default=config.DEFAULT_VIEW_MODE,
        help="Display layout: 'dashboard' (single combined window) or 'multi' (individual windows)"
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Start with CLAHE contrast enhancement disabled"
    )
    parser.add_argument(
        "--weights",
        default=config.YOLO_MODEL_PATH,
        help="Path to YOLOv8 weights file (e.g. yolov8n.pt or custom trained weights)"
    )
    return parser.parse_args()


def run_pipeline(source=config.CAMERA_SOURCE,
                 view_mode=config.DEFAULT_VIEW_MODE,
                 enable_clahe=config.ENABLE_CLAHE,
                 weights_path=config.YOLO_MODEL_PATH):
    """
    Main real-time computer vision execution loop.

    :param source: Webcam index (int) or ESP32-CAM stream URL (str).
    :param view_mode: 'dashboard' (recommended) or 'multi'.
    :param enable_clahe: Initial state of CLAHE contrast enhancement.
    :param weights_path: Path to AI model weights.
    """
    # Convert numeric string to integer if user passed e.g. "0"
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    source_desc = get_source_description(source)
    print("=" * 70)
    print("   TEAM SKYFORGE-87 | AI-ASSISTED ESP32 TINY DRONE PIPELINE   ")
    print("=" * 70)
    print(f"[*] Video Source       : {source_desc}")
    print(f"[*] Target Resolution  : {config.TARGET_WIDTH}x{config.TARGET_HEIGHT}")
    print(f"[*] CLAHE Enhancement  : {'ENABLED (LAB Space)' if enable_clahe else 'DISABLED'}")
    print(f"[*] View Mode          : {view_mode.upper()}")
    print("-" * 70)
    print("KEYBOARD CONTROLS:")
    print("  [Q] or [ESC] -> Quit application safely")
    print("  [S]          -> Save current Raw, Processed, and AI Result frames")
    print("  [C]          -> Toggle CLAHE contrast enhancement on/off")
    print("  [M]          -> Toggle between Dashboard and Separate windows")
    print("=" * 70)

    # --------------------------------------------------------------------------
    # 1. Initialize Hardware Camera & AI Model
    # --------------------------------------------------------------------------
    cap = None
    try:
        cap = initialize_camera(source=source)
    except Exception as exc:
        print(f"\n[FATAL ERROR] Camera initialization failed: {exc}")
        return

    # Load AI Inference Model (YOLOv8 or Mock fallback)
    ai_model = load_ai_model(mode=config.MODEL_MODE, model_path=weights_path)

    # --------------------------------------------------------------------------
    # 2. Main Processing Loop
    # --------------------------------------------------------------------------
    frame_count = 0
    fps = 0.0
    prev_time = time.time()
    save_toast_text = ""
    save_toast_timer = 0

    try:
        while True:
            loop_start = time.time()

            # --- Step A: Video Frame Acquisition ---
            success, raw_frame = read_frame(cap)
            if not success or raw_frame is None:
                print("[Pipeline Warning] Waiting for video frame from camera stream...")
                time.sleep(0.05)
                continue

            frame_count += 1

            # --- Step B: Preprocessing (Resizing + CLAHE) ---
            prep_result = preprocess_frame(
                raw_frame,
                target_size=config.TARGET_SIZE,
                enable_clahe=enable_clahe,
                enable_denoise=config.ENABLE_DENOISE
            )
            processed_frame = prep_result["processed_bgr"]

            # --- Step C: AI Model Inference ---
            # Pass the contrast-enhanced, standardized frame to AI model
            detections = ai_model.predict(
                processed_frame,
                conf_threshold=config.CONFIDENCE_THRESHOLD
            )

            # --- Step D: Visualization & Annotation ---
            annotated_frame = draw_detections(
                processed_frame,
                detections,
                conf_threshold=config.CONFIDENCE_THRESHOLD
            )

            # Calculate Moving Average FPS for smooth HUD display
            dt = time.time() - loop_start
            current_fps = 1.0 / dt if dt > 0 else 30.0
            fps = 0.90 * fps + 0.10 * current_fps if fps > 0 else current_fps

            # Manage Save Notification Toast display (lasts ~30 frames)
            if save_toast_timer > 0:
                save_toast_timer -= 1
            else:
                save_toast_text = ""

            # Apply drone HUD telemetry overlay onto detection result
            result_with_hud = draw_telemetry_hud(
                annotated_frame,
                fps=fps,
                frame_count=frame_count,
                source_info=source_desc,
                clahe_active=enable_clahe,
                save_notification_text=save_toast_text
            )

            # --- Step E: Display Output ---
            if view_mode == "dashboard":
                dashboard = create_dashboard_view(
                    raw_frame=raw_frame,
                    processed_frame=processed_frame,
                    result_frame=result_with_hud,
                    panel_height=360
                )
                cv2.imshow(config.WINDOW_TITLE_DASHBOARD, dashboard)
            else:
                # Multi-window mode: close dashboard window if open
                cv2.destroyWindow(config.WINDOW_TITLE_DASHBOARD)
                cv2.imshow(config.WINDOW_TITLE_RAW, raw_frame)
                cv2.imshow(config.WINDOW_TITLE_PREPROCESSED, processed_frame)
                cv2.imshow(config.WINDOW_TITLE_RESULTS, result_with_hud)

            # --- Step F: User Input & Key Handling ---
            key = cv2.waitKey(1) & 0xFF

            # [Q] or [ESC]: Exit
            if key in (config.KEY_QUIT, 27):
                print("\n[Pipeline] Exit requested by user. Shutting down...")
                break

            # [S]: Save current frame triplet
            elif key == config.KEY_SAVE_FRAME:
                saved = save_pipeline_results(raw_frame, processed_frame, result_with_hud)
                save_toast_text = f"FRAME #{frame_count} SAVED TO DISK!"
                save_toast_timer = 25  # display for 25 loop iterations

            # [C]: Toggle CLAHE enhancement
            elif key == config.KEY_TOGGLE_CLAHE:
                enable_clahe = not enable_clahe
                state_str = "ENABLED" if enable_clahe else "DISABLED"
                print(f"[Pipeline] CLAHE Contrast Enhancement: {state_str}")

            # [M]: Toggle View Mode (Dashboard vs Separate Windows)
            elif key == config.KEY_TOGGLE_VIEW:
                view_mode = "multi" if view_mode == "dashboard" else "dashboard"
                cv2.destroyAllWindows()
                print(f"[Pipeline] View mode changed to: {view_mode.upper()}")

    except KeyboardInterrupt:
        print("\n[Pipeline] Interrupted via Keyboard (Ctrl+C).")

    finally:
        # Graceful hardware release
        release_camera(cap)
        print("[Pipeline] System halted safely.")


def main():
    """Application entrypoint."""
    args = parse_arguments()
    run_pipeline(
        source=args.source,
        view_mode=args.view,
        enable_clahe=not args.no_clahe,
        weights_path=args.weights
    )


if __name__ == "__main__":
    main()

