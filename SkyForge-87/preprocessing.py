"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: preprocessing.py
Description: Image Preprocessing Pipeline using OpenCV, Resizing, and CLAHE.
==============================================================================
"""

from typing import Tuple, Dict, Any
import cv2
import numpy as np
import config


def resize_frame(frame: np.ndarray,
                 target_size: Tuple[int, int] = config.TARGET_SIZE,
                 interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """
    Resize the input frame to the standardized resolution required by the AI model.

    Why resizing is critical for an ESP32 Drone:
    1. Standardizes dimensions: Neural network models (YOLOv8, U-Net) require fixed
       input tensor shapes.
    2. Real-Time FPS: Resizing from raw stream dimensions down to standard inference
       resolution reduces computational workload, keeping frame rates high.

    :param frame: Input BGR image (H, W, C).
    :param target_size: Desired output (width, height) tuple.
    :param interpolation: OpenCV interpolation flag (e.g. cv2.INTER_LINEAR or cv2.INTER_AREA).
    :return: Resized BGR image.
    """
    if frame is None or frame.size == 0:
        raise ValueError("[Preprocessing Error] Input frame is empty or None.")

    target_w, target_h = target_size
    current_h, current_w = frame.shape[:2]

    # If the frame already matches target dimensions, skip resizing
    if (current_w, current_h) == (target_w, target_h):
        return frame

    # Choose optimal interpolation: INTER_AREA is best for shrinking; INTER_LINEAR for enlarging
    if target_w < current_w or target_h < current_h:
        actual_interpolation = cv2.INTER_AREA
    else:
        actual_interpolation = interpolation

    resized = cv2.resize(frame, (target_w, target_h), interpolation=actual_interpolation)
    return resized


def apply_clahe(frame: np.ndarray,
                clip_limit: float = config.CLAHE_CLIP_LIMIT,
                tile_grid_size: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L-channel
    in the LAB color space.

    Computer Vision Theory & Engineering Insight:
    - Why not Global Histogram Equalization (cv2.equalizeHist)?
      Global equalization calculates one histogram for the whole frame. In aerial
      drone footage, this causes bright skies to be completely washed out and
      amplifies high-frequency noise in shadowed terrain.
    - Why CLAHE?
      CLAHE divides the image into small contextual regions ('tiles', e.g., 8x8).
      It computes the histogram locally, clips contrast amplification at 'clip_limit'
      to prevent noise explosion, and applies bilinear interpolation across boundaries
      to prevent grid artifacts.
    - Why in LAB Color Space instead of BGR?
      Applying equalization directly to B, G, R channels independently distorts
      chrominance (causing intense color shifts and purple/green color noise).
      In LAB space:
        * L = Lightness (Luminance)
        * A = Green to Red
        * B = Blue to Yellow
      By applying CLAHE ONLY to the L-channel, we enhance dynamic range and shadow
      visibility while preserving 100% of the natural colors!

    :param frame: Input BGR image.
    :param clip_limit: Threshold for contrast clipping (e.g., 2.0).
    :param tile_grid_size: Tuple (tiles_x, tiles_y) for local equalization grid (e.g., 8x8).
    :return: Contrast-enhanced BGR image.
    """
    if frame is None or frame.size == 0:
        raise ValueError("[Preprocessing Error] Input frame is empty or None.")

    # Step 1: Convert BGR to LAB color space
    lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    # Step 2: Split into L, A, and B channels
    l_channel, a_channel, b_channel = cv2.split(lab_frame)

    # Step 3: Create the OpenCV CLAHE object
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    # Step 4: Equalize only the Lightness (L) channel
    enhanced_l = clahe.apply(l_channel)

    # Step 5: Merge enhanced L-channel with unmodified A and B color channels
    enhanced_lab = cv2.merge([enhanced_l, a_channel, b_channel])

    # Step 6: Convert back to BGR for display and AI inference
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    return enhanced_bgr


def reduce_noise(frame: np.ndarray,
                 kernel_size: Tuple[int, int] = config.DENOISE_KERNEL_SIZE) -> np.ndarray:
    """
    Lightweight Gaussian blur for smoothing high-frequency camera sensor noise.
    Helpful for tiny CMOS sensors (e.g., ESP32 OV2640) under low-light conditions.

    :param frame: Input BGR image.
    :param kernel_size: Gaussian kernel size (odd integers, e.g. (3, 3)).
    :return: Denoised BGR image.
    """
    return cv2.GaussianBlur(frame, kernel_size, 0)


def preprocess_frame(frame: np.ndarray,
                     target_size: Tuple[int, int] = config.TARGET_SIZE,
                     enable_clahe: bool = config.ENABLE_CLAHE,
                     enable_denoise: bool = config.ENABLE_DENOISE) -> Dict[str, Any]:
    """
    Execute the complete preprocessing pipeline on an acquired video frame.

    Pipeline Steps:
    1. Validation check.
    2. Optional Denoising (Gaussian Filter).
    3. CLAHE Contrast Enhancement (LAB space).
    4. Dimension Standardization (Resizing).
    5. Normalization for downstream Deep Learning models (0.0 to 1.0 float32).

    :param frame: Raw input BGR frame from camera.
    :param target_size: Desired output resolution (width, height).
    :param enable_clahe: Boolean flag to activate or bypass CLAHE.
    :param enable_denoise: Boolean flag for Gaussian noise filter.
    :return: Dictionary containing:
             - "processed_bgr": Contrast-enhanced resized BGR image for display & YOLOv8.
             - "normalized_tensor": Transposed (C, H, W) float32 array scaled to [0, 1] for U-Net/PyTorch.
             - "clahe_applied": Boolean indicating if CLAHE was applied.
    """
    if frame is None or frame.size == 0:
        return {"processed_bgr": None, "normalized_tensor": None, "clahe_applied": False}

    current = frame.copy()

    # Step 1: Denoise if enabled
    if enable_denoise:
        current = reduce_noise(current)

    # Step 2: Apply CLAHE if enabled
    clahe_applied = False
    if enable_clahe:
        current = apply_clahe(current,
                              clip_limit=config.CLAHE_CLIP_LIMIT,
                              tile_grid_size=config.CLAHE_TILE_GRID_SIZE)
        clahe_applied = True

    # Step 3: Resize to standardized model input dimensions
    resized_bgr = resize_frame(current, target_size=target_size)

    # Step 4: Prepare normalized tensor representation for teammate's model
    # Convert BGR -> RGB, scale uint8 [0, 255] -> float32 [0.0, 1.0], transpose (H, W, C) -> (C, H, W)
    rgb_image = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    normalized = (rgb_image.astype(np.float32) / 255.0).transpose(2, 0, 1)

    return {
        "processed_bgr": resized_bgr,
        "normalized_tensor": normalized,
        "clahe_applied": clahe_applied
    }


# ------------------------------------------------------------------------------
# Quick Standalone Test (Runs only when executing: python preprocessing.py)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing preprocessing module standalone...")
    # Create a synthetic test gradient image
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(480):
        dummy_img[i, :, :] = int((i / 480) * 180)  # low-contrast dark gradient

    result = preprocess_frame(dummy_img, target_size=(640, 640), enable_clahe=True)
    processed = result["processed_bgr"]
    print(f"Original shape: {dummy_img.shape} -> Processed shape: {processed.shape}")
    print(f"Normalized tensor shape: {result['normalized_tensor'].shape}, range: [{result['normalized_tensor'].min():.2f}, {result['normalized_tensor'].max():.2f}]")
    print("Preprocessing module test passed!")

