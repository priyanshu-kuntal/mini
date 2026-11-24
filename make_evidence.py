"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone with Camouflage Image Processing
Script: make_evidence.py
Description: Generates qualitative evidence images for project report and viva:
  1. 5 Side-by-side Before/After pairs (Original 320x240 | CLAHE 2.0 Enhanced)
     saved to evidence/before_after/
  2. 2 Four-panel CLAHE comparison strips (Plain | CLAHE 1.0 | CLAHE 2.0 | CLAHE 4.0)
     saved to evidence/before_after/
  3. 3 Three-panel vision pipeline results (Input | Annotated U-Net | Heatmap)
     saved to evidence/results/
==============================================================================
"""

import os
import cv2
import numpy as np
import predict as pred_mod
from preprocess import enhance
from heatmap import overlay_heatmap, predict_with_prob


def draw_label(img: np.ndarray, text: str, pos=(10, 24)) -> np.ndarray:
    """Draw high-contrast text label (white text with black border) on image."""
    canvas = img.copy()
    cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_img_dir = os.path.join(base_dir, "test_images")
    ev_dir = os.path.join(base_dir, "evidence")
    ba_dir = os.path.join(ev_dir, "before_after")
    res_dir = os.path.join(ev_dir, "results")

    os.makedirs(ba_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # Make sure U-Net weights are loaded
    if pred_mod._model is None:
        print("[INFO] Loading U-Net weights for evidence generation...")
        pred_mod.load_model(os.path.join(base_dir, "best_model.pth"))

    all_images = sorted([f for f in os.listdir(test_img_dir) if f.lower().endswith((".jpg", ".png"))])
    if not all_images:
        print("[ERROR] No images found in test_images/ directory.")
        return

    # Select 5 representative images
    # 00012: High baseline IoU
    # 00018: Solid gain with CLAHE (+0.076)
    # 00061: Consistent contrast gain (+0.056)
    # 00090: High improvement (+0.131)
    # 00097: Top improving image (+0.277)
    selected_5 = [
        "camourflage_00012.jpg",
        "camourflage_00018.jpg",
        "camourflage_00061.jpg",
        "camourflage_00090.jpg",
        "camourflage_00097.jpg",
    ]
    # Filter to available
    selected_5 = [f for f in selected_5 if f in all_images]
    if len(selected_5) < 5:
        selected_5 = all_images[:5]

    print(f"[1/3] Generating 5 Before/After pairs in '{ba_dir}'...")
    for fname in selected_5:
        path = os.path.join(test_img_dir, fname)
        raw = cv2.imread(path)
        if raw is None:
            continue

        # Standard resolution: 320x240
        plain = cv2.resize(raw, (320, 240))
        enhanced = enhance(raw, target_size=(320, 240), clip_limit=2.0)

        # Draw labels
        p_labeled = draw_label(plain, "Original (320x240)")
        e_labeled = draw_label(enhanced, "Enhanced (CLAHE 2.0)")

        pair = np.hstack([p_labeled, e_labeled])
        out_path = os.path.join(ba_dir, f"pair_{fname}")
        cv2.imwrite(out_path, pair)
        print(f"  -> Saved {out_path}")

    # 2. Four-panel strips for 2 images
    selected_strips = [f for f in ["camourflage_00097.jpg", "camourflage_00018.jpg"] if f in all_images]
    if len(selected_strips) < 2:
        selected_strips = selected_5[:2]

    print(f"\n[2/3] Generating 2 Four-panel CLAHE strips in '{ba_dir}'...")
    for fname in selected_strips:
        path = os.path.join(test_img_dir, fname)
        raw = cv2.imread(path)
        if raw is None:
            continue

        p_plain = draw_label(cv2.resize(raw, (320, 240)), "Plain (No CLAHE)")
        p_c1 = draw_label(enhance(raw, clip_limit=1.0), "CLAHE clip=1.0")
        p_c2 = draw_label(enhance(raw, clip_limit=2.0), "CLAHE clip=2.0 (Default)")
        p_c4 = draw_label(enhance(raw, clip_limit=4.0), "CLAHE clip=4.0")

        strip = np.hstack([p_plain, p_c1, p_c2, p_c4])
        out_path = os.path.join(ba_dir, f"strip_clahe_{fname}")
        cv2.imwrite(out_path, strip)
        print(f"  -> Saved {out_path}")

    # 3. Three-panel results (input | annotated predict() | heatmap overlay) for 3 images
    selected_results = [f for f in ["camourflage_00012.jpg", "camourflage_00061.jpg", "camourflage_00097.jpg"] if f in all_images]
    if len(selected_results) < 3:
        selected_results = selected_5[:3]

    print(f"\n[3/3] Generating 3 Three-panel pipeline results in '{res_dir}'...")
    for fname in selected_results:
        path = os.path.join(test_img_dir, fname)
        raw = cv2.imread(path)
        if raw is None:
            continue

        enhanced = enhance(raw, target_size=(320, 240), clip_limit=2.0)
        annotated, conf, prob_map = predict_with_prob(enhanced)
        heatmap = overlay_heatmap(enhanced, prob_map, alpha=0.5)

        p1 = draw_label(enhanced, "Input (Enhanced)")
        p2 = draw_label(annotated, f"U-Net Pred (Conf: {conf:.2f})")
        p3 = draw_label(heatmap, "Heatmap (JET)")

        triptych = np.hstack([p1, p2, p3])
        out_path = os.path.join(res_dir, f"result_{fname}")
        cv2.imwrite(out_path, triptych)
        print(f"  -> Saved {out_path}")

    print("\n[SUCCESS] All evidence images created successfully!")


if __name__ == "__main__":
    main()
