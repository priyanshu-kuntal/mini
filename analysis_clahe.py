"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone with Camouflage Image Processing
Module: analysis_clahe.py
Description: Quantitative statistical analysis of CLAHE vs Plain on CAMO dataset.
             Reads eval_results.csv, reports strictly empirical numbers,
             and outputs to clahe_analysis.md and console.
==============================================================================
"""

import os
import csv
import numpy as np


def analyze_clahe_results(csv_path="eval_results.csv", output_md="clahe_analysis.md"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Input evaluation results not found at: {csv_path}")

    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            # Skip empty rows or summary section
            img = r.get("image", "")
            if not img or img.strip().startswith("#"):
                continue
            if not r.get("Plain (No CLAHE)_iou") or not r.get("CLAHE (clip=1.0)_iou"):
                continue
            try:
                plain_iou = float(r["Plain (No CLAHE)_iou"])
                c1_iou = float(r["CLAHE (clip=1.0)_iou"])
                c2_iou = float(r["CLAHE (clip=2.0)_iou"])
                c4_iou = float(r["CLAHE (clip=4.0)_iou"])
                rows.append({
                    "image": img,
                    "plain": plain_iou,
                    "clahe_1": c1_iou,
                    "clahe_2": c2_iou,
                    "clahe_4": c4_iou,
                    "diff_c2_plain": c2_iou - plain_iou
                })
            except (ValueError, KeyError):
                continue

    if not rows:
        raise ValueError("No valid image data rows found in eval_results.csv")

    # Statistical computation for CLAHE 2.0 vs Plain
    diffs = np.array([r["diff_c2_plain"] for r in rows])
    tol = 0.01

    improved = int(np.sum(diffs > tol))
    worse = int(np.sum(diffs < -tol))
    unchanged = int(np.sum(np.abs(diffs) <= tol))

    mean_change = float(np.mean(diffs))
    median_change = float(np.median(diffs))

    # Single best-improving image analysis
    best_idx = int(np.argmax(diffs))
    best_img = rows[best_idx]["image"]
    best_gain = rows[best_idx]["diff_c2_plain"]

    diffs_ex_best = np.delete(diffs, best_idx)
    mean_change_ex_best = float(np.mean(diffs_ex_best))

    # Generate Markdown and Console Output
    lines = []
    lines.append("# CLAHE Quantitative Performance Analysis")
    lines.append("")
    lines.append("## Per-Image IoU Comparison Table")
    lines.append("")
    lines.append("| Image | Plain IoU | CLAHE 1.0 IoU | CLAHE 2.0 IoU | CLAHE 4.0 IoU | Change (2.0 vs Plain) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        d = r["diff_c2_plain"]
        sign = "+" if d > 0 else ""
        lines.append(f"| `{r['image']}` | `{r['plain']:.4f}` | `{r['clahe_1']:.4f}` | `{r['clahe_2']:.4f}` | `{r['clahe_4']:.4f}` | `{sign}{d:.4f}` |")

    lines.append("")
    lines.append("## Statistical Summary (CLAHE clipLimit 2.0 vs Plain, Tolerance = 0.01)")
    lines.append("")
    lines.append(f"- **Total Images Evaluated**: {len(rows)}")
    lines.append(f"- **Images Improved (change > +0.01)**: {improved} of {len(rows)} ({100.0 * improved / len(rows):.1f}%)")
    lines.append(f"- **Images Got Worse (change < -0.01)**: {worse} of {len(rows)} ({100.0 * worse / len(rows):.1f}%)")
    lines.append(f"- **Images Unchanged (|change| <= 0.01)**: {unchanged} of {len(rows)} ({100.0 * unchanged / len(rows):.1f}%)")
    lines.append(f"- **Mean IoU Change**: {mean_change:+.4f}")
    lines.append(f"- **Median IoU Change**: {median_change:+.4f}")
    lines.append(f"- **Single Best-Improving Image**: `{best_img}` (gain = `{best_gain:+.4f}`)")
    lines.append(f"- **Mean IoU Change (Excluding Best-Improving Image)**: {mean_change_ex_best:+.4f}")

    content = "\n".join(lines) + "\n"

    # Save to clahe_analysis.md
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(content)

    # Print to console
    print(content)
    print(f"[Done] Report saved to '{output_md}'.")


if __name__ == "__main__":
    analyze_clahe_results()
