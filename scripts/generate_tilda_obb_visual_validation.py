"""
TILDA-OBB Visual Validation and Contact Sheet Generator
Draws converted horizontal YOLO boxes and original OBB polygons on source images.
Generates contact sheets for:
  1. 30 randomly selected valid converted boxes
  2. 20 boxes that required boundary clipping
  3. All unusually small or narrow boxes
  4. Representative samples from every OBB class
Evaluates localization tightness and clipping impact.
"""

import json
import math
import os
import pathlib
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPANDED_DIR = PROJECT_ROOT / "data_expanded_v2"
RAW_OBB_DIR = EXPANDED_DIR / "raw" / "tilda_obb" / "extracted" / "TILDA-OBB" / "TILDA-OBB" / "TILDA-OBB-ALL"
YOLO_LABELS_DIR = EXPANDED_DIR / "experiments" / "tilda_obb_horizontal_yolo" / "labels"
OUT_DIR = EXPANDED_DIR / "experiments" / "tilda_obb_visual_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RENDERED_DIR = OUT_DIR / "rendered"
RENDERED_DIR.mkdir(parents=True, exist_ok=True)

OBB_NAMES = {
    0: "Cut",
    1: "Foreign Object",
    2: "Hole",
    3: "Stain",
    4: "Thread Defect"
}

CANONICAL_NAMES = {
    0: "hole",
    1: "objects",
    2: "oil spot",
    3: "thread error"
}

# Colors in BGR:
# Green = Converted Horizontal YOLO Box
COLOR_YOLO = (0, 220, 0)
# Cyan = Original OBB Polygon
COLOR_OBB = (255, 200, 0)
# Yellow/Red = Warning / Clipped
COLOR_CLIPPED = (0, 0, 255)


def polygon_area(pts: np.ndarray) -> float:
    """Shoelace formula for 2D polygon area."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def load_all_samples():
    image_paths = list(RAW_OBB_DIR.rglob("*.jpg")) + list(RAW_OBB_DIR.rglob("*.png"))
    samples = []

    for img_path in image_paths:
        stem = img_path.stem
        raw_label_path = img_path.parent.parent / "labels" / f"{stem}.txt"
        yolo_label_path = YOLO_LABELS_DIR / f"{stem}.txt"

        if not raw_label_path.exists():
            continue

        raw_lines = [l.strip() for l in raw_label_path.read_text().splitlines() if l.strip()]
        if not raw_lines or "README" in raw_label_path.name:
            continue

        yolo_lines = []
        if yolo_label_path.exists():
            yolo_lines = [l.strip() for l in yolo_label_path.read_text().splitlines() if l.strip()]

        for i, r_line in enumerate(raw_lines):
            parts = r_line.split()
            if len(parts) < 9:
                continue
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:9]]

            xs = coords[0::2]
            ys = coords[1::2]
            raw_xmin, raw_xmax = min(xs), max(xs)
            raw_ymin, raw_ymax = min(ys), max(ys)

            was_clipped = any(c < 0.0 or c > 1.0 for c in coords)

            clip_xmin = max(0.0, min(1.0, raw_xmin))
            clip_xmax = max(0.0, min(1.0, raw_xmax))
            clip_ymin = max(0.0, min(1.0, raw_ymin))
            clip_ymax = max(0.0, min(1.0, raw_ymax))

            w = clip_xmax - clip_xmin
            h = clip_ymax - clip_ymin
            xc = clip_xmin + w / 2.0
            yc = clip_ymin + h / 2.0

            if w <= 0.001 or h <= 0.001:
                is_degenerate = True
            else:
                is_degenerate = False

            aspect_ratio = w / (h + 1e-6)
            is_narrow = (w < 0.035 or h < 0.035) or (aspect_ratio > 4.5 or aspect_ratio < 0.22)

            # Corresponding yolo box if not degenerate
            yolo_box = None
            if not is_degenerate and i < len(yolo_lines):
                yp = [float(x) for x in yolo_lines[i].split()]
                yolo_box = {"cls": int(yp[0]), "xc": yp[1], "yc": yp[2], "w": yp[3], "h": yp[4]}

            samples.append({
                "img_path": img_path,
                "stem": stem,
                "box_idx": i,
                "raw_cls_id": cls_id,
                "raw_cls_name": OBB_NAMES.get(cls_id, str(cls_id)),
                "raw_coords": coords,
                "was_clipped": was_clipped,
                "is_degenerate": is_degenerate,
                "is_narrow": is_narrow,
                "w": w,
                "h": h,
                "aspect_ratio": aspect_ratio,
                "clip_box": (clip_xmin, clip_ymin, clip_xmax, clip_ymax),
                "yolo_box": yolo_box
            })

    return samples


def render_sample_overlay(sample: Dict) -> np.ndarray:
    img = cv2.imread(str(sample["img_path"]))
    if img is None:
        return np.zeros((512, 768, 3), dtype=np.uint8)

    H, W = img.shape[:2]

    # Draw OBB polygon (Cyan)
    coords = sample["raw_coords"]
    pts = np.array([
        [int(coords[0] * W), int(coords[1] * H)],
        [int(coords[2] * W), int(coords[3] * H)],
        [int(coords[4] * W), int(coords[5] * H)],
        [int(coords[6] * W), int(coords[7] * H)]
    ], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=COLOR_OBB, thickness=2, lineType=cv2.LINE_AA)

    # Draw Horizontal YOLO Box (Green or Red if clipped)
    xmin, ymin, xmax, ymax = sample["clip_box"]
    bx1, by1 = int(xmin * W), int(ymin * H)
    bx2, by2 = int(xmax * W), int(ymax * H)
    color = COLOR_CLIPPED if sample["was_clipped"] else COLOR_YOLO
    cv2.rectangle(img, (bx1, by1), (bx2, by2), color, thickness=2, lineType=cv2.LINE_AA)

    # Calculate tightness (polygon area vs horizontal box area)
    poly_px_area = polygon_area(pts)
    box_px_area = (bx2 - bx1) * (by2 - by1)
    fill_ratio = (poly_px_area / (box_px_area + 1e-6)) * 100.0

    # Draw top banner with information
    status_str = "CLIPPED" if sample["was_clipped"] else "VALID"
    cls_str = f"OBB: {sample['raw_cls_name']} -> YOLO: {CANONICAL_NAMES.get(sample['yolo_box']['cls'] if sample['yolo_box'] else 0, 'none')}"
    dim_str = f"W:{sample['w']:.3f} H:{sample['h']:.3f} Fill:{fill_ratio:.1f}% ({status_str})"

    cv2.rectangle(img, (0, 0), (W, 36), (20, 20, 20), -1)
    cv2.putText(img, cls_str, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, dim_str, (W - 320, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255) if sample["was_clipped"] else (0, 255, 0), 1, cv2.LINE_AA)

    # Add legend at bottom
    cv2.rectangle(img, (0, H - 24), (W, H), (20, 20, 20), -1)
    cv2.putText(img, "Cyan: Original OBB Polygon | Green: Converted Horizontal YOLO Box | Red: Boundary Clipped", (10, H - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    return img


def create_contact_sheet(images: List[np.ndarray], cols: int = 5, thumb_w: int = 384, thumb_h: int = 256) -> np.ndarray:
    """Arranges a list of images into a tiled contact sheet grid."""
    if not images:
        return np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)

    rows = math.ceil(len(images) / cols)
    sheet = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)

    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        resized = cv2.resize(im, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = resized

    return sheet


def main():
    print("=" * 80)
    print(" TILDA-OBB VISUAL VALIDATION & CONTACT SHEET GENERATOR")
    print("=" * 80)

    samples = load_all_samples()
    print(f"Total parsed box annotations: {len(samples)}")

    valid_samples = [s for s in samples if not s["is_degenerate"]]
    clipped_samples = [s for s in valid_samples if s["was_clipped"]]
    narrow_samples = [s for s in valid_samples if s["is_narrow"]]

    print(f"  Valid boxes          : {len(valid_samples)}")
    print(f"  Clipped boxes        : {len(clipped_samples)}")
    print(f"  Narrow / small boxes : {len(narrow_samples)}")

    # 1. 30 Randomly Selected Valid Converted Boxes
    random.seed(42)
    selected_30_random = random.sample(valid_samples, min(30, len(valid_samples)))

    # 2. 20 Boxes that Required Boundary Clipping
    selected_20_clipped = random.sample(clipped_samples, min(20, len(clipped_samples)))

    # 3. All unusually small or narrow boxes (up to 30 for contact sheet)
    selected_narrow = narrow_samples[:30]

    # 4. Samples from Every OBB Class (6 per class = 30 samples)
    class_samples = []
    by_class = defaultdict(list)
    for s in valid_samples:
        by_class[s["raw_cls_name"]].append(s)

    for cname in ["Cut", "Foreign Object", "Hole", "Stain", "Thread Defect"]:
        items = by_class[cname]
        selected = random.sample(items, min(6, len(items)))
        class_samples.extend(selected)

    # Render and save individual validation images
    print("\nRendering validation overlays...")
    rendered_random = []
    for i, s in enumerate(selected_30_random):
        im = render_sample_overlay(s)
        rendered_random.append(im)
        cv2.imwrite(str(RENDERED_DIR / f"random_{i+1:02d}_{s['stem']}.jpg"), im)

    rendered_clipped = []
    for i, s in enumerate(selected_20_clipped):
        im = render_sample_overlay(s)
        rendered_clipped.append(im)
        cv2.imwrite(str(RENDERED_DIR / f"clipped_{i+1:02d}_{s['stem']}.jpg"), im)

    rendered_narrow = []
    for i, s in enumerate(selected_narrow):
        im = render_sample_overlay(s)
        rendered_narrow.append(im)
        cv2.imwrite(str(RENDERED_DIR / f"narrow_{i+1:02d}_{s['stem']}.jpg"), im)

    rendered_classes = []
    for i, s in enumerate(class_samples):
        im = render_sample_overlay(s)
        rendered_classes.append(im)
        cv2.imwrite(str(RENDERED_DIR / f"class_{s['raw_cls_name']}_{i+1:02d}_{s['stem']}.jpg"), im)

    # Create and save contact sheets
    print("\nGenerating composite contact sheets...")
    sheet_random = create_contact_sheet(rendered_random, cols=5)
    sheet_clipped = create_contact_sheet(rendered_clipped, cols=5)
    sheet_narrow = create_contact_sheet(rendered_narrow, cols=5)
    sheet_classes = create_contact_sheet(rendered_classes, cols=5)

    cs_random_path = OUT_DIR / "contact_sheet_30_random.jpg"
    cs_clipped_path = OUT_DIR / "contact_sheet_20_clipped.jpg"
    cs_narrow_path = OUT_DIR / "contact_sheet_small_narrow.jpg"
    cs_classes_path = OUT_DIR / "contact_sheet_by_class.jpg"

    cv2.imwrite(str(cs_random_path), sheet_random)
    cv2.imwrite(str(cs_clipped_path), sheet_clipped)
    cv2.imwrite(str(cs_narrow_path), sheet_narrow)
    cv2.imwrite(str(cs_classes_path), sheet_classes)

    print(f"  Saved: {cs_random_path}")
    print(f"  Saved: {cs_clipped_path}")
    print(f"  Saved: {cs_narrow_path}")
    print(f"  Saved: {cs_classes_path}")

    # Tightness evaluation statistics
    fill_ratios = []
    clipping_area_deltas = []
    for s in valid_samples:
        coords = s["raw_coords"]
        pts = np.array([
            [coords[0], coords[1]],
            [coords[2], coords[3]],
            [coords[4], coords[5]],
            [coords[6], coords[7]]
        ], dtype=np.float32)
        poly_a = polygon_area(pts)
        xmin, ymin, xmax, ymax = s["clip_box"]
        box_a = (xmax - xmin) * (ymax - ymin)
        if box_a > 1e-6:
            fill_ratios.append(poly_a / box_a)

        # Raw unclipped box area
        raw_xs = coords[0::2]
        raw_ys = coords[1::2]
        raw_box_a = (max(raw_xs) - min(raw_xs)) * (max(raw_ys) - min(raw_ys))
        if raw_box_a > 1e-6 and s["was_clipped"]:
            delta_pct = abs(box_a - raw_box_a) / raw_box_a * 100.0
            clipping_area_deltas.append(delta_pct)

    avg_fill = np.mean(fill_ratios) * 100.0
    med_fill = np.median(fill_ratios) * 100.0
    avg_clip_delta = np.mean(clipping_area_deltas) if clipping_area_deltas else 0.0
    max_clip_delta = np.max(clipping_area_deltas) if clipping_area_deltas else 0.0

    print("\n--- Visual Tightness & Clipping Analysis ---")
    print(f"  Mean Bounding Box Fill Ratio (OBB / HBox) : {avg_fill:.2f}%")
    print(f"  Median Bounding Box Fill Ratio            : {med_fill:.2f}%")
    print(f"  Mean Area Shift on Boundary Clipping       : {avg_clip_delta:.2f}%")
    print(f"  Max Area Shift on Boundary Clipping        : {max_clip_delta:.2f}%")

    stats = {
        "total_parsed_boxes": len(samples),
        "valid_boxes": len(valid_samples),
        "clipped_boxes": len(clipped_samples),
        "narrow_boxes": len(narrow_samples),
        "mean_fill_ratio_pct": round(float(avg_fill), 2),
        "median_fill_ratio_pct": round(float(med_fill), 2),
        "mean_clipping_area_shift_pct": round(float(avg_clip_delta), 2),
        "max_clipping_area_shift_pct": round(float(max_clip_delta), 2),
        "contact_sheets": {
            "random": str(cs_random_path.relative_to(PROJECT_ROOT)),
            "clipped": str(cs_clipped_path.relative_to(PROJECT_ROOT)),
            "narrow": str(cs_narrow_path.relative_to(PROJECT_ROOT)),
            "classes": str(cs_classes_path.relative_to(PROJECT_ROOT))
        }
    }

    with open(OUT_DIR / "visual_validation_metrics.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Visual validation metrics saved to: {OUT_DIR / 'visual_validation_metrics.json'}")


if __name__ == "__main__":
    main()
