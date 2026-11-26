#!/usr/bin/env python3
"""
AITEX Continuous Line-Scan Tiling & Mask-to-YOLO Annotation Converter
====================================================================
Transforms AITEX 4096x256 panoramic images and binary segmentation masks into:
- 256x256 square patches with 20% horizontal overlap (stride = 205 px).
- Normalized YOLO bounding-box annotations ([0, 1]).
- Explicit empty labels for clean negative tiles.
- Preserves source-image, tile-offset, and fabric-structure IDs for leakage-safe splitting.
- Validates all bounding-box coordinates.
"""

import os
import sys
import json
import pathlib
import argparse
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()
RAW_AITEX_DIR = REPO_ROOT / "data_expanded_v2" / "raw" / "aitex" / "extracted"
DEFAULT_OUT_DIR = REPO_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256"

# AITEX Defect Code to Canonical 4-class YOLO Mapping
AITEX_DEFECT_MAP = {
    "002": (3, "thread error", "Broken end"),
    "003": (3, "thread error", "Broken pick"),
    "005": (0, "hole", "Hole"),
    "006": (3, "thread error", "Thick bar"),
    "007": (3, "thread error", "Thin bar"),
    "009": (2, "oil spot", "Oil stain"),
    "010": (3, "thread error", "Warp curl"),
    "011": (1, "objects", "Foreign contamination"),
}


def parse_aitex_filename(filename: str) -> Dict:
    """
    Parses AITEX filename convention: nnnn_ddd_ff.png
    - nnnn: sample id
    - ddd: defect code (000 = no defect)
    - ff: fabric structure code (00 to 06)
    """
    stem = pathlib.Path(filename).stem
    # Remove _mask if present
    clean_stem = stem.replace("_mask", "")
    parts = clean_stem.split("_")
    sample_id = parts[0] if len(parts) > 0 else "unknown"
    defect_code = parts[1] if len(parts) > 1 else "000"
    fabric_structure = f"aitex_fabric_{parts[2]}" if len(parts) > 2 else "aitex_unknown"

    return {
        "stem": clean_stem,
        "sample_id": sample_id,
        "defect_code": defect_code,
        "fabric_structure": fabric_structure,
        "is_defective": (defect_code != "000")
    }


def convert_mask_patch_to_yolo_boxes(
    mask_patch: np.ndarray,
    class_id: int,
    min_area: int = 16,
    border_margin: int = 2
) -> List[Tuple[int, float, float, float, float]]:
    """
    Extracts bounding boxes from a 256x256 binary mask patch.
    Returns list of (class_id, x_center, y_center, width, height) in [0, 1].
    """
    h, w = mask_patch.shape[:2]
    if h == 0 or w == 0:
        return []

    _, thresh = cv2.threshold(mask_patch, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        x1 = max(0, x - border_margin)
        y1 = max(0, y - border_margin)
        x2 = min(w, x + bw + border_margin)
        y2 = min(h, y + bh + border_margin)

        box_w = x2 - x1
        box_h = y2 - y1

        x_center = (x1 + box_w / 2.0) / float(w)
        y_center = (y1 + box_h / 2.0) / float(h)
        norm_w = box_w / float(w)
        norm_h = box_h / float(h)

        # Coordinate sanity check
        if 0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0 and 0.0 < norm_w <= 1.0 and 0.0 < norm_h <= 1.0:
            boxes.append((
                class_id,
                round(float(x_center), 6),
                round(float(y_center), 6),
                round(float(norm_w), 6),
                round(float(norm_h), 6)
            ))

    return boxes


def tile_panoramic_image(
    img: np.ndarray,
    mask: Optional[np.ndarray],
    meta: Dict,
    out_img_dir: pathlib.Path,
    out_lbl_dir: pathlib.Path,
    tile_size: int = 256,
    overlap_pct: float = 0.20
) -> List[Dict]:
    """
    Tiles a 4096x256 image and optional mask into 256x256 patches.
    """
    img_h, img_w = img.shape[:2]
    stride = int(tile_size * (1.0 - overlap_pct))  # e.g. 256 * 0.8 = 205 px

    # Calculate horizontal tile offsets
    x_offsets = list(range(0, img_w - tile_size + 1, stride))
    if x_offsets[-1] != (img_w - tile_size):
        x_offsets.append(img_w - tile_size)

    class_info = AITEX_DEFECT_MAP.get(meta["defect_code"], (3, "thread error", "Unknown Defect"))
    class_id = class_info[0]

    tile_records = []

    for t_idx, x_start in enumerate(x_offsets):
        x_end = x_start + tile_size
        img_patch = img[:, x_start:x_end]

        tile_name = f"{meta['stem']}_t{t_idx:02d}_{x_start}"
        img_filename = f"{tile_name}.png"
        lbl_filename = f"{tile_name}.txt"

        dest_img_path = out_img_dir / img_filename
        dest_lbl_path = out_lbl_dir / lbl_filename

        # Save image tile
        cv2.imwrite(str(dest_img_path), img_patch)

        # Extract bounding boxes from mask patch if defective
        boxes = []
        if mask is not None:
            mask_patch = mask[:, x_start:x_end]
            if np.any(mask_patch > 127):
                boxes = convert_mask_patch_to_yolo_boxes(mask_patch, class_id=class_id)

        # Write YOLO label file
        with open(dest_lbl_path, "w", encoding="utf-8") as f:
            for b in boxes:
                f.write(f"{b[0]} {b[1]} {b[2]} {b[3]} {b[4]}\n")

        has_defect = len(boxes) > 0
        tile_records.append({
            "tile_name": tile_name,
            "image_file": img_filename,
            "label_file": lbl_filename,
            "source_sample": meta["stem"],
            "source_sample_id": meta["sample_id"],
            "defect_code": meta["defect_code"],
            "fabric_structure": meta["fabric_structure"],
            "tile_index": t_idx,
            "x_offset": x_start,
            "width": tile_size,
            "height": tile_size,
            "has_defect": has_defect,
            "box_count": len(boxes),
            "class_id": class_id if has_defect else None,
            "class_name": class_info[1] if has_defect else "clean_negative"
        })

    return tile_records


def run_aitex_tiling_experiment(out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> Dict:
    print("=" * 75)
    print(" AITEX 256x256 TILING EXPERIMENT & MASK-TO-YOLO CONVERSION")
    print("=" * 75)
    print(f"Source Raw Directory : {RAW_AITEX_DIR}")
    print(f"Output Directory     : {out_dir}")

    defect_dir = None
    mask_dir = None
    nodefect_dir = None

    # Search for extracted subfolders
    for p in RAW_AITEX_DIR.rglob("*"):
        if p.is_dir():
            name_low = p.name.lower()
            if "defect_images" in name_low and "nodefect" not in name_low:
                defect_dir = p
            elif "mask_images" in name_low:
                mask_dir = p
            elif "nodefect" in name_low:
                nodefect_dir = p

    print(f"Defect Dir   : {defect_dir}")
    print(f"Mask Dir     : {mask_dir}")
    print(f"NoDefect Dir : {nodefect_dir}")

    if not (defect_dir and mask_dir and nodefect_dir):
        print("Error: Could not locate all AITEX extracted directories (Defect, Mask, NODefect).")
        return {"status": "FAILED", "error": "Missing extracted directories"}

    images_out = out_dir / "images"
    labels_out = out_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    all_tile_records = []
    panoramic_counts = {"defective": 0, "clean": 0}
    fabric_groups = Counter()
    class_box_counts = Counter()

    # 1. Process Defective Panoramic Images + Masks
    defect_files = sorted(list(defect_dir.rglob("*.png")) + list(defect_dir.rglob("*.jpg")))
    print(f"\n[1/2] Processing {len(defect_files)} Defective Panoramic Images...")

    for d_path in defect_files:
        panoramic_counts["defective"] += 1
        meta = parse_aitex_filename(d_path.name)
        fabric_groups[meta["fabric_structure"]] += 1

        # Locate corresponding mask
        mask_candidates = [
            mask_dir / f"{meta['stem']}_mask.png",
            mask_dir / f"{meta['stem']}_mask.jpg",
            mask_dir / d_path.name,
            mask_dir / "Mask_images" / f"{meta['stem']}_mask.png",
            mask_dir / "Mask_images" / d_path.name
        ]
        mask_path = next((m for m in mask_candidates if m.exists()), None)
        if not mask_path:
            # Recursive search if nested
            found = list(mask_dir.rglob(f"{meta['stem']}*.*"))
            if found:
                mask_path = found[0]

        img = cv2.imread(str(d_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path else None

        if img is None:
            print(f"  Warning: Could not read image {d_path.name}")
            continue

        records = tile_panoramic_image(
            img, mask, meta, images_out, labels_out, tile_size=256, overlap_pct=0.20
        )
        all_tile_records.extend(records)
        for r in records:
            if r["has_defect"]:
                class_box_counts[r["class_name"]] += r["box_count"]

    # 2. Process Defect-Free Panoramic Images (Empty Labels)
    nodefect_files = sorted(list(nodefect_dir.rglob("*.png")) + list(nodefect_dir.rglob("*.jpg")))
    print(f"\n[2/2] Processing {len(nodefect_files)} Defect-Free Panoramic Images...")

    for nd_path in nodefect_files:
        panoramic_counts["clean"] += 1
        meta = parse_aitex_filename(nd_path.name)
        fabric_groups[meta["fabric_structure"]] += 1

        img = cv2.imread(str(nd_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  Warning: Could not read clean image {nd_path.name}")
            continue

        records = tile_panoramic_image(
            img, None, meta, images_out, labels_out, tile_size=256, overlap_pct=0.20
        )
        all_tile_records.extend(records)

    total_tiles = len(all_tile_records)
    defective_tiles = sum(1 for r in all_tile_records if r["has_defect"])
    clean_tiles = total_tiles - defective_tiles
    total_boxes = sum(r["box_count"] for r in all_tile_records)

    summary = {
        "status": "SUCCESS",
        "total_panoramic_images": len(defect_files) + len(nodefect_files),
        "defective_panoramic": len(defect_files),
        "clean_panoramic": len(nodefect_files),
        "tile_size": 256,
        "overlap_percentage": 20,
        "stride_pixels": 205,
        "tiles_per_panoramic": 20,
        "total_tiles_generated": total_tiles,
        "defective_tiles": defective_tiles,
        "clean_negative_tiles": clean_tiles,
        "total_bounding_boxes": total_boxes,
        "boxes_by_class": dict(class_box_counts),
        "fabric_structure_distribution": dict(fabric_groups)
    }

    # Save summary & full manifest
    with open(out_dir / "tile_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "tile_manifest.json", "w", encoding="utf-8") as f:
        json.dump(all_tile_records, f, indent=2)

    print("\n" + "=" * 75)
    print(" AITEX TILING EXPERIMENT COMPLETE")
    print("=" * 75)
    print(f"Total Panoramic Strips : {summary['total_panoramic_images']}")
    print(f"Total 256x256 Tiles    : {total_tiles}")
    print(f"  Defective Tiles      : {defective_tiles} ({defective_tiles/total_tiles*100:.1f}%)")
    print(f"  Clean Negative Tiles : {clean_tiles} ({clean_tiles/total_tiles*100:.1f}%)")
    print(f"Total Bounding Boxes   : {total_boxes}")
    print(f"Boxes by Class         : {dict(class_box_counts)}")
    print(f"Fabric Structures      : {dict(fabric_groups)}")
    print(f"Summary Saved          : {out_dir / 'tile_summary.json'}")
    print("=" * 75)

    return summary


def main():
    parser = argparse.ArgumentParser(description="AITEX Tiling and Annotation Tool")
    parser.add_argument("--output-dir", type=str,
                        default=str(DEFAULT_OUT_DIR),
                        help="Output directory for tiled images and labels")
    args = parser.parse_args()

    run_aitex_tiling_experiment(pathlib.Path(args.output_dir))


if __name__ == "__main__":
    main()
