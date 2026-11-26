"""
Comprehensive Audit and Verification Script for Dataset Expanded v2
Audits downloaded archives, extracted images, annotations, dimensions, duplicates, and storage.
"""

import hashlib
import json
import os
import pathlib
import sys
from collections import Counter
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPANDED_DIR = PROJECT_ROOT / "data_expanded_v2"
RAW_DIR = EXPANDED_DIR / "raw"
EXPERIMENTS_DIR = EXPANDED_DIR / "experiments"
METADATA_DIR = EXPANDED_DIR / "metadata"


def compute_sha256(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


from PIL import Image

def audit_directory_images(dir_path: pathlib.Path) -> Dict:
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    all_files = [f for f in dir_path.rglob("*") if f.is_file()]
    image_files = [f for f in all_files if f.suffix.lower() in image_exts]

    readable = 0
    corrupt = 0
    dimensions = Counter()
    sha_map = {}
    duplicates = 0

    for f in image_files:
        try:
            with Image.open(f) as img:
                w, h = img.size
                readable += 1
                dimensions[(w, h)] += 1
            hsh = compute_sha256(f)
            if hsh in sha_map:
                duplicates += 1
            else:
                sha_map[hsh] = f
        except Exception:
            corrupt += 1

    return {
        "total_files": len(all_files),
        "image_files": len(image_files),
        "readable_images": readable,
        "corrupt_images": corrupt,
        "unique_images": len(sha_map),
        "internal_duplicates": duplicates,
        "top_dimensions": {f"{w}x{h}": count for (w, h), count in dimensions.most_common(5)}
    }


def audit_aitex_tiled() -> Dict:
    tiled_dir = EXPERIMENTS_DIR / "aitex_tiled_256"
    images_dir = tiled_dir / "images"
    labels_dir = tiled_dir / "labels"
    summary_file = tiled_dir / "tile_summary.json"

    if not summary_file.exists():
        return {"status": "NOT_FOUND"}

    with open(summary_file, "r") as f:
        summary = json.load(f)

    # Cross-check files directly
    image_files = list(images_dir.glob("*.png"))
    label_files = list(labels_dir.glob("*.txt"))

    non_empty_labels = 0
    empty_labels = 0
    total_boxes = 0

    for lf in label_files:
        content = lf.read_text().strip()
        if content:
            non_empty_labels += 1
            lines = content.split("\n")
            total_boxes += len(lines)
        else:
            empty_labels += 1

    return {
        "status": "VALIDATED",
        "summary": summary,
        "actual_image_files": len(image_files),
        "actual_label_files": len(label_files),
        "defective_tiles": non_empty_labels,
        "clean_tiles": empty_labels,
        "total_bounding_boxes": total_boxes
    }


def main():
    print("=" * 80)
    print(" DATASET EXPANDED V2 — COMPREHENSIVE INVENTORY & AUDIT")
    print("=" * 80)

    # 1. Audit AITEX Raw
    aitex_raw = RAW_DIR / "aitex"
    print("\n[1/3] Auditing AITEX Raw Extracted...")
    aitex_defect = aitex_raw / "extracted" / "Defect_images"
    aitex_mask = aitex_raw / "extracted" / "Mask_images"
    aitex_nodefect = aitex_raw / "extracted" / "NODefect_images"

    aitex_d_info = audit_directory_images(aitex_defect) if aitex_defect.exists() else {}
    aitex_m_info = audit_directory_images(aitex_mask) if aitex_mask.exists() else {}
    aitex_nd_info = audit_directory_images(aitex_nodefect) if aitex_nodefect.exists() else {}

    print(f"  Defect Strips    : {aitex_d_info.get('readable_images', 0)} images, Dims: {aitex_d_info.get('top_dimensions', {})}")
    print(f"  Mask Strips      : {aitex_m_info.get('readable_images', 0)} masks, Dims: {aitex_m_info.get('top_dimensions', {})}")
    print(f"  NoDefect Strips  : {aitex_nd_info.get('readable_images', 0)} images, Dims: {aitex_nd_info.get('top_dimensions', {})}")

    # 2. Audit TILDA Full
    tilda_raw = RAW_DIR / "tilda_full" / "extracted"
    print("\n[2/3] Auditing TILDA Full Raw Extracted...")
    tilda_info = audit_directory_images(tilda_raw) if tilda_raw.exists() else {}
    print(f"  Total Files      : {tilda_info.get('total_files', 0)}")
    print(f"  Readable Images  : {tilda_info.get('readable_images', 0)}")
    print(f"  Unique Images    : {tilda_info.get('unique_images', 0)} (Duplicates: {tilda_info.get('internal_duplicates', 0)})")
    print(f"  Top Dimensions   : {tilda_info.get('top_dimensions', {})}")

    # 3. Audit AITEX 256x256 Tiling Experiment
    print("\n[3/3] Auditing AITEX 256x256 Tiled Experiment...")
    aitex_tile_info = audit_aitex_tiled()
    print(f"  Tile Images      : {aitex_tile_info.get('actual_image_files', 0)}")
    print(f"  Tile Labels      : {aitex_tile_info.get('actual_label_files', 0)}")
    print(f"  Defective Tiles  : {aitex_tile_info.get('defective_tiles', 0)}")
    print(f"  Clean Tiles      : {aitex_tile_info.get('clean_tiles', 0)}")
    print(f"  Bounding Boxes   : {aitex_tile_info.get('total_bounding_boxes', 0)}")

    # 4. Storage Audit
    print("\n" + "=" * 80)
    print(" STORAGE CONSUMPTION SUMMARY")
    print("=" * 80)
    total_raw_bytes = sum(f.stat().st_size for f in RAW_DIR.rglob("*") if f.is_file())
    total_exp_bytes = sum(f.stat().st_size for f in EXPERIMENTS_DIR.rglob("*") if f.is_file())
    total_v2_bytes = total_raw_bytes + total_exp_bytes

    print(f"  Raw Archives & Extracted : {total_raw_bytes / (1024**2):.2f} MB ({total_raw_bytes / (1024**3):.2f} GB)")
    print(f"  Experiments (AITEX Tiles): {total_exp_bytes / (1024**2):.2f} MB ({total_exp_bytes / (1024**3):.2f} GB)")
    print(f"  Total Data Expanded V2   : {total_v2_bytes / (1024**2):.2f} MB ({total_v2_bytes / (1024**3):.2f} GB)")

    # Save report JSON
    report = {
        "aitex_panoramic": {
            "defective": aitex_d_info,
            "masks": aitex_m_info,
            "clean": aitex_nd_info
        },
        "tilda_full": tilda_info,
        "aitex_tiles_256": aitex_tile_info,
        "storage": {
            "raw_mb": total_raw_bytes / (1024**2),
            "experiments_mb": total_exp_bytes / (1024**2),
            "total_v2_mb": total_v2_bytes / (1024**2)
        }
    }
    out_json = METADATA_DIR / "acquisition_inventory_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nInventory report saved to: {out_json}")


if __name__ == "__main__":
    main()
