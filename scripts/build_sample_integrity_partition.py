#!/usr/bin/env python3
"""
Final Negative-Sample Integrity Audit & Master Partitioning Manifest Generator
=============================================================================
Traces every sample (AITEX tiles, TILDA-OBB, TILDA Full) against ground truth,
preventing false-negative contamination and enforcing strict mutually exclusive
pools for Dataset V2:
  - POOL_A_VERIFIED_CLEAN: Genuinely defect-free source material with 0 defect history.
  - POOL_B_POSITIVE_DETECTION: Images with valid canonical defect bounding boxes.
  - POOL_C_EXCLUDED_HELDOUT: Sub-threshold defects, empty tiles from defective strips,
                             unsupported classes (crease), and unannotated defect samples.
"""

import os
import re
import json
import pathlib
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict, Counter

PROJECT_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()

# 1. AITEX paths
AITEX_MANIFEST_PATH = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "tile_manifest.json"
AITEX_LABELS_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "labels"
AITEX_MASKS_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "aitex" / "extracted" / "Mask_images" / "Mask_images"

# 2. TILDA-OBB paths
TILDA_OBB_RAW_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_obb" / "extracted" / "TILDA-OBB" / "TILDA-OBB" / "TILDA-OBB-ALL"
TILDA_OBB_LABELS_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "tilda_obb_horizontal_yolo" / "labels"

# 3. TILDA Full paths
TILDA_FULL_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_full" / "extracted"

# 4. Output destinations
OUT_CSV = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "sample_integrity_partition.csv"
OUT_JSON = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "sample_integrity_summary.json"


def main():
    print("=" * 80)
    print(" DATASET V2 — MASTER NEGATIVE-SAMPLE INTEGRITY AUDIT")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. INDEX AITEX MASKS
    # -------------------------------------------------------------------------
    print("\n[Step 1/4] Indexing AITEX ground-truth masks...")
    masks_by_sample = defaultdict(list)
    for mf in AITEX_MASKS_DIR.glob("*.png"):
        stem = mf.stem
        for suffix in ["_mask", "_mask1", "_mask2"]:
            if stem.endswith(suffix):
                sample_key = stem[:-len(suffix)]
                masks_by_sample[sample_key].append(mf)
                break

    print(f"  Indexed masks for {len(masks_by_sample)} distinct defective source strips.")

    loaded_masks = {}
    def get_aitex_mask(sample_id):
        if sample_id in loaded_masks:
            return loaded_masks[sample_id]
        m_paths = masks_by_sample.get(sample_id, [])
        if not m_paths:
            loaded_masks[sample_id] = None
            return None
        combined = None
        for p in m_paths:
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if combined is None:
                    combined = m
                else:
                    combined = cv2.bitwise_or(combined, m)
        loaded_masks[sample_id] = combined
        return combined

    all_records = []

    # -------------------------------------------------------------------------
    # 2. AUDIT EVERY AITEX TILE (4,939 TILES)
    # -------------------------------------------------------------------------
    print("\n[Step 2/4] Tracing all 4,939 AITEX tiles to source strips and masks...")
    with open(AITEX_MANIFEST_PATH, "r", encoding="utf-8") as f:
        aitex_tiles = json.load(f)

    # Refined canonical defect map for AITEX defect codes
    AITEX_REFINED_CLASS_MAP = {
        "002": "thread error",
        "006": "thread error",
        "010": "thread error",
        "016": "thread error",
        "019": "objects",
        "022": "hole",
        "023": "crease",
        "025": "objects",
        "027": "thread error",
        "029": "oil spot",
        "030": "thread error",
        "036": "thread error",
    }

    for t in aitex_tiles:
        tile_name = t["tile_name"]
        source_sample = t["source_sample"]
        defect_code = t["defect_code"]
        is_defective_strip = (defect_code not in ("000", "00"))
        x_start = t["x_offset"]
        width = t["width"]
        x_end = x_start + width

        # Read actual label file
        lbl_file = AITEX_LABELS_DIR / t["label_file"]
        actual_boxes = []
        if lbl_file.exists():
            for line in lbl_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    actual_boxes.append(line)
        box_count = len(actual_boxes)

        # Inspect mask crop
        mask = get_aitex_mask(source_sample) if is_defective_strip else None
        mask_pixels_in_tile = 0
        contour_areas = []
        filtered_by_threshold = False

        if mask is not None:
            mask_crop = mask[:, x_start:x_end]
            mask_pixels_in_tile = int(cv2.countNonZero(mask_crop))
            if mask_pixels_in_tile > 0:
                _, thresh = cv2.threshold(mask_crop, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = float(cv2.contourArea(cnt))
                    contour_areas.append(area)
                    if area < 16:
                        filtered_by_threshold = True

        has_gt_defect = (mask_pixels_in_tile > 0)

        # Canonical class
        if box_count > 0:
            canonical_class = AITEX_REFINED_CLASS_MAP.get(defect_code, "unknown")
        else:
            canonical_class = "none"

        # Partitioning & Eligibility Logic
        if not is_defective_strip:
            pool = "POOL_A_VERIFIED_CLEAN"
            eligible_clean_negative = True
            exclusion_reason = "NONE_ELIGIBLE_CLEAN"
        else:
            eligible_clean_negative = False
            if defect_code == "023":
                # Crease is unsupported in canonical 4-class detector
                pool = "POOL_C_EXCLUDED_HELDOUT"
                if box_count > 0:
                    exclusion_reason = "UNSUPPORTED_DEFECT_CLASS_CREASE"
                    canonical_class = "crease"
                else:
                    exclusion_reason = "EXCLUDED_CREASE_ROLL_BACKGROUND"
            elif box_count > 0:
                pool = "POOL_B_POSITIVE_DETECTION"
                exclusion_reason = "NONE_VALID_DETECTION"
            else:
                pool = "POOL_C_EXCLUDED_HELDOUT"
                if mask_pixels_in_tile > 0:
                    exclusion_reason = "SUBTHRESHOLD_DEFECT_MASK_FILTERED"
                elif defect_code == "025" and source_sample == "0100_025_08":
                    exclusion_reason = "MISSING_SOURCE_GROUND_TRUTH_MASK"
                else:
                    exclusion_reason = "DEFECTIVE_ROLL_UNANNOTATED_BACKGROUND"

        all_records.append({
            "sample_id": tile_name,
            "dataset": "aitex_tiled_256",
            "source_strip_id": source_sample,
            "source_defect_code": defect_code,
            "source_strip_is_defective": is_defective_strip,
            "has_ground_truth_defect": has_gt_defect,
            "gt_defect_pixel_count": mask_pixels_in_tile,
            "valid_bounding_boxes": box_count,
            "filtered_by_threshold": filtered_by_threshold,
            "eligible_clean_negative": eligible_clean_negative,
            "canonical_class": canonical_class,
            "pool": pool,
            "exclusion_reason": exclusion_reason
        })

    # -------------------------------------------------------------------------
    # 3. AUDIT ALL 1,562 TILDA-OBB SAMPLES
    # -------------------------------------------------------------------------
    print("\n[Step 3/4] Tracing all 1,562 TILDA-OBB annotations...")
    tilda_obb_lbl_files = sorted(list(TILDA_OBB_LABELS_DIR.glob("*.txt")))
    tilda_class_map = {0: "hole", 1: "objects", 2: "oil spot", 3: "thread error"}

    for lbl_path in tilda_obb_lbl_files:
        stem = lbl_path.stem
        # Parse defect class from stem: e.g. c1r1e1n1_... -> e1
        m = re.search(r"c\d+r\d+e(\d+)n\d+", stem)
        defect_code = f"e{m.group(1)}" if m else "unknown"

        class_ids = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                class_ids.append(int(line.split()[0]))
        box_count = len(class_ids)

        if box_count > 0:
            c_names = [tilda_class_map.get(cid, "unknown") for cid in class_ids]
            canonical_class = ",".join(sorted(set(c_names)))
            pool = "POOL_B_POSITIVE_DETECTION"
            eligible_clean_negative = False
            exclusion_reason = "NONE_VALID_DETECTION"
            has_gt_defect = True
        else:
            canonical_class = "none"
            pool = "POOL_C_EXCLUDED_HELDOUT"
            eligible_clean_negative = False
            exclusion_reason = "ZERO_BOX_DEFECT_SAMPLE_EMPTY_OBB"
            has_gt_defect = False

        all_records.append({
            "sample_id": stem,
            "dataset": "tilda_obb",
            "source_strip_id": stem.split("_")[0],
            "source_defect_code": defect_code,
            "source_strip_is_defective": True,
            "has_ground_truth_defect": has_gt_defect,
            "gt_defect_pixel_count": -1,  # OBB polygon annotation
            "valid_bounding_boxes": box_count,
            "filtered_by_threshold": False,
            "eligible_clean_negative": eligible_clean_negative,
            "canonical_class": canonical_class,
            "pool": pool,
            "exclusion_reason": exclusion_reason
        })

    # -------------------------------------------------------------------------
    # 4. AUDIT ALL 3,254 TILDA FULL IMAGES
    # -------------------------------------------------------------------------
    print("\n[Step 4/4] Tracing all 3,254 TILDA Full images (Verified Clean Reference Material)...")
    tilda_full_files = sorted(list(TILDA_FULL_DIR.rglob("*.tif")) + list(TILDA_FULL_DIR.rglob("*.tiff")))

    for tf in tilda_full_files:
        stem = tf.stem
        m = re.search(r"c\d+r\d+e(\d+)n\d+", stem)
        if m:
            code_num = m.group(1)
            defect_code = f"e{code_num}"
            is_clean = (defect_code in ("e0", "e6", "e7"))
        else:
            defect_code = "catalog_overview"
            is_clean = False

        # Partitioning
        if is_clean:
            pool = "POOL_A_VERIFIED_CLEAN"
            eligible_clean_negative = True
            exclusion_reason = "NONE_ELIGIBLE_CLEAN"
            canonical_class = "none"
        else:
            pool = "POOL_C_EXCLUDED_HELDOUT"
            eligible_clean_negative = False
            canonical_class = "none"
            if defect_code == "catalog_overview":
                exclusion_reason = "CATALOG_OVERVIEW_REFERENCE_PLATE"
            else:
                exclusion_reason = "WHOLE_IMAGE_DEFECT_NO_YOLO_BOXES"

        all_records.append({
            "sample_id": tf.name,
            "dataset": "tilda_full",
            "source_strip_id": stem,
            "source_defect_code": defect_code,
            "source_strip_is_defective": not is_clean,
            "has_ground_truth_defect": not is_clean,
            "gt_defect_pixel_count": -1,
            "valid_bounding_boxes": 0,
            "filtered_by_threshold": False,
            "eligible_clean_negative": eligible_clean_negative,
            "canonical_class": canonical_class,
            "pool": pool,
            "exclusion_reason": exclusion_reason
        })

    # -------------------------------------------------------------------------
    # 5. EXPORT AND SUMMARIZE
    # -------------------------------------------------------------------------
    df = pd.DataFrame(all_records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSuccessfully wrote master integrity partition CSV: {OUT_CSV}")
    print(f"Total Rows: {len(df)}")

    print("\n" + "=" * 80)
    print(" SAMPLE INTEGRITY PARTITIONING SUMMARY")
    print("=" * 80)
    summary_table = df.groupby(["dataset", "pool"]).size().unstack(fill_value=0)
    print(summary_table)

    print("\n--- POOL BREAKDOWN ACROSS ALL DATASETS ---")
    pool_totals = df.groupby("pool").size()
    for p, cnt in pool_totals.items():
        print(f"  {p:<28}: {cnt:>5} samples ({cnt/len(df)*100:.2f}%)")

    print("\n--- DETAILED BREAKDOWN OF POOL C (EXCLUDED / HELD-OUT) ---")
    pool_c_breakdown = df[df["pool"] == "POOL_C_EXCLUDED_HELDOUT"].groupby(["dataset", "exclusion_reason"]).size()
    for (ds, reason), cnt in pool_c_breakdown.items():
        print(f"  [{ds:<15}] {reason:<40}: {cnt:>5}")

    print("\n--- DETAILED BREAKDOWN OF POOL B (POSITIVE DETECTION) BY CLASS ---")
    pool_b_breakdown = df[df["pool"] == "POOL_B_POSITIVE_DETECTION"].groupby(["dataset", "canonical_class"]).size()
    for (ds, cls_name), cnt in pool_b_breakdown.items():
        print(f"  [{ds:<15}] {cls_name:<20}: {cnt:>5}")

    # Build JSON summary
    summary_dict = {
        "audit_version": "v2_final_negative_integrity",
        "total_samples": len(df),
        "pool_totals": {p: int(c) for p, c in pool_totals.items()},
        "by_dataset": {
            ds: {
                pool: int(cnt)
                for pool, cnt in df[df["dataset"] == ds].groupby("pool").size().items()
            }
            for ds in df["dataset"].unique()
        },
        "aitex_tiles_summary": {
            "total_tiles": 4939,
            "pool_a_clean_negatives": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['pool'] == 'POOL_A_VERIFIED_CLEAN')]).shape[0]),
            "pool_b_positive_detection": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['pool'] == 'POOL_B_POSITIVE_DETECTION')]).shape[0]),
            "pool_c_excluded_heldout": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['pool'] == 'POOL_C_EXCLUDED_HELDOUT')]).shape[0]),
            "pool_c_subthreshold_mask_filtered": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['exclusion_reason'] == 'SUBTHRESHOLD_DEFECT_MASK_FILTERED')]).shape[0]),
            "pool_c_crease_heldout": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['exclusion_reason'] == 'UNSUPPORTED_DEFECT_CLASS_CREASE')]).shape[0]),
            "pool_c_crease_roll_background": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['exclusion_reason'] == 'EXCLUDED_CREASE_ROLL_BACKGROUND')]).shape[0]),
            "pool_c_defective_roll_unannotated_bg": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['exclusion_reason'] == 'DEFECTIVE_ROLL_UNANNOTATED_BACKGROUND')]).shape[0]),
            "pool_c_missing_mask": int((df[(df['dataset'] == 'aitex_tiled_256') & (df['exclusion_reason'] == 'MISSING_SOURCE_GROUND_TRUTH_MASK')]).shape[0]),
        },
        "pool_c_exclusions": {
            reason: int(cnt)
            for reason, cnt in df[df["pool"] == "POOL_C_EXCLUDED_HELDOUT"].groupby("exclusion_reason").size().items()
        }
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"\nSaved master summary JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
