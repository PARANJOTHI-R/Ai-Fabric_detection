#!/usr/bin/env python3
"""
Dataset V2 — Phase 3: Group-Aware Train / Validation / Test Split Generator
==========================================================================
Generates leakage-resistant Train (80%), Validation (10%), and Test (10%) splits
for Dataset V2 with strict group-level isolation:
  - AITEX continuous line-scan panoramic strip grouping (zero patch leakage).
  - TILDA capture session & physical defect run grouping (zero angle / derivative leakage).
  - Strict exclusion of Pool C (quarantined / ambiguous / held-out samples).
  - Balanced representation of all 4 canonical defect classes + clean negatives.
  - Balanced representation of white/half-white, patterned/striped, and textured substrates.
"""

import os
import re
import json
import pathlib
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()

# Input Paths
PARTITION_CSV = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "sample_integrity_partition.csv"
AITEX_IMG_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "images"
AITEX_LBL_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "labels"
TILDA_OBB_RAW_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_obb" / "extracted" / "TILDA-OBB" / "TILDA-OBB" / "TILDA-OBB-ALL"
TILDA_OBB_LBL_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "tilda_obb_horizontal_yolo" / "labels"
TILDA_FULL_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_full" / "extracted"
TILDA_FULL_CLEAN_LBL_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "tilda_full_clean_labels"

# Output Paths
SPLITS_DIR = PROJECT_ROOT / "data_expanded_v2" / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
SPLIT_SUMMARY_JSON = SPLITS_DIR / "split_summary.json"


def main():
    print("=" * 80)
    print(" DATASET V2 — PHASE 3: GROUP-AWARE SPLIT GENERATION")
    print("=" * 80)

    # 1. Load Partition Manifest
    print("\n[Step 1/6] Loading master partition manifest...")
    df = pd.read_csv(PARTITION_CSV)
    print(f"Total rows in partition manifest: {len(df)}")

    # 2. Filter Pool A and Pool B only
    eligible = df[df["pool"].isin(["POOL_A_VERIFIED_CLEAN", "POOL_B_POSITIVE_DETECTION"])].copy()
    print(f"Eligible Pool A & B samples: {len(eligible)}")

    # 3. Quarantine Ambiguous Samples
    # A. 40 digit-named samples in TILDA-OBB lacking provenance
    # B. Conflicting sample c2r3e0n50 (clean in TILDA Full, hole in TILDA-OBB)
    ambiguous_mask = (eligible["sample_id"].str.contains("c2r3e0n50")) | (eligible["source_defect_code"] == "unknown")
    ambiguous_count = ambiguous_mask.sum()
    print(f"Quarantining {ambiguous_count} ambiguous / conflicting samples...")
    eligible = eligible[~ambiguous_mask].copy().reset_index(drop=True)
    print(f"Sanitized eligible samples for splitting: {len(eligible)}")

    # 4. Ensure Label Files Exist for TILDA Full Clean Negatives
    print("\n[Step 2/6] Verifying/generating label files for TILDA Full clean negatives...")
    TILDA_FULL_CLEAN_LBL_DIR.mkdir(parents=True, exist_ok=True)
    tilda_full_samples = eligible[eligible["dataset"] == "tilda_full"]
    generated_empty_labels = 0
    for s_name in tilda_full_samples["sample_id"]:
        stem = pathlib.Path(s_name).stem
        lbl_p = TILDA_FULL_CLEAN_LBL_DIR / f"{stem}.txt"
        if not lbl_p.exists():
            lbl_p.write_text("", encoding="utf-8")
            generated_empty_labels += 1
    print(f"Created {generated_empty_labels} explicit empty label files in {TILDA_FULL_CLEAN_LBL_DIR.name}/")

    # 5. Build Image and Label File Lookups
    print("\n[Step 3/6] Mapping file paths and provenance metadata...")
    # Index TILDA-OBB images
    tilda_obb_img_map = {}
    for p in TILDA_OBB_RAW_DIR.rglob("*.jpg"):
        tilda_obb_img_map[p.stem] = p

    # Index TILDA Full images
    tilda_full_img_map = {}
    for p in TILDA_FULL_DIR.rglob("*.tif*"):
        tilda_full_img_map[p.name] = p

    group_keys = []
    fabric_groups = []
    image_paths = []
    label_paths = []

    missing_images = []
    missing_labels = []

    for idx, r in eligible.iterrows():
        ds = r["dataset"]
        s_id = r["sample_id"]
        strip_id = r["source_strip_id"]

        if ds == "aitex_tiled_256":
            group_key = f"aitex_strip_{strip_id}"
            parts = strip_id.split("_")
            fab_code = parts[2] if len(parts) > 2 else "00"
            if fab_code in ("01", "02", "05"):
                fab_type = "WHITE_HALF_WHITE"
            else:
                fab_type = "PATTERNED_STRIPED"

            img_p = AITEX_IMG_DIR / f"{s_id}.png"
            lbl_p = AITEX_LBL_DIR / f"{s_id}.txt"

        elif ds == "tilda_obb":
            m = re.search(r"c(\d+)r(\d+)e(\d+)n(\d+)", s_id)
            if m:
                c, rep, e, n = m.groups()
                group_key = f"tilda_run_c{c}r{rep}e{e}"
                if c == "1":
                    fab_type = "WHITE_HALF_WHITE"
                elif c in ("2", "3"):
                    fab_type = "PATTERNED_STRIPED"
                else:
                    fab_type = "DARK_TEXTURED"
            else:
                group_key = f"tilda_unknown_{strip_id}"
                fab_type = "UNKNOWN"

            img_p = tilda_obb_img_map.get(s_id)
            lbl_p = TILDA_OBB_LBL_DIR / f"{s_id}.txt"

        else: # tilda_full
            m = re.search(r"c(\d+)r(\d+)e(\d+)n(\d+)", s_id)
            if m:
                c, rep, e, n = m.groups()
                group_key = f"tilda_run_c{c}r{rep}e{e}"
                if c == "1":
                    fab_type = "WHITE_HALF_WHITE"
                elif c in ("2", "3"):
                    fab_type = "PATTERNED_STRIPED"
                else:
                    fab_type = "DARK_TEXTURED"
            else:
                group_key = f"tilda_unknown_{strip_id}"
                fab_type = "UNKNOWN"

            img_p = tilda_full_img_map.get(s_id)
            stem = pathlib.Path(s_id).stem
            lbl_p = TILDA_FULL_CLEAN_LBL_DIR / f"{stem}.txt"

        # Check existence
        if img_p is None or not img_p.exists():
            missing_images.append(s_id)
        if lbl_p is None or not lbl_p.exists():
            missing_labels.append(s_id)

        group_keys.append(group_key)
        fabric_groups.append(fab_type)
        image_paths.append(str(img_p) if img_p else "")
        label_paths.append(str(lbl_p) if lbl_p else "")

    eligible["source_grouping_key"] = group_keys
    eligible["fabric_group"] = fabric_groups
    eligible["image_path"] = image_paths
    eligible["label_path"] = label_paths

    print(f"  Missing images: {len(missing_images)}")
    print(f"  Missing labels: {len(missing_labels)}")
    if missing_images or missing_labels:
        raise RuntimeError("Integrity check failed: missing image or label files on disk.")

    # 6. Extract Bounding Boxes per Group
    print("\n[Step 4/6] Parsing bounding boxes and group-level strata...")
    class_name_map = {0: "hole", 1: "objects", 2: "oil spot", 3: "thread error"}
    aitex_refined = {
        "002": "thread error", "006": "thread error", "010": "thread error",
        "016": "thread error", "019": "objects", "022": "hole",
        "027": "thread error", "029": "oil spot", "030": "thread error", "036": "thread error"
    }

    group_boxes = defaultdict(Counter)
    sample_box_counts = []

    for idx, r in eligible.iterrows():
        g = r["source_grouping_key"]
        ds = r["dataset"]
        lbl_p = pathlib.Path(r["label_path"])
        n_b = 0
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    n_b += 1
                    if ds == "aitex_tiled_256":
                        code = r["source_defect_code"]
                        mapped_cls = aitex_refined.get(code, "thread error")
                    else:
                        cid = int(line.split()[0])
                        mapped_cls = class_name_map.get(cid, "unknown")
                    group_boxes[g][mapped_cls] += 1
        sample_box_counts.append(n_b)

    eligible["valid_bounding_boxes"] = sample_box_counts

    # 7. Group Aggregation
    groups = eligible.groupby("source_grouping_key").agg({
        "sample_id": "count",
        "dataset": "first",
        "fabric_group": "first",
        "pool": lambda x: "CLEAN" if set(x) == {"POOL_A_VERIFIED_CLEAN"} else "DEFECTIVE",
    }).reset_index()

    groups.rename(columns={"sample_id": "num_samples"}, inplace=True)
    for cls in ["hole", "objects", "oil spot", "thread error"]:
        groups[f"box_{cls}"] = groups["source_grouping_key"].map(lambda g: group_boxes[g][cls])

    primary_classes = []
    for idx, r in groups.iterrows():
        if r["pool"] == "CLEAN":
            primary_classes.append("clean")
        else:
            box_counts = {cls: r[f"box_{cls}"] for cls in ["hole", "objects", "oil spot", "thread error"]}
            top = max(box_counts, key=box_counts.get)
            primary_classes.append(top if box_counts[top] > 0 else "defective_other")

    groups["primary_class"] = primary_classes
    groups["stratum"] = groups["primary_class"] + "_" + groups["fabric_group"] + "_" + groups["dataset"]

    print(f"Total atomic groups: {len(groups)}")
    print(f"Total strata: {groups['stratum'].nunique()}")

    # 8. Stratified Multi-Objective Group Allocation
    print("\n[Step 5/6] Executing stratified group allocation...")
    np.random.seed(123)

    target_total = len(eligible)
    target_train = int(target_total * 0.80)
    target_val = int(target_total * 0.10)
    target_test = target_total - target_train - target_val

    split_map = {}
    train_cnt = 0
    val_cnt = 0
    test_cnt = 0

    train_boxes = Counter()
    val_boxes = Counter()
    test_boxes = Counter()

    defect_strata = [s for s in groups["stratum"].unique() if not s.startswith("clean")]
    clean_strata = [s for s in groups["stratum"].unique() if s.startswith("clean")]

    for s_list in [defect_strata, clean_strata]:
        for stratum in s_list:
            s_df = groups[groups["stratum"] == stratum].copy()
            s_records = s_df.to_dict("records")
            np.random.shuffle(s_records)
            s_records.sort(key=lambda x: x["num_samples"], reverse=True)

            n_g = len(s_records)
            for i, g in enumerate(s_records):
                g_name = g["source_grouping_key"]
                g_sz = g["num_samples"]
                g_b = {cls: g[f"box_{cls}"] for cls in ["hole", "objects", "oil spot", "thread error"]}

                # Round robin distribution for strata with >= 3 groups
                if n_g >= 3 and i == 1 and val_cnt + g_sz <= target_val + 50:
                    dest = "val"
                elif n_g >= 3 and i == 2 and test_cnt + g_sz <= target_test + 50:
                    dest = "test"
                else:
                    def_train = (target_train - train_cnt) / target_train
                    def_val = (target_val - val_cnt) / target_val
                    def_test = (target_test - test_cnt) / target_test

                    top_c = g["primary_class"]
                    if top_c != "clean":
                        need_val = (val_boxes[top_c] == 0) and (val_cnt + g_sz <= target_val + 40)
                        need_test = (test_boxes[top_c] == 0) and (test_cnt + g_sz <= target_test + 40)
                        if need_val and not need_test:
                            dest = "val"
                        elif need_test and not need_val:
                            dest = "test"
                        elif need_val and need_test:
                            dest = "val" if def_val >= def_test else "test"
                        else:
                            if def_val >= def_test and def_val > def_train and val_cnt + g_sz <= target_val + 40:
                                dest = "val"
                            elif def_test > def_train and test_cnt + g_sz <= target_test + 40:
                                dest = "test"
                            else:
                                dest = "train"
                    else:
                        if def_val >= def_test and def_val > def_train and val_cnt + g_sz <= target_val + 40:
                            dest = "val"
                        elif def_test > def_train and test_cnt + g_sz <= target_test + 40:
                            dest = "test"
                        else:
                            dest = "train"

                split_map[g_name] = dest
                if dest == "train":
                    train_cnt += g_sz
                    for c, v in g_b.items(): train_boxes[c] += v
                elif dest == "val":
                    val_cnt += g_sz
                    for c, v in g_b.items(): val_boxes[c] += v
                else:
                    test_cnt += g_sz
                    for c, v in g_b.items(): test_boxes[c] += v

    eligible["split"] = eligible["source_grouping_key"].map(split_map)

    # 9. Format CSV Columns as Required
    export_columns = [
        "sample_id",
        "dataset",
        "source_strip_id",
        "pool",
        "canonical_class",
        "image_path",
        "label_path",
        "fabric_group",
        "source_grouping_key"
    ]

    train_df = eligible[eligible["split"] == "train"][export_columns].copy()
    val_df = eligible[eligible["split"] == "val"][export_columns].copy()
    test_df = eligible[eligible["split"] == "test"][export_columns].copy()

    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    print(f"\nWrote Train split CSV: {TRAIN_CSV} ({len(train_df)} rows)")
    print(f"Wrote Val split CSV  : {VAL_CSV} ({len(val_df)} rows)")
    print(f"Wrote Test split CSV : {TEST_CSV} ({len(test_df)} rows)")

    # 10. Rigorous Validation Checks
    print("\n[Step 6/6] Executing mandatory validation checks...")

    # Check 1: Group Leakage
    train_groups_set = set(train_df["source_grouping_key"])
    val_groups_set = set(val_df["source_grouping_key"])
    test_groups_set = set(test_df["source_grouping_key"])

    leak_tr_val = train_groups_set.intersection(val_groups_set)
    leak_tr_te = train_groups_set.intersection(test_groups_set)
    leak_val_te = val_groups_set.intersection(test_groups_set)

    print(f"  Check 1: Group leakage train/val: {len(leak_tr_val)}")
    print(f"  Check 1: Group leakage train/test: {len(leak_tr_te)}")
    print(f"  Check 1: Group leakage val/test  : {len(leak_val_te)}")
    assert len(leak_tr_val) == 0 and len(leak_tr_te) == 0 and len(leak_val_te) == 0, "Group leakage detected!"

    # Check 2: AITEX source strip leakage
    tr_aitex_strips = set(train_df[train_df["dataset"] == "aitex_tiled_256"]["source_strip_id"])
    val_aitex_strips = set(val_df[val_df["dataset"] == "aitex_tiled_256"]["source_strip_id"])
    te_aitex_strips = set(test_df[test_df["dataset"] == "aitex_tiled_256"]["source_strip_id"])

    assert len(tr_aitex_strips.intersection(val_aitex_strips)) == 0, "AITEX strip leaked between train and val!"
    assert len(tr_aitex_strips.intersection(te_aitex_strips)) == 0, "AITEX strip leaked between train and test!"
    assert len(val_aitex_strips.intersection(te_aitex_strips)) == 0, "AITEX strip leaked between val and test!"
    print("  Check 2: AITEX strip cross-split leakage: ZERO")

    # Check 3: TILDA source image derivative leakage
    # Verify no c{i}r{j}e{k}n{l} exists in more than one split
    def extract_tilda_base(s):
        m = re.search(r"(c\d+r\d+e\d+n\d+)", s)
        return m.group(1) if m else s

    tr_tilda_bases = set(train_df[train_df["dataset"].isin(["tilda_full", "tilda_obb"])]["sample_id"].map(extract_tilda_base))
    val_tilda_bases = set(val_df[val_df["dataset"].isin(["tilda_full", "tilda_obb"])]["sample_id"].map(extract_tilda_base))
    te_tilda_bases = set(test_df[test_df["dataset"].isin(["tilda_full", "tilda_obb"])]["sample_id"].map(extract_tilda_base))

    assert len(tr_tilda_bases.intersection(val_tilda_bases)) == 0, "TILDA base image leaked train/val!"
    assert len(tr_tilda_bases.intersection(te_tilda_bases)) == 0, "TILDA base image leaked train/test!"
    assert len(val_tilda_bases.intersection(te_tilda_bases)) == 0, "TILDA base image leaked val/test!"
    print("  Check 3: TILDA source image derivative leakage: ZERO")

    # Check 4: No Pool C samples
    all_pools = set(train_df["pool"]).union(set(val_df["pool"])).union(set(test_df["pool"]))
    assert "POOL_C_EXCLUDED_HELDOUT" not in all_pools, "Pool C sample found in splits!"
    print("  Check 4: Pool C inclusion: ZERO (All Pool C samples excluded)")

    # Check 5: Duplicate Sample IDs
    all_sample_ids = list(train_df["sample_id"]) + list(val_df["sample_id"]) + list(test_df["sample_id"])
    assert len(all_sample_ids) == len(set(all_sample_ids)), "Duplicate sample IDs found across splits!"
    print(f"  Check 5: Duplicate sample IDs: ZERO (All {len(all_sample_ids)} sample IDs are strictly unique)")

    # Check 6: Missing files check
    for path_col in ["image_path", "label_path"]:
        for df_split, split_name in [(train_df, "Train"), (val_df, "Val"), (test_df, "Test")]:
            for p_str in df_split[path_col]:
                if not pathlib.Path(p_str).exists():
                    raise FileNotFoundError(f"{split_name} {path_col} file missing on disk: {p_str}")
    print("  Check 6: Missing files check: ZERO (100% of images and labels verified on disk)")

    # 11. Compile Summary JSON
    summary_data = {
        "split_version": "2.0_group_aware_stratified",
        "target_percentages": {"train": 80.0, "val": 10.0, "test": 10.0},
        "actual_percentages": {
            "train": round(len(train_df) / len(eligible) * 100, 2),
            "val": round(len(val_df) / len(eligible) * 100, 2),
            "test": round(len(test_df) / len(eligible) * 100, 2)
        },
        "sample_counts": {
            "total": len(eligible),
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df)
        },
        "group_counts": {
            "total": len(groups),
            "train": len(train_groups_set),
            "val": len(val_groups_set),
            "test": len(test_groups_set)
        },
        "clean_defect_breakdown": {
            sp: {
                pool: int(cnt)
                for pool, cnt in eligible[eligible["split"] == sp].groupby("pool").size().items()
            }
            for sp in ["train", "val", "test"]
        },
        "canonical_bounding_boxes": {
            sp: {
                cls: int(cnt)
                for cls, cnt in (train_boxes if sp == "train" else (val_boxes if sp == "val" else test_boxes)).items()
            }
            for sp in ["train", "val", "test"]
        },
        "fabric_substrate_breakdown": {
            sp: {
                fab: int(cnt)
                for fab, cnt in eligible[eligible["split"] == sp].groupby("fabric_group").size().items()
            }
            for sp in ["train", "val", "test"]
        },
        "dataset_breakdown": {
            sp: {
                ds: int(cnt)
                for ds, cnt in eligible[eligible["split"] == sp].groupby("dataset").size().items()
            }
            for sp in ["train", "val", "test"]
        },
        "quarantined_samples": {
            "total": int(ambiguous_count),
            "reasons": {
                "conflicting_ground_truth_c2r3e0n50": 2,
                "missing_specimen_provenance_tilda_obb_digit": 40
            }
        }
    }

    with open(SPLIT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nWrote split summary JSON: {SPLIT_SUMMARY_JSON}")

    print("\n" + "=" * 80)
    print(" ALL VALIDATION CHECKS PASSED PERFECTLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
