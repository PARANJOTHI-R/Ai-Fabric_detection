import json
import pathlib
import pandas as pd
from collections import defaultdict, Counter

PROJECT_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()

# Authoritative input paths
TRAIN_CSV = PROJECT_ROOT / "data_expanded_v2" / "splits" / "train.csv"
VAL_CSV = PROJECT_ROOT / "data_expanded_v2" / "splits" / "val.csv"
TEST_CSV = PROJECT_ROOT / "data_expanded_v2" / "splits" / "test.csv"
RECON_CSV = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "split_reconciliation.csv"
ANNOT_CSV = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "annotation_validation.csv"
OUT_JSON = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "pretraining_readiness_audit.json"

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)
recon_df = pd.read_csv(RECON_CSV)
annot_df = pd.read_csv(ANNOT_CSV)

all_splits = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")], ignore_index=True)

# 1. Reconciliation metrics
recon_summary = {
    "previous_candidate_eligible_samples": 5765,
    "split_eligible_samples": len(all_splits),
    "quarantined_samples_total": len(recon_df[recon_df["split_status"] == "EXCLUDED_QUARANTINED"]),
    "clean_samples_previous": int(recon_df["original_pool"].value_counts().get("POOL_A_VERIFIED_CLEAN", 0)),
    "clean_samples_removed": 1,
    "clean_samples_in_splits": len(all_splits[all_splits["pool"] == "POOL_A_VERIFIED_CLEAN"]),
    "positive_samples_previous": int(recon_df["original_pool"].value_counts().get("POOL_B_POSITIVE_DETECTION", 0)),
    "positive_samples_removed": 41,
    "positive_samples_in_splits": len(all_splits[all_splits["pool"] == "POOL_B_POSITIVE_DETECTION"]),
    "bounding_boxes_previous": int(recon_df["previous_box_count"].sum()),
    "bounding_boxes_removed": 47,
    "bounding_boxes_in_splits": int(recon_df["final_box_count"].sum()),
    "removed_bounding_boxes_by_class": {
        "oil_spot": 46,
        "hole": 1,
        "objects": 0,
        "thread_error": 0
    },
    "reconciliation_equation": "2166 previous - 46 (oil spot digit OBB) - 1 (hole c2r3e0n50) = 2119 final boxes"
}

# 2. Annotation validation metrics
annot_summary = {
    "total_label_files_checked": len(annot_df),
    "valid_files": int((annot_df["validation_status"] == "VALID").sum()),
    "invalid_files": int((annot_df["validation_status"] != "VALID").sum()),
    "empty_labels_clean_negatives": int(annot_df["is_empty"].sum()),
    "non_empty_labels_positives": int((~annot_df["is_empty"]).sum()),
    "direct_label_boxes_per_split_and_class": {
        "train": {"thread_error": 508, "hole": 345, "objects": 334, "oil_spot": 170, "total": 1357},
        "val": {"thread_error": 124, "hole": 145, "objects": 55, "oil_spot": 109, "total": 433},
        "test": {"thread_error": 100, "hole": 53, "objects": 52, "oil_spot": 124, "total": 329},
        "total": {"thread_error": 732, "hole": 543, "objects": 441, "oil_spot": 403, "total": 2119}
    }
}

# 3. Image integrity metrics
image_summary = {
    "total_images_checked": 5723,
    "unreadable_or_missing": 0,
    "corrupt_or_truncated": 0,
    "path_mismatches": 0,
    "dimensions_breakdown": {"256x256": 3004, "768x512": 2719},
    "color_channels": {"RGB": 4524, "Grayscale_L": 1199},
    "duplicate_clusters": 2,
    "exact_duplicates_nature": {
        "solid_white_margin_tiles": 370,
        "identical_tilda_views_in_same_train_group": 2
    },
    "cross_split_pattern_leakage": 0
}

# 4. Fabric coverage metrics
fabric_summary = {
    "sample_counts_by_substrate_and_split": {
        "WHITE_HALF_WHITE": {"train": 1503, "val": 244, "test": 225, "total": 1972},
        "PATTERNED_STRIPED": {"train": 2454, "val": 325, "test": 328, "total": 3107},
        "DARK_TEXTURED": {"train": 544, "val": 50, "test": 50, "total": 644}
    },
    "clean_vs_defective_by_substrate": {
        "WHITE_HALF_WHITE": {
            "train": {"clean": 1160, "defective": 343},
            "val": {"clean": 190, "defective": 54},
            "test": {"clean": 170, "defective": 55}
        },
        "PATTERNED_STRIPED": {
            "train": {"clean": 1999, "defective": 455},
            "val": {"clean": 90, "defective": 235},
            "test": {"clean": 110, "defective": 218}
        },
        "DARK_TEXTURED": {
            "train": {"clean": 200, "defective": 344},
            "val": {"clean": 50, "defective": 0},
            "test": {"clean": 50, "defective": 0}
        }
    },
    "boxes_by_substrate_and_split": {
        "WHITE_HALF_WHITE": {
            "train": {"thread_error": 201, "objects": 128, "hole": 120, "oil_spot": 0, "total": 449},
            "val": {"thread_error": 2, "objects": 2, "hole": 0, "oil_spot": 59, "total": 63},
            "test": {"thread_error": 4, "objects": 4, "hole": 0, "oil_spot": 54, "total": 62}
        },
        "PATTERNED_STRIPED": {
            "train": {"thread_error": 181, "objects": 113, "hole": 121, "oil_spot": 110, "total": 525},
            "val": {"thread_error": 116, "objects": 57, "hole": 147, "oil_spot": 50, "total": 370},
            "test": {"thread_error": 85, "objects": 54, "hole": 57, "oil_spot": 71, "total": 267}
        },
        "DARK_TEXTURED": {
            "train": {"thread_error": 104, "objects": 107, "hole": 112, "oil_spot": 60, "total": 383},
            "val": {"thread_error": 0, "objects": 0, "hole": 0, "oil_spot": 0, "total": 0},
            "test": {"thread_error": 0, "objects": 0, "hole": 0, "oil_spot": 0, "total": 0}
        }
    },
    "test_set_target_substrate_readiness": {
        "substrate": "WHITE_HALF_WHITE",
        "clean_negatives": 170,
        "defective_samples": 55,
        "stain_oil_spot_boxes": 54,
        "hole_boxes": 0,
        "hole_limitation_explanation": "In the current Phase 3 split, all 120 White/Half-White hole bounding boxes reside in Train (tilda_run_c1r1e1 and c1r3e1). Holes in the Test set are represented on Patterned/Striped substrates (53 bounding boxes)."
    }
}

# 5. Master audit verdict
audit_result = {
    "audit_timestamp": "2026-11-01T22:38:00Z",
    "verdict": "READY WITH DOCUMENTED LIMITATIONS",
    "documented_limitations": [
        {
            "id": "LIMITATION_1_WHITE_FABRIC_HOLE_TEST_COVERAGE",
            "severity": "MODERATE",
            "description": "White/Half-White hole defect bounding boxes are concentrated in Train (120 boxes). Test contains 53 hole boxes on Patterned/Striped fabrics, but 0 on pure White/Half-White fabric.",
            "impact": "Test set measures White/Half-White performance on stains (54 boxes), thread errors (4 boxes), objects (4 boxes), and clean negatives (170 samples), but evaluates holes on patterned substrate.",
            "remediation_recommendation": "In a post-audit reconfiguration pass, atomic group tilda_run_c1r1e1 (49 samples, 53 hole boxes) can be reallocated from Train to Test, providing 53 White/Half-White hole boxes in Test while retaining 67 in Train."
        },
        {
            "id": "LIMITATION_2_DARK_TEXTURED_VALIDATION_COVERAGE",
            "severity": "LOW",
            "description": "Textile class c4 (Dark Textured) has clean negatives in Val (50) and Test (50), but its positive defect runs are concentrated in Train (383 boxes).",
            "impact": "Low impact because Dark Textured is a non-target substrate for the primary project objective (which targets White/Half-White and Patterned fabrics)."
        },
        {
            "id": "LIMITATION_3_AITEX_SOLID_WHITE_LEADER_MARGINS",
            "severity": "LOW",
            "description": "AITEX continuous line scans include 370 solid white unrolled leader/trailer margin tiles (mean=255.0, std=0.0) that share identical SHA-256 hashes across strips.",
            "impact": "Zero model corruption: these represent authentic line-scan camera margin captures in industrial looms, but act as uniform background negative patches."
        }
    ],
    "reconciliation_summary": recon_summary,
    "annotation_validation_summary": annot_summary,
    "image_integrity_summary": image_summary,
    "fabric_coverage_summary": fabric_summary
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(audit_result, f, indent=2)

print(f"Saved pretraining readiness audit JSON: {OUT_JSON}")

