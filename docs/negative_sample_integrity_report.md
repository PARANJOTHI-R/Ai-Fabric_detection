# Dataset V2 — Final Negative-Sample Integrity Audit Report

> **Document Status**: Production Complete & Verified  
> **Date**: November 1, 2026  
> **Master Partition Manifest**: [`data_expanded_v2/metadata/sample_integrity_partition.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_partition.csv)  
> **Partition Summary JSON**: [`data_expanded_v2/metadata/sample_integrity_summary.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_summary.json)  
> **Audit Version**: `2.0_negative_sample_integrity_final`  

---

## 1. Executive Summary & Audit Objective

In industrial computer vision for textile quality control, **false-negative contamination** represents the single most dangerous failure mode during supervised model training. If an image containing a real, physical fabric defect is assigned an empty YOLO label file (`.txt` with zero bounding boxes) and ingested as a "clean negative" training sample, the object detector is actively penalized via its background loss functions for detecting that defect pattern.

The objective of this **Final Negative-Sample Integrity Audit** is to mathematically audit all empty YOLO label files across Dataset V2 candidate images, trace every cropped tile back to its source capture and segmentation mask, resolve anomalous classes (specifically **Code 025 Warp Ball** and **Code 023 Crease**), and establish a fail-safe **Three-Pool Partitioning Architecture** before dataset splitting or model training commences.

### Key Audit Findings
1. **The 43 Hidden Micro-Defect Trap**: Out of 1,926 empty tiles generated from defective AITEX line-scan strips, **43 tiles contained verified non-zero ground-truth defect pixels** from the original segmentation masks. Because their individual contour areas were smaller than the 16-pixel noise-filtering threshold ($\text{Area} < 16 \text{ px}$), the mask converter produced 0 bounding boxes. A naive script would have labeled these 43 defective patches as clean fabric negatives.
2. **Code 025 (Warp Ball) Resolved**: The 120 tiles generated from Code 025 strips produced 0 bounding boxes because the defects are micro-tangles of warp yarn measuring merely **$3 \times 4$ to $6 \times 5$ pixels** ($\text{Area} = 5.5 \text{ to } 15.5 \text{ px}$). In 5 strips, defects are present in 7 tiles but filtered by the noise gate; in 1 strip (`0100_025_08`), the source mask was missing from the original AITEX distribution. **All 120 tiles are strictly quarantined into Pool C.**
3. **Code 023 (Crease) Quarantined**: Crease represents an unsupported defect class in the canonical 4-class detector (`hole`, `objects`, `oil spot`, `thread error`). All 9 tiles with crease boxes and all 91 empty background tiles from crease strips are quarantined into Pool C to prevent structural tension artifacts from corrupting clean negative training.
4. **Master 3-Pool Partitioning Enforced**: Every candidate sample (9,755 samples total) across AITEX Tiled, TILDA-OBB, and TILDA Full has been assigned to one of three mutually exclusive pools in [`sample_integrity_partition.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_partition.csv):
   - **Pool A (Verified Clean Negatives)**: **4,020 samples** (2,820 AITEX clean tiles + 1,200 TILDA Full clean images).
   - **Pool B (Positive Detection Samples)**: **1,745 samples** with **2,166 canonical boxes** (184 AITEX tiles + 1,561 TILDA-OBB images).
   - **Pool C (Excluded / Held-Out Samples)**: **3,990 samples** (1,935 AITEX tiles + 1 TILDA-OBB empty image + 2,054 TILDA Full whole images).

---

## 2. AITEX Tile-to-Source Traceability Audit

Every one of the **4,939 generated $256 \times 256$ tiles** in [`data_expanded_v2/experiments/aitex_tiled_256/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/aitex_tiled_256) was traced back to its parent panoramic strip and corresponding binary segmentation mask in [`data_expanded_v2/raw/aitex/extracted/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/raw/aitex/extracted).

### Code-by-Code Traceability Table

| Defect Code | Source Defect Description | Panoramic Strips | Total Tiles | Valid YOLO Boxes | Tiles w/ Box | Tiles w/ Mask Pixels | Mask Pixels w/ 0 Boxes | Filtered Sub-Threshold | Clean BG Tiles | Integrity Verdict |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **`00`** | Clean Reference (Format variant) | 1 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | **Pool A** (Clean Negative) |
| **`000`** | Clean Reference Fabric | 140 | 2,800 | 0 | 0 | 0 | 0 | 0 | 2,800 | **Pool A** (Clean Negative) |
| **`002`** | Broken end | 9 | 180 | 13 | 13 | 15 | 2 | 3 | 165 | Pool B (13), Pool C (167) |
| **`006`** | Broken yarn / thick bar | 8 | 160 | 30 | 10 | 10 | 0 | 6 | 150 | Pool B (10), Pool C (150) |
| **`010`** | Broken pick | 10 | 200 | 80 | 79 | 79 | 0 | 1 | 121 | Pool B (79), Pool C (121) |
| **`016`** | Weft curling | 3 | 60 | 8 | 8 | 8 | 0 | 1 | 52 | Pool B (8), Pool C (52) |
| **`019`** | Fuzzyball | 39 | 780 | 24 | 24 | 52 | **28** | 29 | 728 | Pool B (24), Pool C (756) |
| **`022`** | Cut selvage | 9 | 180 | 14 | 14 | 15 | 1 | 1 | 165 | Pool B (14), Pool C (166) |
| **`023`** | Crease (Unsupported) | 5 | 100 | 9 | 9 | 9 | 0 | 3 | 91 | **Pool C** (100 Held-out) |
| **`025`** | Warp ball (Micro-defects) | 6 | 120 | 0 | 0 | 7 | **7** | 7 | 113 | **Pool C** (120 Quarantined) |
| **`027`** | Knots | 1 | 19 | 2 | 1 | 1 | 0 | 0 | 18 | Pool B (1), Pool C (18) |
| **`029`** | Contamination | 1 | 20 | 1 | 1 | 1 | 0 | 0 | 19 | Pool B (1), Pool C (19) |
| **`030`** | Nep | 14 | 280 | 18 | 16 | 21 | **5** | 6 | 259 | Pool B (16), Pool C (264) |
| **`036`** | Weft crack | 1 | 20 | 18 | 18 | 18 | 0 | 0 | 2 | Pool B (18), Pool C (2) |
| **TOTAL** | — | **247** | **4,939** | **217** | **193** | **236** | **43** | **57** | **4,703** | **A: 2,820 \| B: 184 \| C: 1,935** |

### Mathematical Reconciliation of AITEX Tiles
- Total Panoramic Strips: $141 \text{ clean} + 106 \text{ defective} = \mathbf{247} \text{ strips}$.
- Total Tiles Generated: $141 \times 20 + (105 \times 20 + 1 \times 19) = 2,820 + 2,119 = \mathbf{4,939} \text{ tiles}$.
- Defective Strips Tile Breakdown ($2,119$ tiles):
  - Tiles with valid bounding boxes: **193 tiles** (184 canonical defect tiles in Pool B + 9 crease defect tiles in Pool C).
  - Empty tiles ($2,119 - 193 = \mathbf{1,926}$ tiles):
    - Sub-threshold defect tiles: **43 tiles** (Mask pixels $> 0$, but contour area $< 16$ px; dropped as noise).
    - Crease roll empty background: **91 tiles** (Rolls with structural crease deformities).
    - Missing mask roll background: **20 tiles** (Strip `0100_025_08`, ungrounded).
    - Unannotated background on defective rolls: **1,772 tiles** (Clean background sections of rolls known to contain broken ends, fuzzyballs, neps, or bars).
- Complete AITEX Sum: $\text{Pool A} (2,820) + \text{Pool B} (184) + \text{Pool C} (1,935) = \mathbf{4,939} \text{ tiles}$.

---

## 3. Special Forensic Investigation 1: Code 025 (Warp Ball)

### Investigation Background
In Phase 2 reconciliation, AITEX defect code `025` (Warp ball) generated **120 tiles** across 6 panoramic line-scan strips, but produced **exactly 0 valid bounding boxes**. The audit mandated a forensic examination to determine whether defects were genuinely absent, too small to annotate, or incorrectly filtered, and to generate contact sheets of all 120 tiles and their masks.

### Detailed Forensic Data Table

| Strip ID | Fabric Type | Image Dimensions | Source Mask Status | Defect Location $(x, y)$ | Defect Dimensions $(w \times h)$ | Non-Zero Pixels | Contour Area | Tiles Overlapping Defect | Root Cause of Zero YOLO Boxes | Integrity Verdict |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|:---:|
| `0078_025_03` | Fabric 03 | $4096 \times 256$ | **Present** | $(1175, 199)$ | $5 \times 4 \text{ px}$ | 20 px | 12.0 px | `t05` (offset 1020) | Contour area $12.0 < 16 \text{ px}$ noise threshold | **Pool C** |
| `0079_025_03` | Fabric 03 | $4096 \times 256$ | **Present** | $(1354, 30)$ | $5 \times 5 \text{ px}$ | 24 px | 12.5 px | `t06` (offset 1224) | Contour area $12.5 < 16 \text{ px}$ noise threshold | **Pool C** |
| `0100_025_08` | Fabric 08 | $4096 \times 256$ | **MISSING** | Unknown | No mask | 0 px | N/A | None | Upstream dataset omitted mask file | **Pool C** |
| `0107_025_03` | Fabric 03 | $4096 \times 256$ | **Present** | $(1428, 68)$ | $6 \times 5 \text{ px}$ | 28 px | 15.5 px | `t06` & `t07` | Contour area $15.5 < 16 \text{ px}$ noise threshold | **Pool C** |
| `0108_025_03` | Fabric 03 | $4096 \times 256$ | **Present** | $(1427, 24)$ | $4 \times 4 \text{ px}$ | 16 px | 8.5 px | `t06` & `t07` | Contour area $8.5 < 16 \text{ px}$ noise threshold | **Pool C** |
| `0109_025_03` | Fabric 03 | $4096 \times 256$ | **Present** | $(1286, 165)$ | $3 \times 4 \text{ px}$ | 12 px | 5.5 px | `t06` (offset 1224) | Contour area $5.5 < 16 \text{ px}$ noise threshold | **Pool C** |

### Visual Artifacts Generated
1. **Master 120-Tile & Mask Grid**:  
   [`data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_all_120_tiles_and_masks.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_all_120_tiles_and_masks.jpg)  
   - Resolution: $3060 \times 1640$ pixels.
   - 20 columns ($t00$ to $t19$) $\times$ 6 rows (strips).
   - Each cell displays the $256 \times 256$ fabric tile and the corresponding binary segmentation mask with defect locator crosshairs.
   - Highlights the 7 micro-defect tiles in bright red (`DEFECT 12-28 px`), the 20 missing-mask tiles in purple (`NO MASK`), and the 93 roll background tiles in neutral gray (`ROLL BG`).
2. **$8\times$ Macro Microscopic Inspection**:  
   [`data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_micro_defect_investigation.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_micro_defect_investigation.jpg)  
   - Resolution: $2400 \times 1600$ pixels.
   - Shows the full $4096 \times 256$ line-scan context, the isolated $256 \times 256$ tile, the binary ground truth, and an $8\times$ nearest-neighbor macro crop with pixel grid overlay.
   - Visually confirms that warp balls are genuine physical yarn tangles (fluff balls), but are sub-scale for a $640 \times 640$ YOLO detector.

### Definitive Conclusion for Code 025
- The defects are **neither absent nor imaginary**; they are genuine physical micro-defects annotated by the textile experts of AITEX.
- However, their pixel area (5.5 to 15.5 px) falls entirely below the standard minimum area threshold (`min_area = 16 px`), causing `cv2.findContours` to discard them as sensor noise.
- **Fail-Safe Policy**: Under no circumstances may any of the 120 tiles enter Pool A. Admitting the 7 micro-defect tiles would train the detector that yarn tangles are clean fabric; admitting the remaining 113 tiles risks latent yarn irregularities from defective production runs. All 120 tiles are quarantined to **Pool C**.

---

## 4. Special Forensic Investigation 2: Code 023 (Crease)

### Investigation Background
Crease represents a macroscopic structural folding or wrinkle of the fabric web during weaving or line scanning. While Crease is annotated in AITEX (Code `023`), it is **not supported** by the canonical 4-class defect taxonomy (`hole`, `objects`, `oil spot`, `thread error`).

### Crease Sample Breakdown

| Crease Strip ID | Fabric Type | Total Tiles | Tiles with Crease Box | Empty Tiles | Crease BBoxes | Total Mask Pixels | Integrity Verdict |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `0066_023_01` | Fabric 01 | 20 | 2 (`t10`, `t11`) | 18 | 2 | 583 px | Quarantined to Pool C |
| `0067_023_01` | Fabric 01 | 20 | 1 (`t11`) | 19 | 1 | 708 px | Quarantined to Pool C |
| `0068_023_02` | Fabric 02 | 20 | 2 (`t17`, `t18`) | 18 | 2 | 1,517 px | Quarantined to Pool C |
| `0069_023_02` | Fabric 02 | 20 | 2 (`t17`, `t18`) | 18 | 2 | 1,050 px | Quarantined to Pool C |
| `0070_023_02` | Fabric 02 | 20 | 2 (`t17`, `t18`) | 18 | 2 | 682 px | Quarantined to Pool C |
| **TOTAL** | — | **100** | **9** | **91** | **9** | **4,540 px** | **All 100 Quarantined to Pool C** |

### Prevention of Crease Contamination
1. **The 9 Crease Bounding Boxes**: If forced into canonical classes (e.g., mapped to `thread error` or `objects`), the detector would be trained to flag normal fabric folds or tension drapes as thread errors, destroying precision on clean fabric folds.
2. **The 91 Empty Crease-Roll Tiles**: If assigned to Pool A as clean negatives, the model would be shown fabric with yarn angle distortions, uneven warp tension, and light gradient variations caused by the neighboring crease, confounding the baseline representation of flat clean fabric.
3. **Audit Decision**: **All 100 tiles** (9 defective + 91 unannotated roll background) are strictly quarantined to **Pool C**.

---

## 5. Master Three-Pool Partitioning Architecture

To guarantee absolute integrity across Dataset V2, all candidate samples have been partitioned into three mutually exclusive, non-overlapping pools.

```mermaid
flowchart TD
    Raw["Dataset V2 Candidate Samples (9,755 Samples)"] --> Split{"Ground-Truth Verification & Class Compatibility"}
    
    Split -->|"Confirmed Defect-Free Material (0 Defect History)"| PoolA["POOL A: Verified Clean Negatives (4,020 Images / 41.2%)"]
    Split -->|"Valid BBoxes in Canonical Classes (Hole, Object, Oil, Thread)"| PoolB["POOL B: Positive Detection Samples (1,745 Images / 17.9%)"]
    Split -->|"Ambiguous, Sub-Threshold, Crease, or Unannotated Defect BG"| PoolC["POOL C: Excluded / Held-Out Samples (3,990 Images / 40.9%)"]
    
    PoolA --> UseA["YOLO Clean Negative Training (Background Loss Anchoring)"]
    PoolB --> UseB["YOLO Bounding-Box Detection Training & Validation"]
    PoolC --> UseC["Quarantined / Held-Out (Zero Detector Contamination)"]
```

### Complete Cross-Dataset Pool Distribution

| Dataset Source | Total Samples | Pool A (Verified Clean Negatives) | Pool B (Positive Detection Samples) | Pool C (Excluded / Held-Out) | Valid Bounding Boxes | Usable Detection Set $(A + B)$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **AITEX Tiled ($256 \times 256$)** | 4,939 | **2,820** (57.1%) | **184** (3.7%) | **1,935** (39.2%) | 208 canonical | 3,004 |
| **TILDA-OBB (Horizontal YOLO)** | 1,562 | **0** (0.0%) | **1,561** (99.9%) | **1** (0.1%) | 1,958 canonical | 1,561 |
| **TILDA Full (Reference Plates)** | 3,254 | **1,200** (36.9%) | **0** (0.0%) | **2,054** (63.1%) | 0 (Whole image) | 1,200 |
| **GRAND TOTAL** | **9,755** | **4,020** (41.2%) | **1,745** (17.9%) | **3,990** (40.9%) | **2,166** | **5,765** |

### Detailed Breakdown of Pool C Exclusions (3,990 Samples)

| Dataset | Exclusion Reason Code | Sample Count | Root Cause Analysis |
|---|---|:---:|---|
| `aitex_tiled_256` | `DEFECTIVE_ROLL_UNANNOTATED_BACKGROUND` | 1,772 | Empty $256 \times 256$ tiles cut from defective panoramic rolls. Excluded to prevent latent roll tension/bleed artifacts from corrupting clean negative baseline. |
| `aitex_tiled_256` | `EXCLUDED_CREASE_ROLL_BACKGROUND` | 91 | Unannotated tiles cut from rolls containing structural creases (Code 023). |
| `aitex_tiled_256` | `SUBTHRESHOLD_DEFECT_MASK_FILTERED` | 43 | Contains genuine mask defect pixels, but contour area $< 16$ px noise gate (Code 019: 28, Code 025: 7, Code 030: 5, Code 002: 2, Code 022: 1). |
| `aitex_tiled_256` | `MISSING_SOURCE_GROUND_TRUTH_MASK` | 20 | All tiles from strip `0100_025_08` where upstream AITEX distribution omitted the ground-truth mask file. Completely ungrounded. |
| `aitex_tiled_256` | `UNSUPPORTED_DEFECT_CLASS_CREASE` | 9 | Defective tiles containing crease bounding boxes. Crease is non-canonical. |
| `tilda_obb` | `ZERO_BOX_DEFECT_SAMPLE_EMPTY_OBB` | 1 | Image `c3r1e1n18` where original Roboflow annotation had a degenerate single-point box that collapsed to zero area. |
| `tilda_full` | `WHOLE_IMAGE_DEFECT_NO_YOLO_BOXES` | 1,948 | Defective whole-image samples (`e1`, `e2`, `e3`, `e4`, `e5`) lacking bounding-box annotations. Usable for classifier, but held out from YOLO. |
| `tilda_full` | `CATALOG_OVERVIEW_REFERENCE_PLATE` | 106 | Overview reference sheets and catalog cards. |
| **TOTAL** | — | **3,990** | **100% Accounted For and Quarantined** |

### Detailed Breakdown of Pool B Canonical Detection Samples (1,745 Samples / 2,166 Boxes)

| Canonical Class | AITEX Defective Tiles | AITEX BBoxes | TILDA-OBB Images | TILDA-OBB BBoxes | Total Positive Images | Total Canonical BBoxes |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`hole`** | 14 | 14 | 386 | 544 | 400 | **558** |
| **`objects`** | 24 | 24 | 401 | 441 | 425 | **465** |
| **`oil spot`** | 1 | 1 | 387 | 449 | 388 | **450** |
| **`thread error`** | 145 | 169 | 439 | 524 | 584 | **693** |
| **TOTAL** | **184** | **208** | **1,561** | **1,958** | **1,745** | **2,166** |

*(Note: Multi-defect images in TILDA-OBB contain boxes from more than one class; individual component counts reflect total occurrences).*

---

## 6. Verification Artifacts & Reproducibility

All scripts, datasets, and manifests have been generated directly against actual filesystem evidence and verified:

1. **Master Partition Manifest**:  
   [`data_expanded_v2/metadata/sample_integrity_partition.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_partition.csv)  
   Contains 9,755 rows, with exact tracing columns: `sample_id`, `dataset`, `source_strip_id`, `source_defect_code`, `source_strip_is_defective`, `has_ground_truth_defect`, `gt_defect_pixel_count`, `valid_bounding_boxes`, `filtered_by_threshold`, `eligible_clean_negative`, `canonical_class`, `pool`, `exclusion_reason`.
2. **Partition Summary JSON**:  
   [`data_expanded_v2/metadata/sample_integrity_summary.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_summary.json)  
   Machine-readable audit metadata for training pipeline loaders.
3. **Master Inventory Registry**:  
   [`data_expanded_v2/metadata/dataset_v2_inventory.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_inventory.csv)  
   Updated with audited clean (2,820), defective (184), and held-out (1,935) counts.
4. **Audit State File**:  
   [`data_expanded_v2/metadata/dataset_v2_audit.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_audit.json)  
   Updated to version `2.0_negative_sample_integrity_final`.
5. **Contact Sheets**:  
   - [`data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_all_120_tiles_and_masks.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_all_120_tiles_and_masks.jpg)
   - [`data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_micro_defect_investigation.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/negative_sample_integrity/cs_aitex_code025_micro_defect_investigation.jpg)

---

## 7. Next Steps & Splitting Guardrails

With the Negative-Sample Integrity Audit complete and verified, the project can safely proceed to **Dataset V2 Partition Splitting (Train / Validation / Test)** under the following strict guardrails:

1. **Group-Aware Splitting**:
   - All tiles originating from the same AITEX panoramic strip (`source_strip_id`) must remain grouped within the same split (Train, Val, or Test). Tiles from the same continuous fabric roll must never cross split boundaries.
   - All captures of the same TILDA fabric sample (`c{i}r{j}`) across angles and illuminations must be grouped together to eliminate visual identity leakage.
2. **Enforce Three-Pool Isolation**:
   - **Pool A** provides the clean negative background samples. A controlled negative-to-positive ratio (e.g., $1:1$ or $1.5:1$) should be sampled to prevent background class dominance.
   - **Pool B** provides all positive detection training and validation samples.
   - **Pool C** remains strictly excluded from YOLO training and evaluation splits.
3. **Preserve Production Pipeline**:
   - As mandated by AGENTS.md, all production model weights (`results/yolov8s_fabric_full/weights/best.pt`, `backend/models/fabric_classifier_best.pth`), API endpoints (`backend/main.py`), and frontend dashboards remain completely untouched throughout this data preparation phase.

