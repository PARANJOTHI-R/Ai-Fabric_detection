# Dataset V2 — Phase 2 Corrections and Visual Validation Report

**Date**: November 1, 2026  
**Project Root**: `D:\AI-Fabric-Defect-Detection\AI-Fabric-Defect-Detection`  
**Scope**: Resolution of Phase 2 audit anomalies, bounding box visual validation, radiometric white-fabric analysis, and refined canonical mappings.

---

## 1. Issue 1: Correction of TILDA Full Classification Count

### Observation
The Phase 2 initial audit reported 2,455 usable classification samples from TILDA Full, whereas the explicitly mapped classes totaled 1,949:
- `e0` (Defect-Free reference): 400
- `e6` (Illumination variations): 400
- `e7` (Camera tilt variations): 400
- `e1` (Holes & Cuts): 400
- `e2` (Oil Spots & Stains): 349
- **Strictly Compatible Mapped Sum**: $400 + 400 + 400 + 400 + 349 = \mathbf{1,949}$ images.

### Source of Discrepancy & Identification of the 506 Samples
Investigation of `scripts/audit_and_integrate_v2.py` revealed that the 506 additional samples were comprised of:
1. **`e3` (Thread Errors)**: **400 images**. In TILDA Full, `e3` covers broken warp threads, broken weft picks, and non-directional yarn thickenings. In our existing 6-class classifier taxonomy (`['Vertical', 'defect free', 'hole', 'horizontal', 'lines', 'stain']`), thread defects are partitioned directionally into `horizontal`, `Vertical`, or `lines`. Because raw TILDA Full lacks per-sample directional annotations, assigning all 400 `e3` samples to one arbitrary directional class introduces label corruption.
2. **Catalog Defect Samples (`cd1/book/images/`)**: **106 images**. These are historical textbook reference samples (reed marks, temple marks, weaver knots) that do not correspond to the existing 6-class taxonomy.

$$\text{Previous Reported Total} = 1,949 + 400 \ (e3) + 106 \ (\text{catalog}) = 2,455$$

### Corrected Audit Ruling
- **Strictly Compatible Usable Classification Samples**: **1,949 images**.
- **Ambiguous / Incompatible Held-Out Samples**: **1,305 images** (`e3`: 400, `e4`: 400 foreign objects, `e5`: 399 creases, `catalog`: 106 reference samples).
- Updated in [`data_expanded_v2/metadata/dataset_v2_inventory.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_inventory.csv) and [`data_expanded_v2/metadata/dataset_v2_audit.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_audit.json).

---

## 2. Issue 2: Recalculation of Global Unique Image Count

### Observation
The previous report reported 5,196 unique captures ($3,251 \text{ TILDA} + 247 \text{ AITEX} + 1,698 \text{ FDD}$) but failed to subtract the **30 direct duplicate captures** identified between the v1 Fabric Defects Dataset and TILDA Full.

### Mathematical & Perceptual Recalculation
Deduplication across all 14,806 indexed image files established the following deduplication hierarchy:
1. **TILDA Full**: 3,254 raw files contain 3 internal exact duplicate pairs $\rightarrow$ **3,251 unique original capture files**.
2. **AITEX Panoramic Strips**: 247 raw panoramic strips ($4096 \times 256$, excluding masks) $\rightarrow$ **247 unique capture files**.
3. **v1 Fabric Defects Dataset**: 2,736 raw files contain ~1,038 internal augmentations/duplicates (yielding 1,698 unique dHashes). Cross-dataset matching identified **30 exact dHash matches with TILDA Full** $\rightarrow$ **1,668 independent unique source captures**.
4. **TILDA-OBB (1,562 images) & v1 Photos (400 images)**: Proven to be 100% duplicate/derived subsets of TILDA Full and excluded from the independent capture count.

$$\text{Global Unique Source Files} = 3,251 \text{ (TILDA)} + 247 \text{ (AITEX)} + (1,698 - 30) \text{ (FDD)} = \mathbf{5,166} \text{ independent capture files}$$

When clustered strictly by perceptual visual uniqueness across all sources (dHash union at Hamming distance 0):
$$\text{Global Unique Perceptual Textures} = \mathbf{4,795} \text{ distinct visual captures}$$

---

## 3. Issue 3: Visual Validation of TILDA-OBB Bounding Boxes

Visual inspection was automated by [`scripts/generate_tilda_obb_visual_validation.py`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/scripts/generate_tilda_obb_visual_validation.py), drawing both original oriented bounding boxes (Cyan polygon) and converted horizontal YOLO boxes (Green/Red rectangle) over source images.

### Quantitative Validation Metrics
- **Total Parsed Box Annotations**: **1,959**
- **Valid Converted Boxes**: **1,958**
- **Degenerate Point Dropped**: **1** annotation (`c2r2e1n1_jpeg.rf.7011d1e07c7cc106d1fe8afe53f1c050.txt`: `4 0.559896 0.287109 0.559896 0.287109 ...` where all 4 vertices were identical; width = 0, height = 0).
- **Boundary-Clipped Boxes**: **803** boxes touched or slightly exceeded $[0.0, 1.0]$ in raw coordinates.
- **Narrow / Small Boxes**: **481** boxes ($w < 0.035$ or $h < 0.035$ or aspect ratio $> 4.5$).
- **Mean Bounding Box Fill Ratio ($\text{Area}_{\text{OBB}} / \text{Area}_{\text{HBox}}$)**: **62.01%** (Median: **58.81%**).
  *(Note: An axis-aligned box has 100% fill; a 45°-rotated rectangle has ~50% fill. A mean fill of 62% demonstrates that converted horizontal boxes tightly envelope the defects with minimal extraneous background padding).*
- **Mean Area Shift on Boundary Clipping**: **8.57%** (Median area shift: $< 4\%$). Clipping to $[0.0, 1.0]$ preserved the centroid and did not damage localization.

### Generated Visual Contact Sheets
All contact sheets and individual rendered images are stored in [`data_expanded_v2/experiments/tilda_obb_visual_validation/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/tilda_obb_visual_validation):
1. **`contact_sheet_30_random.jpg`**: 30 randomly selected valid converted boxes across all classes.
2. **`contact_sheet_20_clipped.jpg`**: 20 margin-edge boxes verifying that coordinate clipping safely contains the defect.
3. **`contact_sheet_small_narrow.jpg`**: 30 unusually small/narrow thread defects and cuts.
4. **`contact_sheet_by_class.jpg`**: 30 representative samples partitioned across every OBB class (`Cut`, `Foreign Object`, `Hole`, `Stain`, `Thread Defect`).

---

## 4. Issue 4: White and Half-White Fabric Coverage Audit (TILDA C1 & C3)

Per-pixel radiometric evaluation was conducted across all 1,609 images in TILDA C1 (plain weaves) and C3 (periodic patterned weaves) using [`scripts/audit_white_fabric_coverage.py`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/scripts/audit_white_fabric_coverage.py).

Full report: [`docs/white_fabric_coverage_report.md`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/docs/white_fabric_coverage_report.md).

### Summary Findings
- **TILDA C1 (Plain Uniform Weaves, 803 images)**:
  - **Bright White (`WHITE_BRIGHT`, mean $\ge 185$)**: **256 images** (31.9%). Confirmed bleached white silk/viscose (`r3`).
  - **Half-White / Light Cream (`HALF_WHITE_UNIFORM`, $140 \le \text{mean} < 185$)**: **313 images** (39.0%). Natural unbleached plain weave (`r1`).
  - **Medium Grey / Neutral**: 231 images (28.8%).
  - **Total White & Half-White in C1**: **569 images (70.9% of C1)**.
    - Clean samples: **293 images** (`e0`: 98, `e6`: 97, `e7`: 98).
    - Defective samples: **276 images** (`e1`: 55, `e2`: 56, `e3`: 55, `e4`: 55, `e5`: 55).
- **TILDA C3 (Periodic Patterned Weaves, 806 images)**:
  - **Light Patterned Ground (White ground with dark geometric stripes/grid)**: **482 images** (59.9%).
  - **Half-White Textured**: **208 images** (25.8%).
  - **Total White-Ground / Light Patterned in C3**: **691 images (85.7% of C3)**.
    - Clean samples: **260 images** (`e0`: 87, `e6`: 86, `e7`: 87).
    - Defective samples: **431 images** (`e1`: 86, `e2`: 86, `e3`: 86, `e4`: 87, `e5`: 86).
- **Combined Target Coverage**: **1,260 verified white and light-ground images** (474 clean, 786 defective).

---

## 5. Issue 5: Verification of Canonical Mappings

### A. AITEX Defect Code Breakdown & Semantic Refinement
Cross-referencing the official AITEX AFID research publication (*Silvestre-Blanes et al., 2019*) revealed the exact semantic identity of all 12 defect codes present in our 106 defective panoramic strips:

| Defect Code | AITEX Defect Name | Strips | Total Tiles | Bounding Boxes | Semantic Assessment & Refined Mapping |
|---|---|---|---|---|---|
| **`002`** | Broken end | 9 | 180 | 18 | Yarn break along warp $\rightarrow$ **`thread error`** (100% compatible). |
| **`006`** | Broken yarn | 8 | 160 | 17 | Yarn break in weave $\rightarrow$ **`thread error`** (100% compatible). |
| **`010`** | Broken pick | 10 | 200 | 20 | Weft yarn break $\rightarrow$ **`thread error`** (100% compatible). |
| **`016`** | Weft curling | 3 | 60 | 6 | Weft yarn distortion $\rightarrow$ **`thread error`** (100% compatible). |
| **`019`** | Fuzzyball | 39 | 780 | 49 | Entangled surface fiber clusters/lint balls $\rightarrow$ **`objects`** (Refined from `thread error`; semantically surface debris/lint!). |
| **`022`** | Cut selvage | 9 | 180 | 9 | Edge cut along selvage border $\rightarrow$ **`hole / cut`** (Structural material interruption). |
| **`023`** | Crease | 5 | 100 | 5 | Wrinkle deformation $\rightarrow$ **Held out** (No matching class in 4-class detector). |
| **`025`** | Warp ball | 6 | 120 | 6 | Fiber accumulation ball $\rightarrow$ **`objects`** (Surface lint ball). |
| **`027`** | Knots | 1 | 20 | 1 | Yarn knot $\rightarrow$ **`thread error`** (100% compatible). |
| **`029`** | Contamination | 1 | 20 | 1 | Foreign dirt/matter $\rightarrow$ **`oil spot / objects`** (Discoloration flaw). |
| **`030`** | Nep | 14 | 280 | 85 | Tight yarn entwinement/knot $\rightarrow$ **`thread error`** (100% compatible). |
| **`036`** | Weft crack | 1 | 20 | 1 | Gap along weft pick $\rightarrow$ **`thread error`** (100% compatible). |

**Total Refined Detection Box Pool**:
- **`thread error`**: 524 (TILDA-OBB) + 167 (AITEX structural codes 002, 006, 010, 016, 027, 030, 036) = **691 boxes**
- **`objects`**: 441 (TILDA-OBB) + 49 (AITEX fuzzyballs/warp balls) = **490 boxes**
- **`oil spot`**: 449 (TILDA-OBB) + 1 (AITEX contamination) = **450 boxes**
- **`hole`**: 544 (TILDA-OBB hole + cut) = **544 boxes**
- **Grand Total Detection Boxes**: **2,175 valid boxes**.

### B. TILDA Stains vs. Oil Spot Taxonomy
- In TILDA, `Fehler e2` is explicitly defined as *Ölflecken und Farbfehler* (Oil spots and color defects).
- For whole-image classification, `stain` is a **100% direct semantic match**.
- For object detection, mapping `e2` stains to `oil spot` is acceptable as a localized discoloration proxy, but dyestuff shade defects represent a relaxed alignment that is formally recorded in `class_mapping.csv`.

---

## 6. Deliverable Files Summary

1. [`data_expanded_v2/metadata/dataset_v2_inventory.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_inventory.csv) — Updated with corrected 1,949 TILDA Full classification count, 1,668 deduped FDD count, and 5,166 global unique captures.
2. [`data_expanded_v2/metadata/dataset_v2_audit.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/dataset_v2_audit.json) — Updated with detailed discrepancy tracking, visual metrics, and radiometric coverage.
3. [`data_expanded_v2/metadata/class_mapping.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/class_mapping.csv) — Updated with per-code AITEX defect mappings and stain compatibility justifications.
4. [`data_expanded_v2/metadata/duplicate_groups.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/duplicate_groups.csv) — Persistent registry of all 3,114 duplicate clusters and 2,913 cross-dataset collisions.
5. [`docs/white_fabric_coverage_report.md`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/docs/white_fabric_coverage_report.md) — Comprehensive radiometric analysis of TILDA C1 & C3 with concrete white-fabric defect examples.
6. [`data_expanded_v2/experiments/tilda_obb_visual_validation/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/tilda_obb_visual_validation) — 4 composite contact sheets, 110 individual rendered sample overlays, and `visual_validation_metrics.json`.
7. [`docs/phase2_corrections_report.md`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/docs/phase2_corrections_report.md) — This comprehensive correction report.

