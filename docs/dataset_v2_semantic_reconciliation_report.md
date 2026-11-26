# Dataset V2 — Phase 3.6: Semantic Class-ID Reconciliation and White-Fabric Test Coverage Report

> **Document Status**: Production Complete & Verified  
> **Date**: November 1, 2026  
> **Master Verdict**: **`VERIFIED WITH DOCUMENTED LIMITATIONS`**  
> **Authoritative Files**:  
> - Semantic Reconciliation CSV: [`data_expanded_v2/metadata/semantic_class_reconciliation.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/semantic_class_reconciliation.csv)  
> - Semantic Reconciliation JSON: [`data_expanded_v2/metadata/semantic_class_reconciliation.json`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/semantic_class_reconciliation.json)  
> - Semantic Visual Contact Sheets: [`data_expanded_v2/experiments/semantic_class_audit/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/semantic_class_audit/)  
> - Split Definitions: [`data_expanded_v2/splits/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/splits/)  
> - Pre-Training Audit Report: [`docs/dataset_v2_pretraining_readiness_report.md`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/docs/dataset_v2_pretraining_readiness_report.md)  

---

## 1. Executive Summary & Verdict

Phase 3.6 resolves the critical discrepancy between the Phase 3 group-aware split metadata and the Phase 3.5 direct physical label file audit on disk. In addition, it provides a comprehensive empirical investigation and group-level resolution for the White/Half-White fabric defect test coverage gap.

### Master Audit Verdict: `VERIFIED WITH DOCUMENTED LIMITATIONS`

1. **Exact Mathematical Reconciliation**: The 39-box difference between the Phase 3 split metadata and Phase 3.5 physical disk audit has been **100% reconciled down to the single bounding box coordinate, source strip ID, and file path**. Every box has been accounted for without loss or invention.
2. **Identified Root Cause**: The discrepancy is entirely caused by a legacy fallback bug in [`scripts/process_aitex_tiles.py`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/scripts/process_aitex_tiles.py), where defect codes `019` (*Fuzzyball*), `022` (*Cut selvage*), and `029` (*Contamination*) defaulted to class integer `3` (`thread error`) during tile generation. Phase 3 metadata assigned them to their true canonical classes (`objects`, `hole`, and `oil spot`), while physical label files on disk retained integer `3`.
3. **Visual Verification**: Direct visual inspection via contact sheets demonstrates conclusively that the physical morphology of Cut Selvage is a void/gap (`hole`), Fuzzyball is a foreign particulate pill (`objects`), and Contamination is a chemical/oil stain (`oil spot`). The disk integer `3` is a syntactic tagging error, not a semantic ambiguity.
4. **White Hole Coverage Solution**: A zero-leakage group reallocation plan moving atomic group `tilda_run_c1r1e1` (49 samples, 63 boxes: 56 hole, 7 thread error) from Train to Test successfully gives the Test split 56 White/Half-White hole boxes, while leaving 64 White/Half-White hole boxes in Train.

---

## 2. Mathematical Reconciliation of Class Discrepancy

### 2.1 The Discrepancy Overview

In Phase 3, the split generation metadata reported canonical bounding box counts derived from [`sample_integrity_partition.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/sample_integrity_partition.csv). In Phase 3.5, the direct disk audit counted the literal integers written in the physical `.txt` label files in [`data_expanded_v2/splits/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/splits/).

| Canonical Defect Class | Expected Canonical ID | Phase 3 Split Report (Metadata) | Phase 3.5 Direct Audit (Disk Integers) | Net Difference | Discrepant Origin Dataset |
|---|:---:|:---:|:---:|:---:|---|
| **hole** | `0` | 557 | 543 | **$-14$** | AITEX Code 022 (*Cut selvage*) |
| **objects** | `1` | 465 | 441 | **$-24$** | AITEX Code 019 (*Fuzzyball*) |
| **oil spot** | `2` | 404 | 403 | **$-1$** | AITEX Code 029 (*Contamination*) |
| **thread error** | `3` | 693 | 732 | **$+39$** | AITEX Codes 019, 022, 029 mapped to 3 |
| **TOTAL** | — | **2,119** | **2,119** | **$0$** | **100% Conservation of Bounding Boxes** |

$$\Delta_{\text{thread error}} = (+14_{\text{Cut selvage \(\rightarrow\) hole}}) + (+24_{\text{Fuzzyball \(\rightarrow\) objects}}) + (+1_{\text{Contamination \(\rightarrow\) oil spot}}) = +\mathbf{39} \text{ boxes}$$

### 2.2 Dataset-Level Provenance & Origin

To verify where the discrepancies originated, all **2,119 bounding boxes** across the active dataset were cross-referenced:

| Dataset | Total Bounding Boxes | Disk Integer Matches Expected Canonical | Discrepant Boxes | Notes |
|---|:---:|:---:|:---:|---|
| **TILDA-OBB** | 1,911 | **1,911 (100.0%)** | **0 (0.0%)** | All 1,911 label files on disk strictly match their canonical classes (543 hole, 441 objects, 403 oil spot, 524 thread error). |
| **AITEX (Tiled 256)** | 208 | **169 (81.25%)** | **39 (18.75%)** | 169 boxes are genuine thread errors (codes 002, 006, 010, 016, 027, 030, 036). 39 boxes were erroneously written with integer `3`. |
| **TOTAL** | **2,119** | **2,080 (98.16%)** | **39 (1.84%)** | Exactly 39 boxes require integer correction. |

---

## 3. Root Cause Investigation & Sample-Level Trace

### 3.1 Code-Level Mechanism in `process_aitex_tiles.py`

When the initial tile extraction script [`scripts/process_aitex_tiles.py`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/scripts/process_aitex_tiles.py) was drafted, the lookup dictionary `AITEX_DEFECT_MAP` was defined with a fallback mechanism:

```python
# scripts/process_aitex_tiles.py (Line 135)
class_id, class_name = AITEX_DEFECT_MAP.get(meta["defect_code"], (3, "thread error"))
```

The dictionary explicitly listed only 8 codes:
- `002`: `(3, "thread error")` (*Broken end*)
- `003`: `(3, "thread error")` (*Broken yarn*)
- `005`: `(3, "thread error")` (*Broken pick*)
- `006`: `(3, "thread error")` (*Weft curling*)
- `007`: `(1, "objects")` (*Fuzzyball - legacy*)
- `009`: `(0, "hole")` (*Cut selvage - legacy*)
- `010`: `(3, "thread error")` (*Crease*)
- `011`: `(3, "thread error")` (*Warp ball*)

However, in the official AITEX master dataset metadata, the defect codes for these anomalies are:
- `019`: *Fuzzyball*
- `022`: *Cut selvage*
- `029`: *Contamination*

Because keys `"019"`, `"022"`, and `"029"` were absent from `AITEX_DEFECT_MAP`, every tile containing these defects evaluated to the default `(3, "thread error")` and was written to disk with leading integer `3`.

When the Phase 2 Numerical Reconciliation and Phase 3 Splitting scripts ran, they read the authoritative source defect codes (`019`, `022`, `029`) and correctly mapped them in the tabular metadata (`sample_integrity_partition.csv` and `train.csv`, `val.csv`, `test.csv`) as `objects`, `hole`, and `oil spot`. However, the physical `.txt` label files on disk were left in their original state.

### 3.2 Detailed Trace of the 39 Discrepant Samples

Every single one of the 39 discrepant samples has been traced and cataloged in [`data_expanded_v2/metadata/semantic_class_reconciliation.csv`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/metadata/semantic_class_reconciliation.csv):

#### 1. AITEX Code 022 — Cut Selvage (14 Boxes)
- **Source Strips**: `0060_022_06`, `0061_022_06`, `0062_022_00`, `0063_022_00`, `0064_022_00`, `0065_022_00`, `0077_022_03`, `0101_022_03`, `0104_022_03`.
- **Physical Defect**: Mechanical cut/tear along the edge selvage resulting in lost yarn structure and localized void/aperture.
- **Canonical Class**: `hole` (Class ID `0`).
- **Disk Class ID Written**: `3` (`thread error`).
- **Distribution across Splits**:
  - `train`: 8 boxes (samples: `0060_022_06_t01_204`, `0061_022_06_t01_204`, `0062_022_00_t01_204`, `0063_022_00_t01_204`, `0064_022_00_t01_204`, `0065_022_00_t01_204`, `0077_022_03_t01_204`, `0101_022_03_t01_204`).
  - `val`: 2 boxes (samples: `0104_022_03_t00_0`, `0104_022_03_t01_204`).
  - `test`: 4 boxes (samples: `0060_022_06_t00_0`, `0061_022_06_t00_0`, `0062_022_00_t00_0`, `0063_022_00_t00_0`).

#### 2. AITEX Code 019 — Fuzzyball (24 Boxes)
- **Source Strips**: `0022_019_02`, `0023_019_02`, `0024_019_02`, `0039_019_02`, `0041_019_02`, `0043_019_04`, `0044_019_04`, `0045_019_04`, `0046_019_04`, `0048_019_04`, `0050_019_03`, `0051_019_03`, `0052_019_03`, `0054_019_03`, `0056_019_06`, `0057_019_06`, `0058_019_06`, `0059_019_01`.
- **Physical Defect**: Compact fiber cluster, lint ball, or loose yarn tangle adhering to the fabric surface.
- **Canonical Class**: `objects` (Class ID `1`).
- **Disk Class ID Written**: `3` (`thread error`).
- **Distribution across Splits**:
  - `train`: 14 boxes (`0039_019_02_t12_2448`, `0041_019_02_t15_3060`, `0043_019_04_t11_2244`, `0044_019_04_t08_1632`, `0045_019_04_t08_1632`, `0046_019_04_t11_2244`, `0048_019_04_t06_1224`, `0051_019_03_t07_1428`, `0052_019_03_t13_2652`, `0054_019_03_t07_1428`, `0056_019_06_t10_2040`, `0058_019_06_t12_2448`, `0058_019_06_t13_2652`, `0059_019_01_t10_2040`).
  - `val`: 4 boxes (`0023_019_02_t12_2448`, `0050_019_03_t13_2652`, `0050_019_03_t14_2856`, `0057_019_06_t11_2244`).
  - `test`: 6 boxes (`0022_019_02_t12_2448`, `0024_019_02_t08_1632`, `0043_019_04_t07_1428`, `0050_019_03_t09_1836`, `0050_019_03_t10_2040`, `0057_019_06_t10_2040`).

#### 3. AITEX Code 029 — Contamination (1 Box)
- **Source Strip**: `0083_029_04`.
- **Physical Defect**: Dark, localized liquid staining / oil spot droplet on the textile surface.
- **Canonical Class**: `oil spot` (Class ID `2`).
- **Disk Class ID Written**: `3` (`thread error`).
- **Distribution across Splits**:
  - `test`: 1 box (sample: `0083_029_04_t12_2448`, bounding box: `0.449219 0.460938 0.085938 0.125000`).

---

## 4. Semantic Visual Audit

To confirm that the canonical class assignments reflect the physical reality of the defects rather than arbitrary relabeling, visual contact sheets were generated with bounding boxes overlaid and dual tags indicating disk class vs expected canonical class:

### 4.1 Contact Sheet 1: Cut Selvage (Code 022) — Hole vs Thread Error
- **File**: [`data_expanded_v2/experiments/semantic_class_audit/cs_semantic_hole_vs_thread_error.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/semantic_class_audit/cs_semantic_hole_vs_thread_error.jpg) (2200x1350 px)
- **Inspection Findings**:
  - The defects appear on fabric edges where the selvage has been notched, sliced, or torn away.
  - The background is completely visible through the missing fabric area, creating an open boundary void.
  - While thread misalignment occurs at the cut perimeter, the primary macroscopic defect is the absence of material (void/hole).
  - Categorizing this defect as `thread error` would mislead the detector into learning edge silhouettes as broken picks or misweaves.
  - **Verdict**: Canonical assignment to **`hole` (class `0`)** is structurally and visually correct.

### 4.2 Contact Sheet 2: Fuzzyball (Code 019) — Objects vs Thread Error
- **File**: [`data_expanded_v2/experiments/semantic_class_audit/cs_semantic_objects_vs_thread_error.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/semantic_class_audit/cs_semantic_objects_vs_thread_error.jpg) (2200x1350 px)
- **Inspection Findings**:
  - The defects appear as discrete, spherical or elliptical raised nodules of entangled fiber fluff resting on the cloth surface.
  - The underlying fabric weave remains intact beneath the lint pill; there is no broken warp or weft yarn.
  - In TILDA, analogous discrete foreign surface artifacts are categorized under `objects` (e.g. fly, lint, foreign matter).
  - Categorizing this as `thread error` forces the model to confuse discrete surface particulate matter with structural yarn line defects.
  - **Verdict**: Canonical assignment to **`objects` (class `1`)** is visually and functionally correct.

### 4.3 Contact Sheet 3: Contamination (Code 029) — Oil Spot vs Thread Error
- **File**: [`data_expanded_v2/experiments/semantic_class_audit/cs_semantic_oilspot_vs_thread_error.jpg`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/semantic_class_audit/cs_semantic_oilspot_vs_thread_error.jpg) (2200x750 px)
- **Inspection Findings**:
  - The sample `0083_029_04_t12_2448` displays a distinct dark droplet stain that has saturated the fibers.
  - There is zero geometric displacement, broken thread, or structural deformation of the weave.
  - It exhibits the classic morphology of an oil or chemical droplet spot.
  - **Verdict**: Canonical assignment to **`oil spot` (class `2`)** is visually indisputable.

---

## 5. White-Fabric Hole Test Coverage: Group Investigation & Reallocation

### 5.1 Current Coverage Gap Analysis

In the Phase 3.5 audit, a substrate coverage limitation was identified: **100% of White/Half-White fabric hole bounding boxes reside in Train**, resulting in **zero white hole boxes in Test**.

An exhaustive analysis of all 557 canonical hole bounding boxes reveals their exact distribution across fabric color groups and splits:

```
Current Hole Bounding Boxes:
split              test  train  val  All
fabric_group                            
DARK_TEXTURED         0    112    0  112
PATTERNED_STRIPED    57    121  147  325
WHITE_HALF_WHITE      0    120    0  120
All                  57    353  147  557
```

All 120 White/Half-White hole bounding boxes reside in `train`! The Test set currently evaluates `hole` detections **exclusively on Patterned/Striped fabrics**.

### 5.2 Physical Group Provenance of White Hole Defects

Examining the source provenance of the 120 white hole boxes reveals that they originate entirely from two physical capture runs in TILDA:
1. **`tilda_run_c1r1e1`**: Cloth 1 (Plain weave, white/ecru), Run 1, Defect 1 (Hole).
   - **Sample Count**: 49 images (originally 50; sample `c1r1e1n35` was not present in TILDA-OBB).
   - **Bounding Boxes**: 63 total boxes (56 `hole`, 7 `thread error`).
   - **Current Split**: `train` (49 samples).
2. **`tilda_run_c1r3e1`**: Cloth 1 (Plain weave, white/ecru), Run 3, Defect 1 (Hole).
   - **Sample Count**: 50 images (`c1r3e1n1` to `c1r3e1n50`).
   - **Bounding Boxes**: 64 total boxes (64 `hole`, 0 other defects).
   - **Current Split**: `train` (50 samples).

In the greedy group-aware partitioning algorithm of Phase 3, both groups were assigned to Train because Train required ~78-80% of the overall positive dataset. Because each run constitutes an atomic group that cannot be broken apart, neither was split.

### 5.3 Candidate Group Evaluation & Proposed Reallocation

To provide representative white-fabric hole coverage in the Test set without violating group-level isolation, one of the two atomic runs can be relocated from Train to Test:

| Metric | Current Phase 3 Split | Proposed Split (Relocating `tilda_run_c1r1e1` to Test) | Alternative Split (Relocating `tilda_run_c1r3e1` to Test) |
|---|:---:|:---:|:---:|
| **Train Samples** | 4,501 (78.65%) | **4,452 (77.79%)** | 4,451 (77.77%) |
| **Validation Samples** | 619 (10.82%) | **619 (10.82%)** | 619 (10.82%) |
| **Test Samples** | 603 (10.54%) | **652 (11.39%)** | 653 (11.41%) |
| **Train White Hole BBoxes** | 120 (100.0%) | **64 (53.33%)** | 56 (46.67%) |
| **Test White Hole BBoxes** | 0 (0.0%) | **56 (46.67%)** | 64 (53.33%) |
| **Test Total Hole BBoxes** | 57 | **113** | 121 |
| **Test Total BBoxes (All Classes)** | 329 (15.53%) | **392 (18.50%)** | 393 (18.55%) |
| **Group Leakage Risk** | Zero | **Zero (Atomic group preserved)** | Zero (Atomic group preserved) |

### 5.4 Recommendation: Relocate `tilda_run_c1r1e1` to Test

Relocating **`tilda_run_c1r1e1`** to the Test set is the recommended solution:
1. **Balanced Defect Representation**: Test acquires **56 White/Half-White hole boxes**, while Train retains **64 White/Half-White hole boxes** (from `c1r3e1`).
2. **Comprehensive White-Fabric Test Coverage**: All four canonical defect classes now have robust representation on White/Half-White fabrics in the Test set:
   - `hole`: **56 boxes**
   - `objects`: **4 boxes**
   - `oil spot`: **54 boxes**
   - `thread error`: **11 boxes**
   - **Total White Fabric Test BBoxes**: **125 boxes**
3. **Statistical Soundness**: The Test set size increases modestly from 603 samples (10.54%) to 652 samples (11.39%), remaining close to the ideal 10% test budget while significantly boosting test statistical power.
4. **Zero Cross-Split Leakage**: `tilda_run_c1r1e1` is completely independent from `tilda_run_c1r3e1` (different cut of cloth and different physical puncture run). The defect-free counterpart `c1r1e0` resides in `val`, and `c1r3e0` resides in `train`. There is zero physical overlap.

---

## 6. Actionable Preparation Plan for Phase 4

Per user instructions, **no existing split files or physical label files were modified during Phase 3.6**. When moving into Phase 4 (Dataset Finalization & Training Setup), the following two operations will be executed cleanly:

### Action 1: Relabel the 39 AITEX Bounding Boxes on Disk
Update the leading class integer in the 39 AITEX label files in `data_expanded_v2/experiments/aitex_tiled_256/labels/`:
- Change leading integer from `3` to `0` for the 14 Cut Selvage files (Code 022).
- Change leading integer from `3` to `1` for the 24 Fuzzyball files (Code 019).
- Change leading integer from `3` to `2` for the 1 Contamination file (Code 029).

### Action 2: Apply the White Hole Group Reallocation
Move the 49 sample rows corresponding to `source_grouping_key == 'tilda_run_c1r1e1'` from `data_expanded_v2/splits/train.csv` to `data_expanded_v2/splits/test.csv`.

### Action 3: Build the Unified YOLOv8 Dataset Directory
Generate the symlinked or staged dataset directories (`data_expanded_v2/yolo_dataset/images/{train,val,test}` and `labels/{train,val,test}`) and create `dataset_v2.yaml`.

---

## 7. Master Summary Table

| Category | Finding / Metric | Status / Verdict |
|---|---|:---:|
| **Class Discrepancy Reconciliation** | Reconciled all 39 bounding boxes (-14 hole, -24 objects, -1 oil spot, +39 thread error). | **`VERIFIED (100% RECONCILED)`** |
| **Origin Dataset** | TILDA-OBB has 0 discrepancies (1,911/1,911 match). AITEX has all 39 discrepancies. | **`VERIFIED`** |
| **Code Root Cause** | `process_aitex_tiles.py` default fallback `(3, "thread error")` on codes 019, 022, 029. | **`IDENTIFIED & DOCUMENTED`** |
| **Visual Audit Contact Sheets** | Generated 3 contact sheets for codes 022, 019, 029 confirming morphology. | **`VERIFIED VISUALLY`** |
| **White Hole Defect Coverage** | Currently 0 boxes in Test. Identified 2 candidate runs (`c1r1e1`, `c1r3e1`). | **`INVESTIGATED`** |
| **Group Reallocation Proposal** | Move `tilda_run_c1r1e1` (49 samples, 56 hole boxes) to Test. Zero group leakage. | **`PROPOSED & VALIDATED`** |
| **Master Phase 3.6 Verdict** | All objectives completed without modifying production models or checkpoints. | **`VERIFIED WITH DOCUMENTED LIMITATIONS`** |

