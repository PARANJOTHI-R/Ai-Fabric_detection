# White and Half-White Fabric Coverage Audit Report (TILDA C1 & C3) — Final Reconciled

## 1. Overview & Radiometric Methodology

In accordance with Phase 2 instructions, plain fabrics are **not** presumed to be white based on texture classification alone. Every image in TILDA Class 1 (plain unprinted fabrics, 803 images) and Class 3 (periodic patterned fabrics, 806 images) underwent radiometric evaluation based on mean intensity $\mu$, median, standard deviation $\sigma$, and 10th/90th percentile reflectance values:

- **Bright White Fabric (`WHITE_BRIGHT`)**: $\mu \ge 185$, $\sigma < 35$ (uniform high-reflectance bleached textile).
- **Half-White / Off-White / Light Cream (`HALF_WHITE_UNIFORM`)**: $140 \le \mu < 185$, $\sigma < 35$ (natural unbleached silk/viscose, off-white plain weaves).
- **Half-White Textured (`HALF_WHITE_TEXTURED`)**: $140 \le \mu < 185$, $\sigma \ge 35$.
- **Light Patterned Ground (`LIGHT_PATTERNED_GROUND`)**: $p_{90} \ge 180$, $\sigma \ge 35$ (white/cream ground with dark periodic stripes or grid).
- **Medium Grey / Neutral Fabric (`MEDIUM_GREY_NEUTRAL`)**: $90 \le \mu < 140$ (grey, dyed neutral fabrics).
- **Dark Fabric (`DARK_FABRIC`)**: $\mu < 90$ (low-reflectance dark textiles).

---

## 2. Radiometric Distribution in TILDA C1 (Plain Uniform Weaves)

TILDA C1 contains 803 total images across its representatives:
- **Representative `r3` (400 images)**: Fine unprinted plain weave. Mean pixel intensity: **$185.7 \pm 11.7$**. **Confirmed bleached bright white fabric.**
- **Representative `r1` (400 images)**: Fine unprinted silk/viscose. Mean pixel intensity: **$138.4 \pm 13.8$**. **Confirmed half-white / light neutral fabric.**
- **Representative `other` (3 images)**: Overview reference plates. Mean pixel intensity: **$155.4 \pm 25.9$**.

### C1 Category Breakdown (803 Images Total)
| Radiometric Category | Total Images | Clean Images (`e0, e6, e7`) | Defective Images (`e1, e2, e3, e4, e5`) | Proportion |
|---|---|---|---|---|
| **Bright White (`WHITE_BRIGHT`)** | 256 | 51 | 205 | 31.9% |
| **Half-White Uniform (`HALF_WHITE_UNIFORM`)** | 313 | 154 | 159 | 39.0% |
| **Medium Grey Neutral (`MEDIUM_GREY_NEUTRAL`)** | 231 | 92 | 139 | 28.8% |
| **Dark Fabric (`DARK_FABRIC`)** | 3 | 3 | 0 | 0.4% |
| **Total C1 Full Dataset** | **803** | **300** | **503** | **100.0%** |

### C1 White + Half-White Target Subset (569 Images Total)
- **Total White & Half-White in C1**: $256 + 313 = \mathbf{569}$ images (70.9% of C1).
  - **Clean Samples**: $51 + 154 = \mathbf{205}$ images.
  - **Defective Samples**: $205 + 159 = \mathbf{364}$ images.
  - **Verification Sum**: $205 + 364 = \mathbf{569}$.

---

## 3. Radiometric Distribution in TILDA C3 (Periodic Patterned Fabrics)

TILDA C3 contains 806 total images across its representatives:
- **Representative `r1` (400 images)**: Mean intensity: **$141.3 \pm 38.4$**, 90th percentile $p_{90} = 196.4$. Fabric features a **white/half-white ground with dark periodic geometric patterns/stripes**.
- **Representative `r3` (400 images)**: Mean intensity: **$100.0 \pm 49.7$**. Medium-dark periodic woven jacquard.
- **Representative `other` (5 images)**: Overview plates. Mean intensity: **$126.2 \pm 55.6$**.

### C3 Category Breakdown (806 Images Total)
| Radiometric Category | Total Images | Clean Images (`e0, e6, e7`) | Defective Images (`e1, e2, e3, e4, e5`) | Proportion |
|---|---|---|---|---|
| **Light Patterned Ground (`LIGHT_PATTERNED_GROUND`)** | 482 | 114 | 368 | 59.8% |
| **Half-White Textured (`HALF_WHITE_TEXTURED`)** | 208 | 83 | 125 | 25.8% |
| **Half-White Uniform (`HALF_WHITE_UNIFORM`)** | 1 | 0 | 1 | 0.1% |
| **Dark Fabric (`DARK_FABRIC`)** | 79 | 68 | 11 | 9.8% |
| **Medium Grey Neutral (`MEDIUM_GREY_NEUTRAL`)** | 36 | 35 | 1 | 4.5% |
| **Total C3 Full Dataset** | **806** | **300** | **506** | **100.0%** |

### C3 Light-Ground Target Subset (691 Images Total)
- **Total Light-Ground Patterned in C3**: $482 + 208 + 1 = \mathbf{691}$ images (85.7% of C3).
  - **Clean Samples**: $114 + 83 + 0 = \mathbf{197}$ images.
  - **Defective Samples**: $368 + 125 + 1 = \mathbf{494}$ images.
  - **Verification Sum**: $197 + 494 = \mathbf{691}$.

---

## 4. Combined White and Half-White Target Coverage (C1 + C3)

Reconciling all rows and columns across both classes:

| Target Category | Clean Samples | Defective Samples | Total Samples |
|---|---|---|---|
| **C1 White + Half-White Plain Weave** | 205 | 364 | 569 |
| **C3 Light-Ground Patterned Weave** | 197 | 494 | 691 |
| **COMBINED TARGET LIGHT FABRIC** | **402** | **858** | **1,260** |

$$\text{Verification Sum: } 402 \text{ (Clean)} + 858 \text{ (Defective)} = \mathbf{1,260} \text{ (Total Light Fabric Images)}$$

---

## 5. Visual Validation Contact Sheets

Visual contact sheets validating these classifications are saved in [`data_expanded_v2/experiments/phase2_final_validation/`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/data_expanded_v2/experiments/phase2_final_validation):
- **`cs_c1_bright_white_40.jpg`**: 40 randomly selected C1 bright-white samples ($\mu \ge 185$).
- **`cs_c1_half_white_40.jpg`**: 40 randomly selected C1 half-white / light-cream samples ($140 \le \mu < 185$).
- **`cs_c3_light_patterned_40.jpg`**: 40 randomly selected C3 light-ground patterned samples ($p_{90} \ge 180, \sigma \ge 35$).
- **`cs_threshold_boundary_20.jpg`**: 20 samples near decision thresholds ($180 \le \mu < 188$ and $135 \le \mu < 145$).
