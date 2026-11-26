"""
Phase 2 Final Validation: White/Light Fabric Contact Sheet Generator
Generates contact sheets for:
  1. 40 C1 bright-white images (mean >= 185)
  2. 40 C1 half-white / light-cream images (140 <= mean < 185)
  3. 40 C3 light-ground patterned images (p90 >= 180, std >= 35)
  4. 20 images near classification threshold boundaries
"""

import math
import pathlib
import random
import re
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPANDED_DIR = PROJECT_ROOT / "data_expanded_v2"
TILDA_FULL = EXPANDED_DIR / "raw" / "tilda_full" / "extracted" / "tilda_CD1+CD2"
OUT_DIR = EXPANDED_DIR / "experiments" / "phase2_final_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

c1_dir = TILDA_FULL / "cd1" / "c1"
c3_dir = TILDA_FULL / "cd2" / "c3"


def inspect_image(path: pathlib.Path) -> Dict:
    with Image.open(path) as im:
        arr = np.array(im.convert("L"))

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    p90 = float(np.percentile(arr, 90))

    if mean_val >= 185 and std_val < 35:
        cat = "WHITE_BRIGHT"
    elif 140 <= mean_val < 185:
        cat = "HALF_WHITE_UNIFORM" if std_val < 35 else "HALF_WHITE_TEXTURED"
    elif p90 >= 180 and std_val >= 35:
        cat = "LIGHT_PATTERNED_GROUND"
    elif 90 <= mean_val < 140:
        cat = "MEDIUM_GREY_NEUTRAL"
    elif mean_val < 90:
        cat = "DARK_FABRIC"
    else:
        cat = "UNCERTAIN_MIXED"

    stem = path.stem.lower()
    m = re.match(r"c(\d)r(\d)e(\d)n(\d+)", stem)
    if m:
        is_clean = m.group(3) in ["0", "6", "7"]
        error_name = {
            "0": "Clean (e0)",
            "1": "Hole/Cut (e1)",
            "2": "Stain (e2)",
            "3": "Thread (e3)",
            "4": "Object (e4)",
            "5": "Crease (e5)",
            "6": "Illum (e6)",
            "7": "Tilt (e7)"
        }.get(m.group(3), f"e{m.group(3)}")
    else:
        is_clean = False
        error_name = "Catalog"

    return {
        "path": path,
        "name": path.name,
        "mean": mean_val,
        "std": std_val,
        "p90": p90,
        "cat": cat,
        "is_clean": is_clean,
        "error_name": error_name
    }


def render_thumbnail(rec: Dict, thumb_w: int = 384, thumb_h: int = 256) -> np.ndarray:
    im = cv2.imread(str(rec["path"]))
    if im is None:
        im = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
    else:
        im = cv2.resize(im, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    # Top banner: Filename & Tone
    cv2.rectangle(im, (0, 0), (thumb_w, 30), (20, 20, 20), -1)
    status_col = (0, 255, 0) if rec["is_clean"] else (0, 100, 255)
    cv2.putText(im, f"{rec['name']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, f"{rec['error_name']}", (thumb_w - 130, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_col, 1, cv2.LINE_AA)

    # Bottom banner: Mean & Std
    cv2.rectangle(im, (0, thumb_h - 24), (thumb_w, thumb_h), (20, 20, 20), -1)
    metric_str = f"Mean:{rec['mean']:.1f}  Std:{rec['std']:.1f}  P90:{rec['p90']:.1f}"
    cv2.putText(im, metric_str, (8, thumb_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    return im


def build_contact_sheet(records: List[Dict], cols: int = 5) -> np.ndarray:
    thumb_w, thumb_h = 384, 256
    rows = math.ceil(len(records) / cols)
    sheet = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)

    for idx, rec in enumerate(records):
        r = idx // cols
        c = idx % cols
        th = render_thumbnail(rec, thumb_w, thumb_h)
        sheet[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = th

    return sheet


def main():
    print("=" * 80)
    print(" GENERATING WHITE/LIGHT FABRIC VALIDATION CONTACT SHEETS")
    print("=" * 80)

    c1_files = sorted(list(c1_dir.rglob("*.tif")) + list(c1_dir.rglob("*.tiff")))
    c3_files = sorted(list(c3_dir.rglob("*.tif")) + list(c3_dir.rglob("*.tiff")))

    c1_records = [inspect_image(f) for f in c1_files]
    c3_records = [inspect_image(f) for f in c3_files]

    # 1. 40 C1 Bright-White Images (mean >= 185)
    c1_bright = [r for r in c1_records if r["cat"] == "WHITE_BRIGHT"]
    random.seed(42)
    selected_c1_bright = random.sample(c1_bright, min(40, len(c1_bright)))

    # 2. 40 C1 Half-White / Light-Cream Images (140 <= mean < 185)
    c1_half = [r for r in c1_records if r["cat"] == "HALF_WHITE_UNIFORM"]
    selected_c1_half = random.sample(c1_half, min(40, len(c1_half)))

    # 3. 40 C3 Light-Ground Patterned Images
    c3_light = [r for r in c3_records if r["cat"] == "LIGHT_PATTERNED_GROUND"]
    selected_c3_light = random.sample(c3_light, min(40, len(c3_light)))

    # 4. 20 Boundary Threshold Images
    # 10 near 185 (180.0 <= mean < 188.0)
    # 10 near 140 (135.0 <= mean < 145.0)
    near_185 = [r for r in c1_records if 180.0 <= r["mean"] < 188.0]
    near_140 = [r for r in c1_records if 135.0 <= r["mean"] < 145.0]
    selected_boundary = random.sample(near_185, min(10, len(near_185))) + random.sample(near_140, min(10, len(near_140)))

    print(f"Selected Samples:")
    print(f"  C1 Bright White     : {len(selected_c1_bright)}")
    print(f"  C1 Half-White       : {len(selected_c1_half)}")
    print(f"  C3 Light Patterned  : {len(selected_c3_light)}")
    print(f"  Boundary Threshold  : {len(selected_boundary)}")

    # Build sheets
    print("Assembling contact sheets...")
    sheet_bright = build_contact_sheet(selected_c1_bright, cols=5)
    sheet_half = build_contact_sheet(selected_c1_half, cols=5)
    sheet_patterned = build_contact_sheet(selected_c3_light, cols=5)
    sheet_boundary = build_contact_sheet(selected_boundary, cols=5)

    p1 = OUT_DIR / "cs_c1_bright_white_40.jpg"
    p2 = OUT_DIR / "cs_c1_half_white_40.jpg"
    p3 = OUT_DIR / "cs_c3_light_patterned_40.jpg"
    p4 = OUT_DIR / "cs_threshold_boundary_20.jpg"

    cv2.imwrite(str(p1), sheet_bright)
    cv2.imwrite(str(p2), sheet_half)
    cv2.imwrite(str(p3), sheet_patterned)
    cv2.imwrite(str(p4), sheet_boundary)

    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
    print(f"Saved: {p3}")
    print(f"Saved: {p4}")


if __name__ == "__main__":
    main()

