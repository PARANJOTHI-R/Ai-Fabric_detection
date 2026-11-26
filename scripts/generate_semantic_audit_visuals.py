import os
import json
import pathlib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()
OUT_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "semantic_class_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AITEX_IMG_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "images"
AITEX_LBL_DIR = PROJECT_ROOT / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "labels"
AITEX_MASK_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "aitex" / "extracted" / "Mask_images" / "Mask_images"

try:
    font_title = ImageFont.truetype("arialbd.ttf", 24)
    font_sub = ImageFont.truetype("arial.ttf", 15)
    font_bold = ImageFont.truetype("arialbd.ttf", 12)
    font_reg = ImageFont.truetype("arial.ttf", 11)
    font_tiny = ImageFont.truetype("arial.ttf", 9)
except IOError:
    font_title = ImageFont.load_default()
    font_sub = ImageFont.load_default()
    font_bold = ImageFont.load_default()
    font_reg = ImageFont.load_default()
    font_tiny = ImageFont.load_default()


def load_aitex_tile_and_mask(sample_id):
    img_p = AITEX_IMG_DIR / f"{sample_id}.png"
    img = cv2.imread(str(img_p)) if img_p.exists() else None
    
    # Extract strip id and offset
    # sample_id e.g. 0061_022_06_t03_612
    parts = sample_id.split("_")
    strip_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
    offset = int(parts[4])
    
    mask_p = AITEX_MASK_DIR / f"{strip_id}_mask.png"
    mask_crop = None
    if mask_p.exists():
        full_mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if full_mask is not None:
            mask_crop = full_mask[:, offset:offset+256]
            
    # Read disk label
    lbl_p = AITEX_LBL_DIR / f"{sample_id}.txt"
    boxes = []
    if lbl_p.exists():
        for l in lbl_p.read_text().splitlines():
            if l.strip():
                p = l.split()
                cid = int(p[0])
                xc, yc, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                boxes.append((cid, xc, yc, w, h))
                
    return img, mask_crop, boxes


# =========================================================================
# CONTACT SHEET 1: HOLE VS THREAD ERROR (AITEX CODE 022 CUT SELVAGE)
# =========================================================================
print("Generating Contact Sheet 1: Hole vs Thread Error (Code 022 Cut Selvage)...")
cs1_w = 2200
cs1_h = 1350
canvas1 = Image.new("RGB", (cs1_w, cs1_h), color=(248, 250, 252))
draw1 = ImageDraw.Draw(canvas1)

# Header
draw1.rectangle([(0, 0), (cs1_w, 120)], fill=(15, 23, 42))
draw1.text((30, 20), "SEMANTIC CLASS AUDIT 1: HOLE VS THREAD ERROR (AITEX CODE 022 CUT SELVAGE)", fill=(255, 255, 255), font=font_title)
draw1.text((30, 60), "Investigating why 14 Cut Selvage boxes were written to disk as 'thread error' (class 3) instead of 'hole' (class 0).", fill=(226, 232, 240), font=font_sub)
draw1.text((30, 85), "Cause: process_aitex_tiles.py lacked code 022 in AITEX_DEFECT_MAP and fell back to default class ID 3.", fill=(251, 191, 36), font=font_bold)

sample_c22_ids = [
    "0060_022_06_t03_612", "0060_022_06_t04_816",
    "0061_022_06_t03_612", "0061_022_06_t04_816",
    "0062_022_00_t05_1020", "0062_022_00_t06_1224"
]

y_pos = 140
card_h = 180

for idx, s_id in enumerate(sample_c22_ids):
    y_card = y_pos + idx * (card_h + 15)
    draw1.rectangle([(30, y_card), (cs1_w - 30, y_card + card_h)], fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    
    img, mask_crop, boxes = load_aitex_tile_and_mask(s_id)
    
    # 1. Metadata panel
    draw1.rectangle([(30, y_card), (400, y_card + card_h)], fill=(241, 245, 249))
    draw1.text((45, y_card + 15), f"SAMPLE {idx+1}: {s_id}", fill=(15, 23, 42), font=font_bold)
    draw1.text((45, y_card + 40), "Source Dataset: AITEX Panoramic Strip", fill=(71, 85, 105), font=font_reg)
    draw1.text((45, y_card + 60), "Source Defect Code: 022 (Cut selvage)", fill=(30, 41, 59), font=font_bold)
    draw1.text((45, y_card + 80), "Physical Morphology: Selvage edge cut / tear", fill=(22, 101, 52), font=font_reg)
    draw1.text((45, y_card + 105), "Expected Canonical: 'hole' (Class ID 0)", fill=(22, 101, 52), font=font_bold)
    draw1.text((45, y_card + 125), "Written in Label File: 'thread error' (Class ID 3)", fill=(220, 38, 38), font=font_bold)
    draw1.text((45, y_card + 145), "Status: DISCREPANCY DETECTED", fill=(220, 38, 38), font=font_bold)
    
    # 2. Fabric tile with Disk Label (Red: thread error)
    if img is not None:
        vis_disk = img.copy()
        for b in boxes:
            cid, xc, yc, w, h = b
            bx1 = int((xc - w/2) * 256)
            by1 = int((yc - h/2) * 256)
            bx2 = int((xc + w/2) * 256)
            by2 = int((yc + h/2) * 256)
            cv2.rectangle(vis_disk, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(vis_disk, f"ID:{cid} thread_error", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        pil_disk = Image.fromarray(cv2.cvtColor(vis_disk, cv2.COLOR_BGR2RGB)).resize((150, 150))
        canvas1.paste(pil_disk, (430, y_card + 15))
        draw1.text((430, y_card + 2), "Physical Tile w/ Disk Label ID: 3", fill=(220, 38, 38), font=font_bold)
        
    # 3. Fabric tile with Semantic Expected Label (Green: hole)
    if img is not None:
        vis_exp = img.copy()
        for b in boxes:
            cid, xc, yc, w, h = b
            bx1 = int((xc - w/2) * 256)
            by1 = int((yc - h/2) * 256)
            bx2 = int((xc + w/2) * 256)
            by2 = int((yc + h/2) * 256)
            cv2.rectangle(vis_exp, (bx1, by1), (bx2, by2), (0, 200, 0), 2)
            cv2.putText(vis_exp, "ID:0 hole", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
        pil_exp = Image.fromarray(cv2.cvtColor(vis_exp, cv2.COLOR_BGR2RGB)).resize((150, 150))
        canvas1.paste(pil_exp, (610, y_card + 15))
        draw1.text((610, y_card + 2), "Semantic Ground Truth ID: 0", fill=(22, 101, 52), font=font_bold)
        
    # 4. Ground-Truth Binary Mask
    if mask_crop is not None:
        vis_mask = np.zeros((256, 256, 3), dtype=np.uint8)
        vis_mask[mask_crop > 0] = [0, 255, 255] # yellow
        pil_mask = Image.fromarray(vis_mask).resize((150, 150))
        canvas1.paste(pil_mask, (790, y_card + 15))
        draw1.text((790, y_card + 2), "Binary GT Mask Crop", fill=(71, 85, 105), font=font_bold)
        
    # 5. Technical Forensic Notes
    draw1.rectangle([(970, y_card + 15), (cs1_w - 50, y_card + card_h - 15)], fill=(248, 250, 252), outline=(226, 232, 240))
    draw1.text((990, y_card + 25), "FORENSIC MORPHOLOGY & CODE AUDIT:", fill=(15, 23, 42), font=font_bold)
    draw1.text((990, y_card + 50), "1. Defect Morphology: A mechanical cut/rip through the woven fabric margin (selvage incision).", fill=(51, 65, 85), font=font_reg)
    draw1.text((990, y_card + 70), "2. Semantic Taxonomy: In both TILDA-OBB and TILDA Full, Cuts and Tears are canonical 'hole' (Class ID 0).", fill=(51, 65, 85), font=font_reg)
    draw1.text((990, y_card + 90), "3. Root Cause of Error: AITEX tiling script line 135: AITEX_DEFECT_MAP.get('022', (3, 'thread error')) defaulted to 3.", fill=(220, 38, 38), font=font_bold)
    draw1.text((990, y_card + 110), "4. Impact on Dataset: 14 cut selvage bounding boxes have class ID 3 instead of 0 in the .txt label files.", fill=(194, 65, 12), font=font_bold)
    draw1.text((990, y_card + 130), "5. Proposed Safe Correction: Re-index label files for Code 022 to Class ID 0 prior to model training.", fill=(22, 101, 52), font=font_bold)

canvas1.save(str(OUT_DIR / "cs_semantic_hole_vs_thread_error.jpg"), "JPEG", quality=92)
print("Saved cs_semantic_hole_vs_thread_error.jpg")


# =========================================================================
# CONTACT SHEET 2: OBJECTS VS THREAD ERROR (AITEX CODE 019 FUZZYBALL)
# =========================================================================
print("Generating Contact Sheet 2: Objects vs Thread Error (Code 019 Fuzzyball)...")
cs2_w = 2200
cs2_h = 1350
canvas2 = Image.new("RGB", (cs2_w, cs2_h), color=(248, 250, 252))
draw2 = ImageDraw.Draw(canvas2)

draw2.rectangle([(0, 0), (cs2_w, 120)], fill=(15, 23, 42))
draw2.text((30, 20), "SEMANTIC CLASS AUDIT 2: OBJECTS VS THREAD ERROR (AITEX CODE 019 FUZZYBALL)", fill=(255, 255, 255), font=font_title)
draw2.text((30, 60), "Investigating why 24 Fuzzyball boxes were written to disk as 'thread error' (class 3) instead of 'objects' (class 1).", fill=(226, 232, 240), font=font_sub)
draw2.text((30, 85), "Cause: process_aitex_tiles.py lacked code 019 in AITEX_DEFECT_MAP and fell back to default class ID 3.", fill=(251, 191, 36), font=font_bold)

sample_c19_ids = [
    "0022_019_02_t06_1224", "0023_019_02_t08_1632",
    "0048_019_04_t07_1428", "0050_019_03_t09_1836",
    "0057_019_06_t11_2244", "0059_019_01_t11_2244"
]

for idx, s_id in enumerate(sample_c19_ids):
    y_card = y_pos + idx * (card_h + 15)
    draw2.rectangle([(30, y_card), (cs2_w - 30, y_card + card_h)], fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    
    img, mask_crop, boxes = load_aitex_tile_and_mask(s_id)
    
    # 1. Metadata panel
    draw2.rectangle([(30, y_card), (400, y_card + card_h)], fill=(241, 245, 249))
    draw2.text((45, y_card + 15), f"SAMPLE {idx+1}: {s_id}", fill=(15, 23, 42), font=font_bold)
    draw2.text((45, y_card + 40), "Source Dataset: AITEX Panoramic Strip", fill=(71, 85, 105), font=font_reg)
    draw2.text((45, y_card + 60), "Source Defect Code: 019 (Fuzzyball)", fill=(30, 41, 59), font=font_bold)
    draw2.text((45, y_card + 80), "Physical Morphology: Entangled lint / fuzz bundle", fill=(22, 101, 52), font=font_reg)
    draw2.text((45, y_card + 105), "Expected Canonical: 'objects' (Class ID 1)", fill=(22, 101, 52), font=font_bold)
    draw2.text((45, y_card + 125), "Written in Label File: 'thread error' (Class ID 3)", fill=(220, 38, 38), font=font_bold)
    draw2.text((45, y_card + 145), "Status: DISCREPANCY DETECTED", fill=(220, 38, 38), font=font_bold)
    
    # 2. Fabric tile with Disk Label (Red: thread error)
    if img is not None:
        vis_disk = img.copy()
        for b in boxes:
            cid, xc, yc, w, h = b
            bx1 = int((xc - w/2) * 256)
            by1 = int((yc - h/2) * 256)
            bx2 = int((xc + w/2) * 256)
            by2 = int((yc + h/2) * 256)
            cv2.rectangle(vis_disk, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(vis_disk, f"ID:{cid} thread_error", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        pil_disk = Image.fromarray(cv2.cvtColor(vis_disk, cv2.COLOR_BGR2RGB)).resize((150, 150))
        canvas2.paste(pil_disk, (430, y_card + 15))
        draw2.text((430, y_card + 2), "Physical Tile w/ Disk Label ID: 3", fill=(220, 38, 38), font=font_bold)
        
    # 3. Fabric tile with Semantic Expected Label (Cyan: objects)
    if img is not None:
        vis_exp = img.copy()
        for b in boxes:
            cid, xc, yc, w, h = b
            bx1 = int((xc - w/2) * 256)
            by1 = int((yc - h/2) * 256)
            bx2 = int((xc + w/2) * 256)
            by2 = int((yc + h/2) * 256)
            cv2.rectangle(vis_exp, (bx1, by1), (bx2, by2), (255, 140, 0), 2)
            cv2.putText(vis_exp, "ID:1 objects", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 140, 0), 1)
        pil_exp = Image.fromarray(cv2.cvtColor(vis_exp, cv2.COLOR_BGR2RGB)).resize((150, 150))
        canvas2.paste(pil_exp, (610, y_card + 15))
        draw2.text((610, y_card + 2), "Semantic Ground Truth ID: 1", fill=(194, 65, 12), font=font_bold)
        
    # 4. Ground-Truth Binary Mask
    if mask_crop is not None:
        vis_mask = np.zeros((256, 256, 3), dtype=np.uint8)
        vis_mask[mask_crop > 0] = [0, 255, 255]
        pil_mask = Image.fromarray(vis_mask).resize((150, 150))
        canvas2.paste(pil_mask, (790, y_card + 15))
        draw2.text((790, y_card + 2), "Binary GT Mask Crop", fill=(71, 85, 105), font=font_bold)
        
    # 5. Technical Forensic Notes
    draw2.rectangle([(970, y_card + 15), (cs2_w - 50, y_card + card_h - 15)], fill=(248, 250, 252), outline=(226, 232, 240))
    draw2.text((990, y_card + 25), "FORENSIC MORPHOLOGY & CODE AUDIT:", fill=(15, 23, 42), font=font_bold)
    draw2.text((990, y_card + 50), "1. Defect Morphology: A 3D clump of loose external fluff/lint attached to the substrate surface.", fill=(51, 65, 85), font=font_reg)
    draw2.text((990, y_card + 70), "2. Semantic Taxonomy: In both TILDA-OBB (Foreign Object) and TILDA Full (e4), loose surface matter is 'objects'.", fill=(51, 65, 85), font=font_reg)
    draw2.text((990, y_card + 90), "3. Root Cause of Error: process_aitex_tiles.py lacked code 019 mapping and defaulted to class ID 3.", fill=(220, 38, 38), font=font_bold)
    draw2.text((990, y_card + 110), "4. Impact on Dataset: 24 fuzzyball bounding boxes have class ID 3 instead of 1 in the .txt label files.", fill=(194, 65, 12), font=font_bold)
    draw2.text((990, y_card + 130), "5. Proposed Safe Correction: Re-index label files for Code 019 to Class ID 1 prior to model training.", fill=(22, 101, 52), font=font_bold)

canvas2.save(str(OUT_DIR / "cs_semantic_objects_vs_thread_error.jpg"), "JPEG", quality=92)
print("Saved cs_semantic_objects_vs_thread_error.jpg")


# =========================================================================
# CONTACT SHEET 3: OIL SPOT VS THREAD ERROR (AITEX CODE 029 CONTAMINATION)
# =========================================================================
print("Generating Contact Sheet 3: Oil Spot vs Thread Error (Code 029 Contamination)...")
cs3_w = 2200
cs3_h = 750
canvas3 = Image.new("RGB", (cs3_w, cs3_h), color=(248, 250, 252))
draw3 = ImageDraw.Draw(canvas3)

draw3.rectangle([(0, 0), (cs3_w, 120)], fill=(15, 23, 42))
draw3.text((30, 20), "SEMANTIC CLASS AUDIT 3: OIL SPOT VS THREAD ERROR (AITEX CODE 029 CONTAMINATION)", fill=(255, 255, 255), font=font_title)
draw3.text((30, 60), "Investigating why 1 Contamination box was written to disk as 'thread error' (class 3) instead of 'oil spot' (class 2).", fill=(226, 232, 240), font=font_sub)
draw3.text((30, 85), "Cause: process_aitex_tiles.py lacked code 029 in AITEX_DEFECT_MAP and fell back to default class ID 3.", fill=(251, 191, 36), font=font_bold)

# Sole sample for code 029: 0083_029_04_t09_1836
s_id = "0083_029_04_t09_1836"
y_card = 160
card_h_3 = 450
draw3.rectangle([(30, y_card), (cs3_w - 30, y_card + card_h_3)], fill=(255, 255, 255), outline=(226, 232, 240), width=1)

img, mask_crop, boxes = load_aitex_tile_and_mask(s_id)

# Metadata panel
draw3.rectangle([(30, y_card), (420, y_card + card_h_3)], fill=(241, 245, 249))
draw3.text((45, y_card + 25), f"SAMPLE: {s_id}", fill=(15, 23, 42), font=font_bold)
draw3.text((45, y_card + 55), "Source Dataset: AITEX Strip 0083_029_04", fill=(71, 85, 105), font=font_reg)
draw3.text((45, y_card + 80), "Fabric: aitex_fabric_04 (Patterned/Structured)", fill=(71, 85, 105), font=font_reg)
draw3.text((45, y_card + 105), "Source Defect Code: 029 (Contamination)", fill=(30, 41, 59), font=font_bold)
draw3.text((45, y_card + 135), "Physical Morphology: Diffuse chemical / grease stain", fill=(22, 101, 52), font=font_reg)
draw3.text((45, y_card + 165), "Expected Canonical: 'oil spot' (Class ID 2)", fill=(22, 101, 52), font=font_bold)
draw3.text((45, y_card + 195), "Written in Label File: 'thread error' (Class ID 3)", fill=(220, 38, 38), font=font_bold)
draw3.text((45, y_card + 225), "Split Assignment: TEST SET", fill=(194, 65, 12), font=font_bold)
draw3.text((45, y_card + 255), "Status: DISCREPANCY DETECTED", fill=(220, 38, 38), font=font_bold)

# Images (Larger 256x256 display)
if img is not None:
    vis_disk = img.copy()
    for b in boxes:
        cid, xc, yc, w, h = b
        bx1 = int((xc - w/2) * 256)
        by1 = int((yc - h/2) * 256)
        bx2 = int((xc + w/2) * 256)
        by2 = int((yc + h/2) * 256)
        cv2.rectangle(vis_disk, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
        cv2.putText(vis_disk, f"ID:{cid} thread_error", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    pil_disk = Image.fromarray(cv2.cvtColor(vis_disk, cv2.COLOR_BGR2RGB)).resize((256, 256))
    canvas3.paste(pil_disk, (450, y_card + 40))
    draw3.text((450, y_card + 20), "Physical Tile w/ Disk Label ID: 3", fill=(220, 38, 38), font=font_bold)
    
if img is not None:
    vis_exp = img.copy()
    for b in boxes:
        cid, xc, yc, w, h = b
        bx1 = int((xc - w/2) * 256)
        by1 = int((yc - h/2) * 256)
        bx2 = int((xc + w/2) * 256)
        by2 = int((yc + h/2) * 256)
        cv2.rectangle(vis_exp, (bx1, by1), (bx2, by2), (200, 0, 200), 2)
        cv2.putText(vis_exp, "ID:2 oil_spot", (bx1, max(15, by1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 200), 1)
    pil_exp = Image.fromarray(cv2.cvtColor(vis_exp, cv2.COLOR_BGR2RGB)).resize((256, 256))
    canvas3.paste(pil_exp, (740, y_card + 40))
    draw3.text((740, y_card + 20), "Semantic Ground Truth ID: 2", fill=(147, 51, 234), font=font_bold)
    
if mask_crop is not None:
    vis_mask = np.zeros((256, 256, 3), dtype=np.uint8)
    vis_mask[mask_crop > 0] = [0, 255, 255]
    pil_mask = Image.fromarray(vis_mask).resize((256, 256))
    canvas3.paste(pil_mask, (1030, y_card + 40))
    draw3.text((1030, y_card + 20), "Binary GT Mask Crop", fill=(71, 85, 105), font=font_bold)

# Forensic Notes
draw3.rectangle([(1320, y_card + 40), (cs3_w - 50, y_card + card_h_3 - 40)], fill=(248, 250, 252), outline=(226, 232, 240))
draw3.text((1340, y_card + 60), "FORENSIC MORPHOLOGY & CODE AUDIT:", fill=(15, 23, 42), font=font_bold)
draw3.text((1340, y_card + 95), "1. Defect Morphology: A dark grease/oil spot discoloration absorbed into warp & weft threads.", fill=(51, 65, 85), font=font_reg)
draw3.text((1340, y_card + 125), "2. Semantic Taxonomy: In both TILDA-OBB (Stain) and TILDA Full (e3), chemical spots are 'oil spot' (ID 2).", fill=(51, 65, 85), font=font_reg)
draw3.text((1340, y_card + 155), "3. Root Cause of Error: process_aitex_tiles.py line 135 lacked code 029 and defaulted to class ID 3.", fill=(220, 38, 38), font=font_bold)
draw3.text((1340, y_card + 185), "4. Impact on Dataset: Exactly 1 contamination bounding box has class ID 3 instead of 2 in test.csv.", fill=(194, 65, 12), font=font_bold)
draw3.text((1340, y_card + 215), "5. Proposed Safe Correction: Re-index label file 0083_029_04_t09_1836.txt to Class ID 2 prior to training.", fill=(22, 101, 52), font=font_bold)

canvas3.save(str(OUT_DIR / "cs_semantic_oilspot_vs_thread_error.jpg"), "JPEG", quality=92)
print("Saved cs_semantic_oilspot_vs_thread_error.jpg")

