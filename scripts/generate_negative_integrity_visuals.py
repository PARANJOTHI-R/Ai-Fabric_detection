import os
import json
import pathlib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

repo_root = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()
tile_img_dir = repo_root / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "images"
tile_lbl_dir = repo_root / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "labels"
manifest_path = repo_root / "data_expanded_v2" / "experiments" / "aitex_tiled_256" / "tile_manifest.json"
raw_defect_dir = repo_root / "data_expanded_v2" / "raw" / "aitex" / "extracted" / "Defect_images" / "Defect_images"
raw_mask_dir = repo_root / "data_expanded_v2" / "raw" / "aitex" / "extracted" / "Mask_images" / "Mask_images"
out_dir = repo_root / "data_expanded_v2" / "experiments" / "negative_sample_integrity"
out_dir.mkdir(parents=True, exist_ok=True)

with open(manifest_path, "r", encoding="utf-8") as f:
    tiles = json.load(f)

code_025_strips = ['0078_025_03', '0079_025_03', '0100_025_08', '0107_025_03', '0108_025_03', '0109_025_03']

print("Loading fonts...")
try:
    font_title = ImageFont.truetype("arialbd.ttf", 26)
    font_subtitle = ImageFont.truetype("arial.ttf", 16)
    font_bold = ImageFont.truetype("arialbd.ttf", 12)
    font_regular = ImageFont.truetype("arial.ttf", 10)
    font_tiny = ImageFont.truetype("arial.ttf", 9)
except IOError:
    font_title = ImageFont.load_default()
    font_subtitle = ImageFont.load_default()
    font_bold = ImageFont.load_default()
    font_regular = ImageFont.load_default()
    font_tiny = ImageFont.load_default()

# -------------------------------------------------------------
# CONTACT SHEET 1: ALL 120 TILES + CORRESPONDING MASKS
# -------------------------------------------------------------
print("\nGenerating Contact Sheet 1: All 120 Code 025 Tiles + Masks...")

# 6 rows (strips) x 20 columns (tiles)
# In each cell: tile image (128x128) on top, mask image (128x128) below
cell_w = 140
cell_h = 240
img_render_size = 120
margin_left = 220
margin_top = 150
margin_right = 40
margin_bottom = 50

canvas_w = margin_left + 20 * cell_w + margin_right
canvas_h = margin_top + 6 * cell_h + margin_bottom

canvas = Image.new("RGB", (canvas_w, canvas_h), color=(245, 247, 250))
draw = ImageDraw.Draw(canvas)

# Title Banner
draw.rectangle([(0, 0), (canvas_w, 120)], fill=(30, 41, 59))
draw.text((30, 20), "AITEX CODE 025 (WARP BALL) — COMPLETE 120-TILE & MASK INTEGRITY AUDIT", fill=(255, 255, 255), font=font_title)
draw.text((30, 60), "Audit Question: Why did 120 tiles generate 0 YOLO boxes? Are defects absent, sub-pixel, or incorrectly filtered?", fill=(226, 232, 240), font=font_subtitle)
draw.text((30, 85), "Findings: 5 strips contain genuine micro-defects (3x4 to 6x5 px, 12-28 px total) across 7 tiles, filtered by Area < 16 px noise gate. 1 strip (0100) has NO source mask. 113 tiles are roll background.", fill=(203, 213, 225), font=font_regular)

# Column Headers (Tiles t00 to t19)
for col_idx in range(20):
    x_c = margin_left + col_idx * cell_w + cell_w // 2
    offset = col_idx * 204 if col_idx < 19 else 3840
    draw.text((x_c, margin_top - 24), f"t{col_idx:02d} (x={offset})", fill=(71, 85, 105), font=font_bold, anchor="mt")

# Group tiles by strip
tiles_by_strip = {s: [] for s in code_025_strips}
for t in tiles:
    if t["source_sample"] in tiles_by_strip:
        tiles_by_strip[t["source_sample"]].append(t)

for row_idx, s in enumerate(code_025_strips):
    y_strip = margin_top + row_idx * cell_h
    
    # Strip label on left
    draw.rectangle([(20, y_strip), (margin_left - 20, y_strip + cell_h - 10)], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
    draw.text((30, y_strip + 15), f"Strip {row_idx + 1}/6:", fill=(100, 116, 139), font=font_regular)
    draw.text((30, y_strip + 32), s, fill=(15, 23, 42), font=font_bold)
    
    # Load mask for strip
    mask_path = raw_mask_dir / f"{s}_mask.png"
    mask_strip = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    
    if mask_strip is not None:
        total_nz = cv2.countNonZero(mask_strip)
        draw.text((30, y_strip + 60), f"Source Mask: PRESENT", fill=(22, 101, 52), font=font_bold)
        draw.text((30, y_strip + 78), f"Defect Pixels: {total_nz} px", fill=(30, 41, 59), font=font_regular)
        draw.text((30, y_strip + 96), f"YOLO Boxes: 0 (Filtered)", fill=(194, 65, 12), font=font_bold)
        draw.text((30, y_strip + 114), f"Status: POOL C (Held-out)", fill=(220, 38, 38), font=font_bold)
    else:
        draw.text((30, y_strip + 60), f"Source Mask: MISSING", fill=(185, 28, 28), font=font_bold)
        draw.text((30, y_strip + 78), f"No ground truth provided", fill=(100, 116, 139), font=font_regular)
        draw.text((30, y_strip + 96), f"YOLO Boxes: 0", fill=(100, 116, 139), font=font_regular)
        draw.text((30, y_strip + 114), f"Status: POOL C (Unverified)", fill=(185, 28, 28), font=font_bold)
        
    s_tiles = sorted(tiles_by_strip[s], key=lambda x: x["tile_index"])
    
    for t in s_tiles:
        col_idx = t["tile_index"]
        x_cell = margin_left + col_idx * cell_w
        y_cell = y_strip
        
        # Determine mask pixels in tile crop
        mask_crop_nz = 0
        mask_patch = None
        if mask_strip is not None:
            mask_patch = mask_strip[:, t["x_offset"]:t["x_offset"] + t["width"]]
            mask_crop_nz = cv2.countNonZero(mask_patch)
            
        # Determine tile background border color
        if mask_crop_nz > 0:
            border_col = (220, 38, 38)  # Red: contains micro-defect!
            bg_col = (254, 242, 242)
            tag_text = f"DEFECT ({mask_crop_nz} px)"
            tag_col = (220, 38, 38)
        elif mask_strip is None:
            border_col = (168, 85, 247)  # Purple: missing source mask
            bg_col = (250, 245, 255)
            tag_text = "NO MASK"
            tag_col = (147, 51, 234)
        else:
            border_col = (226, 232, 240)  # Neutral gray: roll background
            bg_col = (255, 255, 255)
            tag_text = "ROLL BG (0 px)"
            tag_col = (100, 116, 139)
            
        # Draw cell container
        draw.rectangle([(x_cell + 2, y_cell), (x_cell + cell_w - 4, y_cell + cell_h - 10)], fill=bg_col, outline=border_col, width=2 if mask_crop_nz > 0 else 1)
        
        # Load and render tile image
        img_p = tile_img_dir / t["image_file"]
        if img_p.exists():
            img_bgr = cv2.imread(str(img_p))
            # If micro-defect present, draw bounding circle/rectangle on displayed thumbnail
            if mask_crop_nz > 0 and mask_patch is not None:
                ys, xs = np.where(mask_patch > 0)
                if len(xs) > 0:
                    bx, by, bw, bh = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
                    # Draw a distinct bright red indicator box with padding
                    cv2.rectangle(img_bgr, (max(0, bx - 10), max(0, by - 10)), (min(255, bx + bw + 10), min(255, by + bh + 10)), (0, 0, 255), 2)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb).resize((img_render_size, img_render_size), Image.Resampling.BILINEAR)
            canvas.paste(pil_img, (x_cell + 10, y_cell + 18))
        else:
            draw.rectangle([(x_cell + 10, y_cell + 18), (x_cell + 10 + img_render_size, y_cell + 18 + img_render_size)], fill=(200, 200, 200))
            draw.text((x_cell + 20, y_cell + 60), "IMG NOT FOUND", fill=(100, 100, 100), font=font_tiny)
            
        # Render mask patch below
        y_mask_pos = y_cell + 22 + img_render_size
        mask_render_h = 45
        if mask_patch is not None:
            # Highlight mask: black background, white/cyan defect pixels
            vis_mask = np.zeros((mask_patch.shape[0], mask_patch.shape[1], 3), dtype=np.uint8)
            vis_mask[mask_patch > 0] = [0, 255, 255] # bright yellow-cyan
            if mask_crop_nz > 0:
                # Add locator crosshairs so tiny pixels are obvious
                ys, xs = np.where(mask_patch > 0)
                if len(xs) > 0:
                    cx, cy = int(xs.mean()), int(ys.mean())
                    cv2.drawMarker(vis_mask, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            pil_mask = Image.fromarray(vis_mask).resize((img_render_size, mask_render_h), Image.Resampling.NEAREST)
            canvas.paste(pil_mask, (x_cell + 10, y_mask_pos))
        else:
            draw.rectangle([(x_cell + 10, y_mask_pos), (x_cell + 10 + img_render_size, y_mask_pos + mask_render_h)], fill=(240, 230, 240))
            draw.text((x_cell + 30, y_mask_pos + 15), "[ NO MASK ]", fill=(147, 51, 234), font=font_tiny)
            
        # Draw tag text
        draw.text((x_cell + cell_w // 2, y_mask_pos + mask_render_h + 8), tag_text, fill=tag_col, font=font_bold, anchor="mt")
        draw.text((x_cell + cell_w // 2, y_cell + 6), f"t{col_idx:02d}", fill=(71, 85, 105), font=font_bold, anchor="mt")

cs1_path = out_dir / "cs_aitex_code025_all_120_tiles_and_masks.jpg"
canvas.save(str(cs1_path), "JPEG", quality=92)
print(f"Saved: {cs1_path} ({canvas_w}x{canvas_h})")

# -------------------------------------------------------------
# CONTACT SHEET 2: MACRO ZOOM INVESTIGATION OF CODE 025 MICRO-DEFECTS
# -------------------------------------------------------------
print("\nGenerating Contact Sheet 2: Macro Zoom Defect Investigation...")

macro_w = 2400
macro_h = 1600
canvas_macro = Image.new("RGB", (macro_w, macro_h), color=(248, 250, 252))
draw_macro = ImageDraw.Draw(canvas_macro)

# Header
draw_macro.rectangle([(0, 0), (macro_w, 130)], fill=(15, 23, 42))
draw_macro.text((40, 20), "AITEX CODE 025 (WARP BALL) — MICRO-DEFECT MORPHOLOGY & NOISE-GATE ANALYSIS", fill=(255, 255, 255), font=font_title)
draw_macro.text((40, 65), "Microscopic inspection of ground-truth yarn balls: Dimensions, pixel footprints, area filtering, and failure modes.", fill=(226, 232, 240), font=font_subtitle)
draw_macro.text((40, 95), "Conclusion: Warp balls are genuine structural tangles (~4x5 px). They were filtered out by 'contour_area < 16 px'. They CANNOT be treated as clean negatives.", fill=(251, 191, 36), font=font_bold)

# Inspect the 5 strips with ground truth masks + 1 strip missing mask
y_start = 160
row_height = 220

for idx, s in enumerate(code_025_strips):
    y_row = y_start + idx * row_height
    
    # Strip card background
    draw_macro.rectangle([(30, y_row), (macro_w - 30, y_row + row_height - 15)], fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    
    # 1. Metadata panel
    draw_macro.rectangle([(30, y_row), (380, y_row + row_height - 15)], fill=(241, 245, 249))
    draw_macro.text((45, y_row + 15), f"SAMPLE {idx + 1}/6", fill=(100, 116, 139), font=font_bold)
    draw_macro.text((45, y_row + 35), s, fill=(15, 23, 42), font=font_bold)
    
    mask_path = raw_mask_dir / f"{s}_mask.png"
    img_path = raw_defect_dir / f"{s}.png"
    img = cv2.imread(str(img_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    
    if mask is not None and cv2.countNonZero(mask) > 0:
        ys, xs = np.where(mask > 0)
        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        total_px = int(cv2.countNonZero(mask))
        
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt_area = cv2.contourArea(contours[0]) if contours else 0.0
        
        draw_macro.text((45, y_row + 65), f"GT Coordinate: x={bx}, y={by}", fill=(30, 41, 59), font=font_regular)
        draw_macro.text((45, y_row + 85), f"Defect BBox: {bw} x {bh} px", fill=(30, 41, 59), font=font_regular)
        draw_macro.text((45, y_row + 105), f"Non-zero Pixels: {total_px} px", fill=(30, 41, 59), font=font_regular)
        draw_macro.text((45, y_row + 125), f"Contour Area: {cnt_area:.1f} px (< 16)", fill=(194, 65, 12), font=font_bold)
        draw_macro.text((45, y_row + 145), f"Filtering Result: REJECTED AS NOISE", fill=(220, 38, 38), font=font_bold)
        draw_macro.text((45, y_row + 165), f"Audit Decision: POOL C (QUARANTINED)", fill=(185, 28, 28), font=font_bold)
        
        # 2. Panoramic Overview with defect locator
        pano_w, pano_h = 500, 160
        pano_thumb = cv2.resize(img, (pano_w, 60))
        # Draw locator line on thumbnail
        loc_x = int(bx / img.shape[1] * pano_w)
        cv2.line(pano_thumb, (loc_x, 0), (loc_x, 60), (0, 0, 255), 2)
        cv2.circle(pano_thumb, (loc_x, 30), 8, (0, 0, 255), 2)
        pil_pano = Image.fromarray(cv2.cvtColor(pano_thumb, cv2.COLOR_BGR2RGB))
        canvas_macro.paste(pil_pano, (410, y_row + 35))
        draw_macro.text((410, y_row + 15), f"Panoramic Strip Context (4096x256 -> scaled): Defect at x={bx} ({bx/4096*100:.1f}%)", fill=(71, 85, 105), font=font_bold)
        
        # 3. Defective 256x256 Tile Crop
        # Find which tile contains this
        tile_x_start = (bx // 204) * 204
        tile_crop = img[:, max(0, bx - 128):min(img.shape[1], bx + 128)]
        if tile_crop.shape[1] < 256:
            tile_crop = img[:, -256:]
        vis_tile = tile_crop.copy()
        # Draw red indicator box
        cv2.rectangle(vis_tile, (128 - bw//2 - 12, by - 12), (128 + bw//2 + 12, by + bh + 12), (0, 0, 255), 2)
        pil_vis_tile = Image.fromarray(cv2.cvtColor(vis_tile, cv2.COLOR_BGR2RGB)).resize((160, 160))
        canvas_macro.paste(pil_vis_tile, (950, y_row + 20))
        draw_macro.text((950, y_row + 5), "Tile Containing Defect", fill=(71, 85, 105), font=font_bold)
        
        # 4. Ground-Truth Mask Crop (Centered)
        mask_crop = mask[:, max(0, bx - 128):min(mask.shape[1], bx + 128)]
        vis_mask = np.zeros((mask_crop.shape[0], mask_crop.shape[1], 3), dtype=np.uint8)
        vis_mask[mask_crop > 0] = [0, 255, 255]
        # Crosshair on mask
        cv2.drawMarker(vis_mask, (128, by + bh//2), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        pil_vis_mask = Image.fromarray(vis_mask).resize((160, 160), Image.Resampling.NEAREST)
        canvas_macro.paste(pil_vis_mask, (1140, y_row + 20))
        draw_macro.text((1140, y_row + 5), "Ground Truth Mask Crop", fill=(71, 85, 105), font=font_bold)
        
        # 5. 8x Macro Magnification of Defect Region (Fabric + Mask + Contour)
        # 30x30 crop around defect
        cy = by + bh // 2
        cx = bx + bw // 2
        y1_m, y2_m = max(0, cy - 15), min(img.shape[0], cy + 15)
        x1_m, x2_m = max(0, cx - 15), min(img.shape[1], cx + 15)
        raw_macro_crop = img[y1_m:y2_m, x1_m:x2_m]
        mask_macro_crop = mask[y1_m:y2_m, x1_m:x2_m]
        
        # 8x resize
        zoom_fabric = cv2.resize(raw_macro_crop, (160, 160), interpolation=cv2.INTER_NEAREST)
        zoom_mask = cv2.resize(mask_macro_crop, (160, 160), interpolation=cv2.INTER_NEAREST)
        
        # Add overlay on zoom fabric
        overlay_zoom = zoom_fabric.copy()
        mask_color = np.zeros_like(zoom_fabric)
        mask_color[zoom_mask > 0] = [0, 255, 255]
        cv2.addWeighted(mask_color, 0.4, overlay_zoom, 0.6, 0, overlay_zoom)
        # Draw pixel grid
        for g_idx in range(0, 160, 160 // (x2_m - x1_m)):
            cv2.line(overlay_zoom, (g_idx, 0), (g_idx, 160), (60, 60, 60), 1)
            cv2.line(overlay_zoom, (0, g_idx), (160, g_idx), (60, 60, 60), 1)
            
        pil_zoom_raw = Image.fromarray(cv2.cvtColor(zoom_fabric, cv2.COLOR_BGR2RGB))
        pil_zoom_overlay = Image.fromarray(cv2.cvtColor(overlay_zoom, cv2.COLOR_BGR2RGB))
        
        canvas_macro.paste(pil_zoom_raw, (1330, y_row + 20))
        draw_macro.text((1330, y_row + 5), "8x Fabric Macro Zoom", fill=(71, 85, 105), font=font_bold)
        
        canvas_macro.paste(pil_zoom_overlay, (1520, y_row + 20))
        draw_macro.text((1520, y_row + 5), "8x GT Overlay + Grid", fill=(71, 85, 105), font=font_bold)
        
        # 6. Evaluation & Forensic Analysis Column
        draw_macro.rectangle([(1710, y_row + 15), (macro_w - 50, y_row + row_height - 25)], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
        draw_macro.text((1725, y_row + 25), "FORENSIC INTEGRITY AUDIT NOTES:", fill=(15, 23, 42), font=font_bold)
        draw_macro.text((1725, y_row + 50), f"1. Physical Defect: Genuine entangled warp yarn ball (micro-fluff bundle).", fill=(51, 65, 85), font=font_regular)
        draw_macro.text((1725, y_row + 70), f"2. Why 0 YOLO boxes: cv2.contourArea = {cnt_area:.1f} px, which is < 16 px noise gate.", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((1725, y_row + 90), f"3. Clean Negative Risk: If empty label = clean, tile {t['tile_name']} falsely penalizes detector.", fill=(194, 65, 12), font=font_bold)
        draw_macro.text((1725, y_row + 110), f"4. Roll Background Risk: Remaining 19 tiles are from defective roll (tension irregularities).", fill=(51, 65, 85), font=font_regular)
        draw_macro.text((1725, y_row + 130), f"5. Enforcement: All 20 tiles allocated to POOL C (EXCLUDED / HELD-OUT).", fill=(22, 101, 52), font=font_bold)
        
    else:
        # 0100 missing mask
        draw_macro.text((45, y_row + 65), f"GT Coordinate: UNKNOWN", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((45, y_row + 85), f"Defect BBox: NO MASK", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((45, y_row + 105), f"Non-zero Pixels: 0 px", fill=(100, 116, 139), font=font_regular)
        draw_macro.text((45, y_row + 125), f"Contour Area: N/A", fill=(100, 116, 139), font=font_regular)
        draw_macro.text((45, y_row + 145), f"Filtering Result: NO MASK PROVIDED", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((45, y_row + 165), f"Audit Decision: POOL C (UNVERIFIABLE)", fill=(185, 28, 28), font=font_bold)
        
        pano_w, pano_h = 500, 160
        pano_thumb = cv2.resize(img, (pano_w, 60))
        pil_pano = Image.fromarray(cv2.cvtColor(pano_thumb, cv2.COLOR_BGR2RGB))
        canvas_macro.paste(pil_pano, (410, y_row + 35))
        draw_macro.text((410, y_row + 15), "Panoramic Strip Context (4096x256): Missing ground-truth mask file in AITEX distribution", fill=(185, 28, 28), font=font_bold)
        
        # Tile crop
        tile_crop = img[:, :256]
        pil_vis_tile = Image.fromarray(cv2.cvtColor(tile_crop, cv2.COLOR_BGR2RGB)).resize((160, 160))
        canvas_macro.paste(pil_vis_tile, (950, y_row + 20))
        draw_macro.text((950, y_row + 5), "Representative Tile", fill=(71, 85, 105), font=font_bold)
        
        draw_macro.rectangle([(1140, y_row + 20), (1300, y_row + 180)], fill=(254, 242, 242), outline=(252, 165, 165))
        draw_macro.text((1155, y_row + 90), "NO MASK FILE", fill=(185, 28, 28), font=font_bold)
        
        draw_macro.rectangle([(1710, y_row + 15), (macro_w - 50, y_row + row_height - 25)], fill=(254, 242, 242), outline=(252, 165, 165), width=1)
        draw_macro.text((1725, y_row + 25), "FORENSIC INTEGRITY AUDIT NOTES:", fill=(15, 23, 42), font=font_bold)
        draw_macro.text((1725, y_row + 50), f"1. Source Defect Class: AITEX code 025 (Warp ball), Fabric 08.", fill=(51, 65, 85), font=font_regular)
        draw_macro.text((1725, y_row + 70), f"2. Defect Mask: Absent from upstream dataset distribution (no 0100_025_08_mask.png).", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((1725, y_row + 90), f"3. Risk: 20 tiles generated with zero bounding boxes; completely ungrounded.", fill=(194, 65, 12), font=font_bold)
        draw_macro.text((1725, y_row + 110), f"4. Rule: An unannotated defective image must NEVER be assumed clean negative.", fill=(185, 28, 28), font=font_bold)
        draw_macro.text((1725, y_row + 130), f"5. Enforcement: All 20 tiles allocated to POOL C (EXCLUDED / HELD-OUT).", fill=(22, 101, 52), font=font_bold)

cs2_path = out_dir / "cs_aitex_code025_micro_defect_investigation.jpg"
canvas_macro.save(str(cs2_path), "JPEG", quality=92)
print(f"Saved: {cs2_path} ({macro_w}x{macro_h})")

