# Cell 5: Independent Evaluation of YOLOv8s on the Untouched Test Set
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

print("=" * 70)
print("INDEPENDENT YOLOV8s TEST SET EVALUATION (652 SAMPLES, 392 BOUNDING BOXES)")
print("=" * 70)

# Load best checkpoint verified from Google Drive
eval_model_path = DRIVE_CHECKPOINTS_YOLO / "best.pt"
if not eval_model_path.exists():
    eval_model_path = yolo_run_dir / "weights" / "best.pt"

print(f"Loading best YOLOv8s checkpoint: {eval_model_path}")
eval_model = YOLO(str(eval_model_path))

# Execute official evaluation on test split
test_metrics = eval_model.val(
    data=str(local_yaml_path),
    split="test",
    imgsz=640,
    batch=current_yolo_batch,
    conf=0.08,     # Production inspection confidence threshold
    iou=0.50,
    plots=True,
    device=0
)

# 1. Overall Bounding-Box Detection Metrics
mp = float(test_metrics.box.mp)
mr = float(test_metrics.box.mr)
map50 = float(test_metrics.box.map50)
map50_95 = float(test_metrics.box.map)

print("\n" + "=" * 60)
print("YOLOV8s OVERALL BOUNDING-BOX TEST PERFORMANCE:")
print(f"  Precision: {mp:.4f} ({mp*100:.2f}%)")
print(f"  Recall:    {mr:.4f} ({mr*100:.2f}%)")
print(f"  mAP50:     {map50:.4f} ({map50*100:.2f}%)")
print(f"  mAP50-95:  {map50_95:.4f} ({map50_95*100:.2f}%)")
print("=" * 60)

# 2. Per-Class Bounding-Box Metrics
class_names = ["hole", "objects", "oil spot", "thread error"]
per_class_summary = {}
print("\nPER-CLASS DETECTOR METRICS (BOUNDING-BOX LEVEL):")
for i, cname in enumerate(class_names):
    c_p = float(test_metrics.box.p[i]) if i < len(test_metrics.box.p) else 0.0
    c_r = float(test_metrics.box.r[i]) if i < len(test_metrics.box.r) else 0.0
    c_ap50 = float(test_metrics.box.ap50[i]) if i < len(test_metrics.box.ap50) else 0.0
    c_ap = float(test_metrics.box.ap[i]) if i < len(test_metrics.box.ap) else 0.0
    per_class_summary[cname] = {
        "precision": c_p,
        "recall": c_r,
        "map50": c_ap50,
        "map50_95": c_ap
    }
    print(f"  {cname:<14}: Precision={c_p:.4f}, Recall={c_r:.4f}, mAP50={c_ap50:.4f}, mAP50-95={c_ap:.4f}")

# Helper: Compute Box IoU in [x1, y1, x2, y2]
def compute_box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    b1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    b2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = b1_area + b2_area - inter_area
    return (inter_area / union_area) if union_area > 0.0 else 0.0

# 3. White/Half-White Hole Recall via One-to-One IoU >= 0.50 Matching
print("\nSUBSTRATE BENCHMARK: WHITE/HALF-WHITE HOLE DETECTION (tilda_run_c1r1e1):")
test_img_dir = yolo_dir / "images" / "test"
test_lbl_dir = yolo_dir / "labels" / "test"

white_hole_label_files = sorted(list(test_lbl_dir.glob("c1r1e1*.txt")))
gt_white_holes = {}
total_white_hole_gt_boxes = 0

for lf in white_hole_label_files:
    sid = lf.stem
    gt_white_holes[sid] = []
    with open(lf, "r") as fp:
        for line in fp:
            if line.strip():
                parts = line.split()
                cid = int(parts[0])
                if cid == 0:  # Class 0: hole
                    xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    x1 = xc - w / 2.0
                    y1 = yc - h / 2.0
                    x2 = xc + w / 2.0
                    y2 = yc + h / 2.0
                    gt_white_holes[sid].append([x1, y1, x2, y2])
                    total_white_hole_gt_boxes += 1

print(f"  Verified Ground-Truth Hole Bounding Boxes: {total_white_hole_gt_boxes} (Expected: 56)")
if total_white_hole_gt_boxes != 56:
    raise RuntimeError(f"CRITICAL ERROR: Expected 56 white hole ground truth boxes in test split, found {total_white_hole_gt_boxes}!")

white_hole_tp = 0
white_hole_fp = 0
white_hole_fn = 0

for sid, gt_boxes in gt_white_holes.items():
    # Find matching image
    img_candidates = list(test_img_dir.glob(f"{sid}.*"))
    if not img_candidates:
        continue
    preds = eval_model(str(img_candidates[0]), conf=0.08, imgsz=640, verbose=False)[0]
    
    # Extract predicted hole boxes in normalized coordinates [0, 1]
    pred_hole_boxes = []
    for b in preds.boxes:
        if int(b.cls[0].item()) == 0:
            xyxy_norm = b.xyxyn[0].tolist()
            pred_hole_boxes.append(xyxy_norm)

    # One-to-One IoU >= 0.50 Matching
    matched_gt = set()
    matched_pred = set()
    
    # Sort pairs by IoU descending
    candidate_pairs = []
    for p_idx, pb in enumerate(pred_hole_boxes):
        for g_idx, gb in enumerate(gt_boxes):
            iou_val = compute_box_iou(pb, gb)
            if iou_val >= 0.50:
                candidate_pairs.append((iou_val, p_idx, g_idx))
    
    candidate_pairs.sort(key=lambda x: x[0], reverse=True)
    for iou_val, p_idx, g_idx in candidate_pairs:
        if p_idx not in matched_pred and g_idx not in matched_gt:
            matched_pred.add(p_idx)
            matched_gt.add(g_idx)
            white_hole_tp += 1

    white_hole_fp += len(pred_hole_boxes) - len(matched_pred)
    white_hole_fn += len(gt_boxes) - len(matched_gt)

white_hole_recall = (white_hole_tp / total_white_hole_gt_boxes) if total_white_hole_gt_boxes > 0 else 0.0
white_hole_precision = (white_hole_tp / (white_hole_tp + white_hole_fp)) if (white_hole_tp + white_hole_fp) > 0 else 0.0

print(f"  True Positives (TP):   {white_hole_tp}")
print(f"  False Positives (FP):  {white_hole_fp}")
print(f"  False Negatives (FN):  {white_hole_fn}")
print(f"  White Hole Precision:  {white_hole_precision:.4f} ({white_hole_precision*100:.2f}%)")
print(f"  White Hole Box Recall: {white_hole_recall:.4f} ({white_hole_recall*100:.2f}%) [{white_hole_tp}/{total_white_hole_gt_boxes} boxes]")

# 4. Small-Defect Metrics via One-to-One IoU >= 0.50 Matching (< 32x32 pixels, area < 0.0025)
print("\nDEFECT GEOMETRY BENCHMARK: SMALL-DEFECT PERFORMANCE (< 32x32 pixels):")
SMALL_AREA_THRESHOLD = (32.0 * 32.0) / (640.0 * 640.0)

gt_small_boxes = {}
total_small_gt_boxes = 0

for lf in test_lbl_dir.glob("*.txt"):
    sid = lf.stem
    gt_small_boxes[sid] = []
    with open(lf, "r") as fp:
        for line in fp:
            if line.strip():
                parts = line.split()
                cid = int(parts[0])
                xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                area = w * h
                if area < SMALL_AREA_THRESHOLD:
                    x1 = xc - w / 2.0
                    y1 = yc - h / 2.0
                    x2 = xc + w / 2.0
                    y2 = yc + h / 2.0
                    gt_small_boxes[sid].append((cid, [x1, y1, x2, y2]))
                    total_small_gt_boxes += 1

print(f"  Total Ground-Truth Small Bounding Boxes on Test Split: {total_small_gt_boxes}")

small_tp = 0
small_fp = 0
small_fn = 0

for sid, small_list in gt_small_boxes.items():
    if not small_list:
        continue
    img_candidates = list(test_img_dir.glob(f"{sid}.*"))
    if not img_candidates:
        continue
    preds = eval_model(str(img_candidates[0]), conf=0.08, imgsz=640, verbose=False)[0]
    
    pred_small_boxes = []
    for b in preds.boxes:
        p_cid = int(b.cls[0].item())
        xyxy_norm = b.xyxyn[0].tolist()
        pw = xyxy_norm[2] - xyxy_norm[0]
        ph = xyxy_norm[3] - xyxy_norm[1]
        if (pw * ph) < (SMALL_AREA_THRESHOLD * 1.5):  # allow reasonable detection buffer
            pred_small_boxes.append((p_cid, xyxy_norm))

    matched_gt = set()
    matched_pred = set()
    pairs = []
    for p_idx, (p_cid, pb) in enumerate(pred_small_boxes):
        for g_idx, (g_cid, gb) in enumerate(small_list):
            if p_cid == g_cid:
                iou_val = compute_box_iou(pb, gb)
                if iou_val >= 0.50:
                    pairs.append((iou_val, p_idx, g_idx))

    pairs.sort(key=lambda x: x[0], reverse=True)
    for iou_val, p_idx, g_idx in pairs:
        if p_idx not in matched_pred and g_idx not in matched_gt:
            matched_pred.add(p_idx)
            matched_gt.add(g_idx)
            small_tp += 1

    small_fp += len(pred_small_boxes) - len(matched_pred)
    small_fn += len(small_list) - len(matched_gt)

small_recall = (small_tp / total_small_gt_boxes) if total_small_gt_boxes > 0 else 0.0
small_precision = (small_tp / (small_tp + small_fp)) if (small_tp + small_fp) > 0 else 0.0

print(f"  Small Defect TP:        {small_tp}")
print(f"  Small Defect FP:        {small_fp}")
print(f"  Small Defect FN:        {small_fn}")
print(f"  Small Defect Precision: {small_precision:.4f} ({small_precision*100:.2f}%)")
print(f"  Small Defect Recall:    {small_recall:.4f} ({small_recall*100:.2f}%) [{small_tp}/{total_small_gt_boxes} small boxes]")

# 5. Clean-White False-Positive Rate using Verified Manifest Metadata
print("\nSUBSTRATE BENCHMARK: CLEAN-WHITE IMAGE-LEVEL FALSE-POSITIVE RATE:")
test_manifest_path = yolo_dir / "test.csv"
if not test_manifest_path.exists():
    test_manifest_path = LOCAL_WORKSPACE / "splits" / "phase4_test.csv"

if not test_manifest_path.exists():
    raise FileNotFoundError("test.csv split manifest not found for verified clean-white sample evaluation!")

test_df = pd.read_csv(test_manifest_path)
clean_white_manifest = test_df[(test_df["fabric_group"] == "WHITE_HALF_WHITE") & (test_df["canonical_class"] == "none")]
expected_clean_white_n = 170
actual_clean_white_n = len(clean_white_manifest)

print(f"  Verified Clean-White Test Samples in Manifest: {actual_clean_white_n} (Expected: {expected_clean_white_n})")
if actual_clean_white_n != expected_clean_white_n:
    raise RuntimeError(f"CRITICAL ERROR: Expected {expected_clean_white_n} clean-white test samples, found {actual_clean_white_n}!")

clean_white_fp = 0
clean_white_tn = 0

for sid in clean_white_manifest["sample_id"]:
    img_candidates = list(test_img_dir.glob(f"{sid}.*"))
    if not img_candidates:
        continue
    res = eval_model(str(img_candidates[0]), conf=0.08, imgsz=640, verbose=False)[0]
    if len(res.boxes) > 0:
        clean_white_fp += 1
    else:
        clean_white_tn += 1

clean_white_denom = clean_white_fp + clean_white_tn
if clean_white_denom == 0:
    clean_white_fpr_str = "NOT EVALUATED (0 samples evaluated)"
    clean_white_fpr = None
else:
    clean_white_fpr = clean_white_fp / clean_white_denom
    clean_white_fpr_str = f"{clean_white_fpr:.4f} ({clean_white_fpr*100:.2f}%) [{clean_white_fp}/{clean_white_denom} images]"

print(f"  False Positives (FP):                           {clean_white_fp}")
print(f"  True Negatives (TN):                            {clean_white_tn}")
print(f"  Denominator (FP + TN):                          {clean_white_denom}")
print(f"  Clean-White False Positive Rate (Image-Level):  {clean_white_fpr_str}")

# 6. GPU Inference Latency Benchmarking (100 Test Samples)
sample_test_images = list(test_img_dir.glob("*.*"))[:100]
latencies = []
with torch.no_grad():
    for p in sample_test_images:
        t0 = time.time()
        _ = eval_model(str(p), conf=0.08, imgsz=640, verbose=False)
        torch.cuda.synchronize()
        latencies.append((time.time() - t0) * 1000)

mean_latency_ms = float(np.mean(latencies[5:]))  # Exclude warmup iterations
fps = 1000.0 / mean_latency_ms
print(f"\nGPU Inference Latency (Mean): {mean_latency_ms:.2f} ms/frame ({fps:.1f} FPS)")

# 7. Comparison with Verified Production Baseline (TILDA-400 v1 YOLOv8s)
print("\n" + "=" * 60)
print("COMPARISON WITH VERIFIED PRODUCTION BASELINE:")
print("  Baseline Checkpoint: results/yolov8s_fabric_full/weights/best.pt (Epoch 28, TILDA-400 v1)")
print("  Baseline Metrics:    Precision=0.7424, Recall=0.6272, mAP50=0.7330, mAP50-95=0.4667")
print(f"  Dataset V2 Model:    Precision={mp:.4f}, Recall={mr:.4f}, mAP50={map50:.4f}, mAP50-95={map50_95:.4f}")
delta_p = mp - 0.7424
delta_r = mr - 0.6272
delta_map50 = map50 - 0.7330
delta_map = map50_95 - 0.4667
print(f"  Delta Precision:     {delta_p:+.4f} ({delta_p*100:+.2f}%)")
print(f"  Delta Recall:        {delta_r:+.4f} ({delta_r*100:+.2f}%)")
print(f"  Delta mAP50:         {delta_map50:+.4f} ({delta_map50*100:+.2f}%)")
print(f"  Delta mAP50-95:      {delta_map:+.4f} ({delta_map*100:+.2f}%)")
print("=" * 60)

# Save Detailed Detector Metrics Report
detector_report = {
    "model": "YOLOv8s",
    "dataset": "Dataset V2 Staged (Phase 4 Final)",
    "test_samples_total": 652,
    "test_boxes_total": 392,
    "metrics_box_level": {
        "precision": mp,
        "recall": mr,
        "map50": map50,
        "map50_95": map50_95
    },
    "metrics_image_level": {
        "clean_white_fpr": clean_white_fpr,
        "clean_white_fp": clean_white_fp,
        "clean_white_tn": clean_white_tn,
        "clean_white_denominator": clean_white_denom
    },
    "white_hole_benchmark": {
        "ground_truth_boxes": total_white_hole_gt_boxes,
        "true_positives": white_hole_tp,
        "false_positives": white_hole_fp,
        "false_negatives": white_hole_fn,
        "precision": white_hole_precision,
        "recall": white_hole_recall
    },
    "small_defect_benchmark": {
        "ground_truth_small_boxes": total_small_gt_boxes,
        "true_positives": small_tp,
        "false_positives": small_fp,
        "false_negatives": small_fn,
        "precision": small_precision,
        "recall": small_recall
    },
    "per_class": per_class_summary,
    "latency": {
        "mean_latency_ms": mean_latency_ms,
        "fps": fps
    },
    "baseline_comparison": {
        "baseline_checkpoint": "results/yolov8s_fabric_full/weights/best.pt",
        "baseline_precision": 0.7424,
        "baseline_recall": 0.6272,
        "baseline_map50": 0.7330,
        "baseline_map50_95": 0.4667,
        "delta_precision": delta_p,
        "delta_recall": delta_r,
        "delta_map50": delta_map50,
        "delta_map50_95": delta_map
    }
}

with open(DRIVE_RESULTS / "detector_test_metrics.json", "w") as f:
    json.dump(detector_report, f, indent=2)

print(f"Saved complete detector metrics report to: {DRIVE_RESULTS / 'detector_test_metrics.json'}")
