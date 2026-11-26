# Cell 10: Final Google Drive Model Package Export & Checksum Verification
import os
import sys
import time
import json
import shutil
import hashlib
from pathlib import Path

print("=" * 70)
print("FINAL MODEL PACKAGE EXPORT & INTEGRITY VALIDATION")
print("=" * 70)

EXPORT_DIR = DRIVE_RESULTS / "final_model_package"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Export Destination: {EXPORT_DIR}")

# 1. Export YOLOv8s Best Checkpoint
yolo_best_src = DRIVE_CHECKPOINTS_YOLO / "best.pt"
if not yolo_best_src.exists():
    yolo_best_src = yolo_run_dir / "weights" / "best.pt"
shutil.copy2(yolo_best_src, EXPORT_DIR / "yolov8s_fabric_v2_best.pt")

# 2. Export MobileNetV3-Small Best Checkpoint
shutil.copy2(cls_best_checkpoint_path, EXPORT_DIR / "fabric_classifier_best.pth")

# 3. Export Classifier Classes JSON
cls_classes_export = {
    "classes": EXPECTED_CLASSES,
    "class_to_idx": EXPECTED_CLASS_TO_IDX,
    "idx_to_class": {i: c for i, c in enumerate(EXPECTED_CLASSES)},
    "defective_classes": [c for c in EXPECTED_CLASSES if c != "defect free"]
}
with open(EXPORT_DIR / "classifier_classes.json", "w") as f:
    json.dump(cls_classes_export, f, indent=2)

# 4. Export Training Configuration
training_config_export = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "dataset_version": "Dataset V2 Staged (Phase 4 Final)",
    "yolo_detector": {
        "architecture": "YOLOv8s",
        "input_resolution": 640,
        "classes": class_names,
        "epochs_trained": 50,
        "batch_size": current_yolo_batch,
        "optimizer": "AdamW",
        "mixed_precision": "FP16"
    },
    "classifier": {
        "architecture": "MobileNetV3-Small",
        "input_resolution": 224,
        "classes": EXPECTED_CLASSES,
        "epochs_trained": total_epochs,
        "batch_size": current_cls_batch,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "mixed_precision": "FP16"
    }
}
with open(EXPORT_DIR / "training_config.json", "w") as f:
    json.dump(training_config_export, f, indent=2)

# 5. Export Unified Model Metadata
unified_metadata = {
    "project": "AI-Based Fabric Defect Detection & Quality Inspection System",
    "version": "Dataset V2 Final",
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "yolo_detector": {
        "checkpoint": "yolov8s_fabric_v2_best.pt",
        "classes": class_names,
        "test_precision": mp,
        "test_recall": mr,
        "test_mAP50": map50,
        "test_mAP50_95": map50_95,
        "mean_latency_ms": mean_latency_ms
    },
    "classifier": {
        "checkpoint": "fabric_classifier_best.pth",
        "classes": EXPECTED_CLASSES,
        "test_accuracy": cls_acc,
        "test_macro_f1": cls_macro_f1,
        "test_weighted_f1": cls_weighted_f1,
        "binary_triage_accuracy": binary_acc,
        "defect_recall_sensitivity": defect_recall,
        "mean_latency_ms": cls_mean_latency
    }
}
with open(EXPORT_DIR / "model_metadata.json", "w") as f:
    json.dump(unified_metadata, f, indent=2)

# 6. Copy Metrics and Visualizations to Export Directory
if (DRIVE_RESULTS / "detector_test_metrics.json").exists():
    shutil.copy2(DRIVE_RESULTS / "detector_test_metrics.json", EXPORT_DIR / "detector_test_metrics.json")

if (DRIVE_RESULTS / "classifier_test_metrics.json").exists():
    shutil.copy2(DRIVE_RESULTS / "classifier_test_metrics.json", EXPORT_DIR / "classifier_test_metrics.json")

if (DRIVE_RESULTS / "classifier_confusion_matrix.png").exists():
    shutil.copy2(DRIVE_RESULTS / "classifier_confusion_matrix.png", EXPORT_DIR / "classifier_confusion_matrix.png")

yolo_results_plot = yolo_run_dir / "results.png"
if yolo_results_plot.exists():
    shutil.copy2(yolo_results_plot, EXPORT_DIR / "yolo_training_curves.png")

# 7. Compute SHA-256 Checksums
def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

checksum_entries = []
for p in sorted(EXPORT_DIR.glob("*.*")):
    if p.name != "CHECKSUMS.sha256":
        checksum = compute_sha256(p)
        checksum_entries.append(f"{checksum}  {p.name}")

with open(EXPORT_DIR / "CHECKSUMS.sha256", "w") as f:
    f.write("\n".join(checksum_entries) + "\n")

# MANDATORY CHECK: Confirm All Exported Files Exist and are Non-Empty
print("\nVerifying Exported Artifacts:")
expected_export_files = [
    "yolov8s_fabric_v2_best.pt",
    "fabric_classifier_best.pth",
    "classifier_classes.json",
    "training_config.json",
    "model_metadata.json",
    "detector_test_metrics.json",
    "classifier_test_metrics.json",
    "classifier_confusion_matrix.png",
    "CHECKSUMS.sha256"
]

for ef in expected_export_files:
    ep = EXPORT_DIR / ef
    if not ep.exists():
        raise RuntimeError(f"CRITICAL EXPORT FAILURE: Expected file {ef} was not generated in {EXPORT_DIR}!")
    size_bytes = ep.stat().st_size
    if size_bytes == 0:
        raise RuntimeError(f"CRITICAL EXPORT FAILURE: Exported file {ef} is empty (0 bytes)!")
    print(f"  {ef:<32}: {size_bytes:>10,d} bytes [VERIFIED NON-EMPTY]")

print("\nGenerated SHA-256 Checksums:")
for entry in checksum_entries:
    print(f"  {entry}")

print("\n" + "=" * 70)
print("TRAINING, EVALUATION, AND DRIVE EXPORT FULLY COMPLETED WITH SUCCESS!")
print("=" * 70)
print(f"All models and evaluation reports are safely persisted at:")
print(f"  {EXPORT_DIR}")

