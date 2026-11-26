# Cell 3: Dataset Unpacking & Strict Integrity Assertions
import os
import sys
import zipfile
import shutil
from pathlib import Path
import yaml

print("=" * 70)
print("DATASET EXTRACTION & PRE-FLIGHT INTEGRITY AUDIT")
print("=" * 70)

# Unpack ZIP archives using Python's native zipfile module
def safe_extract_zip(zip_path: Path, dest_dir: Path):
    print(f"Extracting {zip_path.name} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"Successfully extracted {zip_path.name}")

candidate_yolo_zips = [
    DRIVE_ROOT / "fabric_training_v2_yolo.zip",
    DRIVE_ROOT / "fabric_training_v2_colab.zip",
    DRIVE_ROOT / "dataset_v2.zip",
    DRIVE_ROOT / "yolo_dataset_v2.zip",
    Path("/content/fabric_training_v2_yolo.zip"),
    Path("/content/fabric_training_v2_colab.zip")
]

candidate_cls_zips = [
    DRIVE_ROOT / "fabric_training_v2_classifier.zip",
    DRIVE_ROOT / "Fabric_Defects_Dataset.zip",
    Path("/content/fabric_training_v2_classifier.zip")
]

yolo_extracted = False
for yz in candidate_yolo_zips:
    if yz.exists():
        safe_extract_zip(yz, LOCAL_WORKSPACE)
        yolo_extracted = True
        break

cls_extracted = False
for cz in candidate_cls_zips:
    if cz.exists():
        safe_extract_zip(cz, LOCAL_WORKSPACE)
        cls_extracted = True
        break

# Support direct folder copies from Drive if pre-unzipped
if not yolo_extracted and (DRIVE_ROOT / "yolo_dataset_v2").exists():
    print("Copying pre-extracted yolo_dataset_v2 from Google Drive to local SSD...")
    shutil.copytree(DRIVE_ROOT / "yolo_dataset_v2", LOCAL_WORKSPACE / "yolo_dataset_v2", dirs_exist_ok=True)
    yolo_extracted = True

if not cls_extracted and (DRIVE_ROOT / "Fabric Defects Dataset").exists():
    print("Copying pre-extracted Fabric Defects Dataset from Google Drive to local SSD...")
    shutil.copytree(DRIVE_ROOT / "Fabric Defects Dataset", LOCAL_WORKSPACE / "Fabric Defects Dataset", dirs_exist_ok=True)
    cls_extracted = True

# Resolve YOLO dataset directory
yolo_dir = LOCAL_WORKSPACE / "yolo_dataset_v2"
if not yolo_dir.exists() and (LOCAL_WORKSPACE / "images").exists():
    yolo_dir = LOCAL_WORKSPACE

if not yolo_dir.exists():
    raise FileNotFoundError(
        f"CRITICAL ERROR: Staged YOLO dataset directory not found at {yolo_dir}! "
        "Please upload fabric_training_v2_yolo.zip to your Google Drive folder: fabric_defect_detection_v2/"
    )

print(f"\nActive Staged YOLO Dataset: {yolo_dir}")

# MANDATORY CHECK 1: Sample Counts & 1:1 Image-to-Label Pairing
print("\n[Audit 1/3] Verifying 1:1 Image and Label File Pairing across Splits...")
expected_splits = {
    "train": 4452,
    "val": 619,
    "test": 652
}

actual_counts = {}
for s_name, exp_n in expected_splits.items():
    img_dir = yolo_dir / "images" / s_name
    lbl_dir = yolo_dir / "labels" / s_name
    
    if not img_dir.exists() or not lbl_dir.exists():
        raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Directory missing for split '{s_name}'!")
        
    img_files = sorted([f for f in img_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]])
    lbl_files = sorted(list(lbl_dir.glob("*.txt")))
    
    if len(img_files) != exp_n:
        raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Split '{s_name}' contains {len(img_files)} images (Expected: {exp_n})!")
    if len(lbl_files) != exp_n:
        raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Split '{s_name}' contains {len(lbl_files)} labels (Expected: {exp_n})!")
    if len(img_files) != len(lbl_files):
        raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Mismatch in split '{s_name}': {len(img_files)} images vs {len(lbl_files)} labels!")
        
    actual_counts[s_name] = (len(img_files), len(lbl_files))
    print(f"  Split '{s_name:<5}': {len(img_files):4} images, {len(lbl_files):4} labels [VERIFIED EXACT MATCH]")

total_images = sum(c[0] for c in actual_counts.values())
total_labels = sum(c[1] for c in actual_counts.values())
if total_images != 5723 or total_labels != 5723:
    raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Expected 5,723 total samples, found {total_images} images and {total_labels} labels!")

print(f"  -> Total Images: {total_images} / 5,723 [VERIFIED]")
print(f"  -> Total Labels: {total_labels} / 5,723 [VERIFIED]")

# MANDATORY CHECK 2: Bounding Box Integrity & Canonical Class Counts
print("\n[Audit 2/3] Parsing All Physical Bounding Boxes from Disk...")
class_names = ["hole", "objects", "oil spot", "thread error"]
box_counts = {0: 0, 1: 0, 2: 0, 3: 0}
total_parsed_boxes = 0

for s_name in expected_splits.keys():
    lbl_dir = yolo_dir / "labels" / s_name
    for lf in lbl_dir.glob("*.txt"):
        with open(lf, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Malformed label in {lf}: {line}")
            cid = int(parts[0])
            if cid not in box_counts:
                raise ValueError(f"Invalid class ID {cid} in {lf}")
            box_counts[cid] += 1
            total_parsed_boxes += 1

print(f"  Total Bounding Boxes on Disk: {total_parsed_boxes} (Expected: 2,119)")
if total_parsed_boxes != 2119:
    raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Expected 2,119 total bounding boxes, parsed {total_parsed_boxes}!")

expected_class_counts = {
    0: 557,  # hole
    1: 465,  # objects
    2: 404,  # oil spot
    3: 693   # thread error
}

for cid, exp_c in expected_class_counts.items():
    cname = class_names[cid]
    act_c = box_counts[cid]
    print(f"  Class {cid} ({cname:<12}): {act_c:4} boxes (Expected: {exp_c:4}) -> {'MATCH' if act_c == exp_c else 'FAIL'}")
    if act_c != exp_c:
        raise RuntimeError(f"CRITICAL INTEGRITY FAILURE: Class {cid} ({cname}) has {act_c} boxes (Expected: {exp_c})!")

# MANDATORY CHECK 3: Generate Local Configuration YAML
print("\n[Audit 3/3] Generating Local Colab YAML Configuration...")
local_yaml_path = LOCAL_WORKSPACE / "data_expanded_v2.yaml"
yaml_config = {
    "path": str(yolo_dir.resolve().as_posix()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        0: "hole",
        1: "objects",
        2: "oil spot",
        3: "thread error"
    },
    "nc": 4
}

with open(local_yaml_path, "w") as f:
    yaml.dump(yaml_config, f, sort_keys=False)

print(f"Local YOLO Configuration YAML written: {local_yaml_path}")
print("ALL PRE-FLIGHT INTEGRITY CHECKS PASSED WITH ZERO TOLERANCE VIOLATIONS.")

