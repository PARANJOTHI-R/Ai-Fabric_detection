"""
Dataset V2 — Cloud Training Package Builder
===========================================
Packages Dataset V2, split manifests, dataset YAML, and classifier training assets
into an optimized ZIP archive for upload to Google Drive and Google Colab execution.

Options:
    --all             : Packages both YOLOv8 dataset and Fabric Defects Dataset (~2.5 GB) [Default]
    --yolo-only       : Packages only the YOLOv8 staged dataset (~850 MB)
    --classifier-only : Packages only the Classifier dataset (~1.6 GB)
"""

import os
import sys
import argparse
import zipfile
import hashlib
from pathlib import Path

ROOT = Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection")
STAGED_YOLO_DIR = ROOT / "data_expanded_v2" / "yolo_dataset_v2"
CLASSIFIER_DIR = ROOT / "Fabric Defects Dataset"
SPLITS_DIR = ROOT / "data_expanded_v2" / "splits"
METADATA_DIR = ROOT / "data_expanded_v2" / "metadata"


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def package_archive(mode: str, output_zip: Path):
    print("=" * 70)
    print(f"PACKAGING CLOUD TRAINING ARCHIVE [Mode: {mode}]")
    print(f"Target: {output_zip}")
    print("=" * 70)

    if output_zip.exists():
        print(f"Removing existing archive: {output_zip}")
        output_zip.unlink()

    files_added = 0
    total_bytes = 0

    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Package YOLO Dataset
        if mode in ["all", "yolo-only"]:
            print("\n[1/3] Adding YOLOv8 Staged Dataset (data_expanded_v2/yolo_dataset_v2/)...")
            for root, _, files in os.walk(STAGED_YOLO_DIR):
                for f in files:
                    fp = Path(root) / f
                    rel_arc = "yolo_dataset_v2" / fp.relative_to(STAGED_YOLO_DIR)
                    zf.write(fp, arcname=str(rel_arc).replace("\\", "/"))
                    files_added += 1
                    total_bytes += fp.stat().st_size
            print(f"  Added {files_added} files from yolo_dataset_v2.")

            # Add data_expanded_v2.yaml
            yaml_path = ROOT / "data_expanded_v2.yaml"
            if yaml_path.exists():
                zf.write(yaml_path, arcname="data_expanded_v2.yaml")
                files_added += 1

            # Add Phase 4 split manifests and audit
            for mf in ["phase4_train.csv", "phase4_val.csv", "phase4_test.csv"]:
                p = SPLITS_DIR / mf
                if p.exists():
                    zf.write(p, arcname=f"splits/{mf}")
                    files_added += 1

            for meta in ["phase4_integrity_audit.json", "phase4_class_correction_log.csv", "phase4_dataset_inventory.csv"]:
                p = METADATA_DIR / meta
                if p.exists():
                    zf.write(p, arcname=f"metadata/{meta}")
                    files_added += 1

        # 2. Package Classifier Dataset
        if mode in ["all", "classifier-only"]:
            print("\n[2/3] Adding Fabric Defects Dataset for 6-class Classifier...")
            cls_count = 0
            if CLASSIFIER_DIR.exists():
                for root, _, files in os.walk(CLASSIFIER_DIR):
                    for f in files:
                        fp = Path(root) / f
                        if fp.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                            rel_arc = "Fabric Defects Dataset" / fp.relative_to(CLASSIFIER_DIR)
                            zf.write(fp, arcname=str(rel_arc).replace("\\", "/"))
                            files_added += 1
                            cls_count += 1
                            total_bytes += fp.stat().st_size
                print(f"  Added {cls_count} images from Fabric Defects Dataset.")
            else:
                print(f"  WARNING: {CLASSIFIER_DIR} not found!")

            # Add existing classifier split if available
            cls_split = ROOT / "results" / "new_classifier" / "dataset_split.json"
            if cls_split.exists():
                zf.write(cls_split, arcname="classifier_metadata/dataset_split.json")
                files_added += 1

            cls_classes = ROOT / "results" / "new_classifier" / "classifier_classes.json"
            if cls_classes.exists():
                zf.write(cls_classes, arcname="classifier_metadata/classifier_classes.json")
                files_added += 1

    zip_size_mb = output_zip.stat().st_size / (1024 * 1024)
    zip_size_gb = zip_size_mb / 1024
    print("\n" + "=" * 70)
    print(f"PACKAGING COMPLETE: {output_zip.name}")
    print(f"Total files in archive: {files_added:,}")
    print(f"Uncompressed data:     {total_bytes / (1024*1024):.2f} MB ({total_bytes / (1024*1024*1024):.2f} GB)")
    print(f"Compressed archive:    {zip_size_mb:.2f} MB ({zip_size_gb:.2f} GB)")
    print(f"SHA-256 Checksum:      {compute_sha256(output_zip)}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Package Dataset V2 for Google Colab GPU training.")
    parser.add_argument("--mode", choices=["all", "yolo-only", "classifier-only"], default="all",
                        help="Packaging mode: all, yolo-only, or classifier-only")
    parser.add_argument("--output", type=str, default="fabric_training_v2_colab.zip",
                        help="Output zip filename")
    args = parser.parse_args()

    out_path = ROOT / args.output
    package_archive(args.mode, out_path)


if __name__ == "__main__":
    main()

