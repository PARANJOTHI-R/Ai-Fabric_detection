"""
Task 1: Process and Register TILDA-OBB
Validates SHA-256 and ZIP integrity, extracts archive, audits contents, and updates download_manifest.csv.
"""

import csv
import hashlib
import os
import pathlib
import sys
import zipfile
from collections import Counter
from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARCHIVE_PATH = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_obb" / "archives" / "TILDA-OBB.zip"
EXTRACT_DIR = PROJECT_ROOT / "data_expanded_v2" / "raw" / "tilda_obb" / "extracted"
MANIFEST_PATH = PROJECT_ROOT / "data_expanded_v2" / "metadata" / "download_manifest.csv"

def compute_sha256(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def update_manifest_row(dataset_name: str, updates: dict):
    if not MANIFEST_PATH.exists():
        print(f"Error: manifest {MANIFEST_PATH} does not exist.")
        return

    rows = []
    fieldnames = []
    with open(MANIFEST_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row.get("dataset_name") == dataset_name:
                row.update(updates)
            rows.append(row)

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Updated manifest row for {dataset_name}.")

def main():
    print("=" * 80)
    print(" TASK 1: REGISTER TILDA-OBB")
    print("=" * 80)

    if not ARCHIVE_PATH.exists():
        print(f"[ERROR] TILDA-OBB archive not found at: {ARCHIVE_PATH}")
        sys.exit(1)

    file_size = ARCHIVE_PATH.stat().st_size
    print(f"Detected archive: {ARCHIVE_PATH.name} ({file_size} bytes / {file_size / (1024*1024):.2f} MB)")

    # 1. Compute SHA-256
    print("Computing SHA-256...")
    sha256_hash = compute_sha256(ARCHIVE_PATH)
    print(f"SHA-256: {sha256_hash}")

    # 2. Test ZIP integrity
    print("Validating ZIP archive integrity...")
    try:
        with zipfile.ZipFile(ARCHIVE_PATH, "r") as zf:
            bad_file = zf.testzip()
            if bad_file:
                print(f"[ERROR] Corrupt file inside ZIP: {bad_file}")
                update_manifest_row("TILDA-OBB (Oriented Bounding Boxes)", {
                    "downloaded_size": file_size,
                    "checksum": sha256_hash,
                    "status": "CORRUPT_ARCHIVE",
                    "extraction_status": "FAILED",
                    "error": f"Corrupt file: {bad_file}"
                })
                sys.exit(1)
            print("[SUCCESS] ZIP archive CRC test passed.")

            # 3. Extract
            print(f"Extracting to {EXTRACT_DIR}...")
            EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
            zf.extractall(EXTRACT_DIR)
            print("[SUCCESS] Extraction complete.")
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        update_manifest_row("TILDA-OBB (Oriented Bounding Boxes)", {
            "downloaded_size": file_size,
            "checksum": sha256_hash,
            "status": "EXTRACTION_FAILED",
            "extraction_status": "FAILED",
            "error": str(e)
        })
        sys.exit(1)

    # 4. Audit extracted files
    all_files = list(EXTRACT_DIR.rglob("*"))
    files = [f for f in all_files if f.is_file()]
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    images = [f for f in files if f.suffix.lower() in image_exts]
    txt_files = [f for f in files if f.suffix.lower() == ".txt"]
    xml_files = [f for f in files if f.suffix.lower() == ".xml"]
    json_files = [f for f in files if f.suffix.lower() == ".json"]

    readable_imgs = 0
    dims = Counter()
    for img_p in images:
        try:
            with Image.open(img_p) as img:
                w, h = img.size
                dims[(w, h)] += 1
                readable_imgs += 1
        except Exception:
            pass

    print(f"Extracted Total Files : {len(files)}")
    print(f"  Images Found        : {len(images)} (Readable: {readable_imgs})")
    print(f"  Text Files (.txt)   : {len(txt_files)}")
    print(f"  XML Files (.xml)    : {len(xml_files)}")
    print(f"  JSON Files (.json)  : {len(json_files)}")
    print(f"  Dimensions          : {dict(dims.most_common(5))}")

    # Top-level directory structure
    top_entries = list(EXTRACT_DIR.iterdir())
    print("Extracted Top-Level Entries:")
    for entry in top_entries:
        if entry.is_dir():
            sub = len(list(entry.glob("*")))
            print(f"  [DIR]  {entry.name}/ ({sub} items)")
        else:
            print(f"  [FILE] {entry.name}")

    # 5. Update download_manifest.csv
    update_manifest_row("TILDA-OBB (Oriented Bounding Boxes)", {
        "downloaded_size": file_size,
        "checksum": sha256_hash,
        "status": "DOWNLOADED_VERIFIED",
        "extraction_status": "EXTRACTED",
        "image_count": readable_imgs,
        "error": ""
    })
    print("\nTask 1 successfully finished.")

if __name__ == "__main__":
    main()

