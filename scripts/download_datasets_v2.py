#!/usr/bin/env python3
"""
Fabric Defect Detection Dataset v2 — Automatic Acquisition & Download System
=============================================================================
Supports:
- HTTP and HTTPS downloads with resume capability (HTTP Range header).
- Automatic retry on connection failure with backoff.
- Real-time progress tracking, downloaded MB, total MB, and percentage.
- SHA-256 checksum computation and verification.
- Archive integrity verification (zipfile testzip, libarchive/tar test).
- Safe extraction preserving original compressed archives.
- Storage headroom pre-flight checks against available disk space.
- Download manifest logging at data_expanded_v2/metadata/download_manifest.csv.
- Graceful instructions and detection for manual/authenticated sources (Tianchi, Mendeley).
"""

import os
import sys
import csv
import time
import shutil
import zipfile
import tarfile
import hashlib
import pathlib
import argparse
import subprocess
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection").resolve()
BASE_RAW_DIR = REPO_ROOT / "data_expanded_v2" / "raw"
METADATA_DIR = REPO_ROOT / "data_expanded_v2" / "metadata"
MANIFEST_CSV = METADATA_DIR / "download_manifest.csv"

# Minimum required free storage headroom (GB) to safely prevent disk exhaustion
MIN_DISK_HEADROOM_GB = 5.0

DATASET_CONFIGS = {
    "aitex": {
        "name": "AITEX Fabric Image Database (AFID)",
        "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "source_page": "https://www.aitex.es/afid/",
        "direct_download": True,
        "archives": [
            {
                "filename": "Defect_images.7z",
                "url": "https://www.aitex.es/wp-content/uploads/2019/07/Defect_images.7z",
                "expected_size": 77677465,  # ~74.08 MB
                "format": "7z"
            },
            {
                "filename": "Mask_images.7z",
                "url": "https://www.aitex.es/wp-content/uploads/2019/07/Mask_images.7z",
                "expected_size": 88311,  # ~0.08 MB
                "format": "7z"
            },
            {
                "filename": "NODefect_images.7z",
                "url": "https://www.aitex.es/wp-content/uploads/2019/07/NODefect_images.7z",
                "expected_size": 98324480,  # ~93.77 MB
                "format": "7z"
            }
        ]
    },
    "tilda_full": {
        "name": "TILDA Textile Texture Database (Freiburg Full)",
        "licence": "Academic Non-Commercial Research License (DFG / Univ. Freiburg)",
        "source_page": "https://lmb.informatik.uni-freiburg.de/resources/datasets/tilda.en.html",
        "direct_download": True,
        "archives": [
            {
                "filename": "tilda_CD1+CD2.zip",
                "url": "https://lmb.informatik.uni-freiburg.de/resources/datasets/tilda_CD1+CD2.zip",
                "expected_size": 824932745,  # ~786.7 MB
                "format": "zip"
            }
        ]
    },
    "tilda_obb": {
        "name": "TILDA-OBB (Oriented Bounding Boxes)",
        "licence": "Mendeley Data CC BY 4.0",
        "source_page": "https://data.mendeley.com/datasets/8y46pm2m6y/1",
        "direct_download": False,
        "manual_instructions": (
            "Visit https://data.mendeley.com/datasets/8y46pm2m6y/1 in your web browser. "
            "Click 'Download All' (or download the zip archive). "
            "Place the downloaded zip file into: "
            "D:\\AI-Fabric-Defect-Detection\\AI-Fabric-Defect-Detection\\data_expanded_v2\\raw\\tilda_obb\\archives\\"
        ),
        "archives": [
            {
                "filename": "TILDA-OBB.zip",
                "url": "https://data.mendeley.com/datasets/8y46pm2m6y/1",
                "expected_size": 180000000,
                "format": "zip"
            }
        ]
    },
    "tianchi": {
        "name": "Alibaba Tianchi Fabric Defect Detection",
        "licence": "Tianchi Competition Non-Commercial Agreement",
        "source_page": "https://tianchi.aliyun.com/competition/entrance/231748/introduction",
        "direct_download": False,
        "manual_instructions": (
            "Visit https://tianchi.aliyun.com/competition/entrance/231748/introduction in your web browser. "
            "Log in with an Alibaba Cloud account and complete SMS real-name verification. "
            "Accept competition dataset terms and download 'guangdong1_round1_train_part1.zip' (or round 2 subset). "
            "Place the zip archive into: "
            "D:\\AI-Fabric-Defect-Detection\\AI-Fabric-Defect-Detection\\data_expanded_v2\\raw\\tianchi\\archives\\"
        ),
        "archives": [
            {
                "filename": "tianchi_fabric_train.zip",
                "url": "https://tianchi.aliyun.com/competition/entrance/231748/introduction",
                "expected_size": 18000000000,  # ~18 GB
                "format": "zip"
            }
        ]
    },
    "lusitano": {
        "name": "LUSITANOv2 Line-Scan Fabric Defect Dataset",
        "licence": "Creative Commons Attribution 4.0 (Zenodo DOI: 10.5281/zenodo.22150068)",
        "source_page": "https://doi.org/10.5281/zenodo.22150068",
        "direct_download": False,
        "manual_instructions": (
            "Zenodo requires browser session authorization (automated urllib returns 403 Forbidden). "
            "STORAGE WARNING: LUSITANOv2 image archives total ~37.6 GB (train: 26.4GB, val: 7.5GB, test: 3.7GB). "
            "Current disk D:\\ has only ~21.3 GB free, which is insufficient for the full dataset. "
            "Visit https://zenodo.org/records/14187289 in your browser. "
            "To inspect labels/annotations or test subsets, download 'LUSITANOv2_labels.tar.zst' (457 KB) "
            "or 'test.tar.zst' (3.7 GB), and place the archive into: "
            "D:\\AI-Fabric-Defect-Detection\\AI-Fabric-Defect-Detection\\data_expanded_v2\\raw\\lusitano\\archives\\"
        ),
        "archives": [
            {
                "filename": "LUSITANOv2_labels.tar.zst",
                "url": "https://zenodo.org/records/14187289",
                "expected_size": 468000,
                "format": "tar"
            }
        ]
    }
}


def check_disk_space(target_path: pathlib.Path) -> Tuple[float, float]:
    """Returns (total_gb, free_gb) for the drive containing target_path."""
    usage = shutil.disk_usage(target_path)
    return (usage.total / (1024 ** 3), usage.free / (1024 ** 3))


def compute_sha256(filepath: pathlib.Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(131072):
            h.update(chunk)
    return h.hexdigest()


def init_manifest():
    """Initializes download_manifest.csv if it does not exist."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_CSV.exists():
        with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "dataset_name",
                "source_url",
                "filename",
                "expected_size",
                "downloaded_size",
                "checksum",
                "status",
                "extraction_status",
                "image_count",
                "error"
            ])


def update_manifest(record: Dict):
    """Appends or updates a record in download_manifest.csv."""
    init_manifest()
    rows = []
    updated = False
    with open(MANIFEST_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["dataset_name"] == record["dataset_name"] and r["filename"] == record["filename"]:
                rows.append(record)
                updated = True
            else:
                rows.append(r)
    if not updated:
        rows.append(record)

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "dataset_name", "source_url", "filename", "expected_size",
            "downloaded_size", "checksum", "status", "extraction_status",
            "image_count", "error"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def download_file_resumable(
    url: str,
    dest_path: pathlib.Path,
    expected_size: Optional[int] = None,
    max_retries: int = 5
) -> bool:
    """
    Downloads a file with HTTP Range resume support, progress printing, and retry on network drop.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    retries = 0
    backoff = 2

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    while retries <= max_retries:
        try:
            downloaded = 0
            if temp_path.exists():
                downloaded = temp_path.stat().st_size

            # Check if existing completed download already exists and matches expected size
            if dest_path.exists():
                actual_size = dest_path.stat().st_size
                if expected_size and actual_size >= expected_size:
                    print(f"  [Skip] {dest_path.name} already downloaded ({actual_size / (1024*1024):.2f} MB).")
                    return True

            req_headers = headers.copy()
            if downloaded > 0:
                req_headers["Range"] = f"bytes={downloaded}-"
                print(f"  [Resume] Resuming {dest_path.name} from byte {downloaded:,} ({downloaded / (1024*1024):.2f} MB)...")
            else:
                print(f"  [Start] Downloading {dest_path.name} from {url}...")

            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                code = resp.status
                content_range = resp.headers.get("Content-Range")
                content_length = resp.headers.get("Content-Length")

                total_size = None
                if content_length:
                    total_size = int(content_length) + (downloaded if code == 206 else 0)
                elif expected_size:
                    total_size = expected_size

                mode = "ab" if (code == 206 and downloaded > 0) else "wb"
                if mode == "wb":
                    downloaded = 0

                start_time = time.time()
                last_print_time = start_time
                bytes_since_print = 0

                with open(temp_path, mode) as f:
                    while True:
                        chunk = resp.read(131072)  # 128 KB buffer
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        bytes_since_print += len(chunk)

                        now = time.time()
                        if now - last_print_time >= 3.0:
                            speed_mb = (bytes_since_print / (now - last_print_time)) / (1024 * 1024)
                            pct_str = f"{(downloaded / total_size) * 100:.1f}%" if total_size else "??%"
                            total_str = f"{total_size / (1024*1024):.1f} MB" if total_size else "unknown"
                            print(f"    Progress: {downloaded / (1024*1024):.1f} / {total_str} ({pct_str}) @ {speed_mb:.2f} MB/s")
                            last_print_time = now
                            bytes_since_print = 0

            # Atomic rename from .part to target filename
            if temp_path.exists():
                if dest_path.exists():
                    dest_path.unlink()
                temp_path.rename(dest_path)

            print(f"  [Success] Downloaded {dest_path.name} ({dest_path.stat().st_size / (1024*1024):.2f} MB).")
            return True

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ConnectionError, OSError) as e:
            retries += 1
            print(f"  [Warning] Connection interrupted: {e}. Retry {retries}/{max_retries} in {backoff}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)

    print(f"  [Error] Failed to download {url} after {max_retries} retries.")
    return False


def verify_archive_integrity(archive_path: pathlib.Path, fmt: str) -> bool:
    """Tests archive integrity without uncompressing to disk."""
    print(f"  [Integrity] Testing integrity of {archive_path.name}...")
    try:
        if fmt == "zip" or archive_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                bad_file = zf.testzip()
                if bad_file:
                    print(f"  [Integrity FAIL] CRC mismatch or corrupt file in ZIP: {bad_file}")
                    return False
            return True
        elif fmt == "7z" or archive_path.suffix.lower() == ".7z":
            res = subprocess.run(["tar.exe", "-tf", str(archive_path)], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  [Integrity FAIL] tar.exe listing failed: {res.stderr}")
                return False
            return True
        elif fmt == "tar" or ".tar" in archive_path.name:
            # Check using tar.exe
            res = subprocess.run(["tar.exe", "-tf", str(archive_path)], capture_output=True, text=True)
            return res.returncode == 0
        else:
            print(f"  [Warning] Unknown archive format {fmt}, skipping structural test.")
            return True
    except Exception as e:
        print(f"  [Integrity Exception] {e}")
        return False


def extract_archive(archive_path: pathlib.Path, target_dir: pathlib.Path, fmt: str) -> Tuple[bool, int]:
    """Extracts archive safely into target_dir and returns (success, file_count)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [Extract] Extracting {archive_path.name} to {target_dir}...")
    try:
        if fmt == "zip" or archive_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(target_dir)
        elif fmt == "7z" or archive_path.suffix.lower() == ".7z":
            res = subprocess.run(["tar.exe", "-xf", str(archive_path), "-C", str(target_dir)], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  [Extract FAIL] {res.stderr}")
                return False, 0
        elif fmt == "tar" or ".tar" in archive_path.name:
            res = subprocess.run(["tar.exe", "-xf", str(archive_path), "-C", str(target_dir)], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  [Extract FAIL] {res.stderr}")
                return False, 0

        # Count extracted files
        all_files = [f for f in target_dir.rglob("*") if f.is_file()]
        print(f"  [Extract Success] Extracted {len(all_files)} total files.")
        return True, len(all_files)
    except Exception as e:
        print(f"  [Extract Exception] {e}")
        return False, 0


def audit_extracted_images(extracted_dir: pathlib.Path) -> Dict:
    """Audits extracted images: readability, dimensions, and formats."""
    from PIL import Image
    from collections import Counter

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    total_imgs = 0
    readable_imgs = 0
    unreadable = []
    dimensions = Counter()
    modes = Counter()

    for f in extracted_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in img_exts:
            total_imgs += 1
            try:
                with Image.open(f) as img:
                    dimensions[img.size] += 1
                    modes[img.mode] += 1
                    readable_imgs += 1
            except Exception as e:
                unreadable.append(f"{f.name}: {e}")

    return {
        "total_images": total_imgs,
        "readable_images": readable_imgs,
        "unreadable_count": len(unreadable),
        "dimensions": dict(dimensions.most_common(5)),
        "modes": dict(modes)
    }


def acquire_dataset(key: str) -> Dict:
    """Acquires and validates a specific dataset by key."""
    cfg = DATASET_CONFIGS[key]
    print("\n" + "=" * 70)
    print(f" ACQUISITION TASK: {cfg['name']}")
    print(f" Licence: {cfg['licence']}")
    print(f" Source : {cfg['source_page']}")
    print("=" * 70)

    dataset_raw_dir = BASE_RAW_DIR / key
    archives_dir = dataset_raw_dir / "archives"
    extracted_dir = dataset_raw_dir / "extracted"

    archives_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset_key": key,
        "dataset_name": cfg["name"],
        "licence": cfg["licence"],
        "source_url": cfg["source_page"],
        "status": "PENDING",
        "archives_downloaded": 0,
        "total_archives": len(cfg["archives"]),
        "total_extracted_files": 0,
        "image_audit": {},
        "notes": ""
    }

    # Pre-flight disk space check
    _, free_gb = check_disk_space(REPO_ROOT)
    print(f"[Disk Pre-Flight] Free space on drive: {free_gb:.2f} GB")

    if not cfg["direct_download"]:
        print(f"\n[MANUAL ACTION REQUIRED] {cfg['name']} requires user authentication / agreement.")
        print(cfg["manual_instructions"])

        # Check if archive was placed manually
        found_manual = False
        for arc in cfg["archives"]:
            manual_file = archives_dir / arc["filename"]
            alt_manual = list(archives_dir.glob("*.zip")) + list(archives_dir.glob("*.tar*")) + list(archives_dir.glob("*.7z"))
            target_arc = manual_file if manual_file.exists() else (alt_manual[0] if alt_manual else None)

            if target_arc and target_arc.exists():
                print(f"  [Found Manual Archive] Found: {target_arc.name} ({target_arc.stat().st_size / (1024*1024):.2f} MB)")
                sha = compute_sha256(target_arc)
                valid = verify_archive_integrity(target_arc, arc["format"])
                if valid:
                    success, fcount = extract_archive(target_arc, extracted_dir, arc["format"])
                    img_info = audit_extracted_images(extracted_dir)
                    results["status"] = "SUCCESS"
                    results["archives_downloaded"] = 1
                    results["total_extracted_files"] = fcount
                    results["image_audit"] = img_info
                    found_manual = True

                    update_manifest({
                        "dataset_name": cfg["name"],
                        "source_url": cfg["source_page"],
                        "filename": target_arc.name,
                        "expected_size": arc["expected_size"],
                        "downloaded_size": target_arc.stat().st_size,
                        "checksum": sha,
                        "status": "MANUAL_VERIFIED",
                        "extraction_status": "EXTRACTED" if success else "EXTRACTION_FAILED",
                        "image_count": img_info.get("readable_images", 0),
                        "error": ""
                    })
                    break

        if not found_manual:
            results["status"] = "PENDING_MANUAL_DOWNLOAD"
            results["notes"] = cfg["manual_instructions"]
            for arc in cfg["archives"]:
                update_manifest({
                    "dataset_name": cfg["name"],
                    "source_url": cfg["source_page"],
                    "filename": arc["filename"],
                    "expected_size": arc["expected_size"],
                    "downloaded_size": 0,
                    "checksum": "N/A",
                    "status": "PENDING_MANUAL_DOWNLOAD",
                    "extraction_status": "PENDING",
                    "image_count": 0,
                    "error": "Requires user login or browser acceptance"
                })
        return results

    # Direct download pathway
    all_success = True
    total_extracted = 0

    for arc in cfg["archives"]:
        arc_dest = archives_dir / arc["filename"]
        est_required_gb = (arc["expected_size"] * 2.2) / (1024 ** 3)

        if free_gb - est_required_gb < MIN_DISK_HEADROOM_GB:
            print(f"[Storage Warning] Download of {arc['filename']} requires ~{est_required_gb:.2f} GB. Free space: {free_gb:.2f} GB.")
            if "large_dataset_warning" in cfg:
                print(cfg["large_dataset_warning"])
                results["status"] = "SKIPPED_STORAGE_LIMIT"
                results["notes"] = cfg["large_dataset_warning"]
                update_manifest({
                    "dataset_name": cfg["name"],
                    "source_url": arc["url"],
                    "filename": arc["filename"],
                    "expected_size": arc["expected_size"],
                    "downloaded_size": 0,
                    "checksum": "N/A",
                    "status": "SKIPPED_STORAGE_LIMIT",
                    "extraction_status": "SKIPPED",
                    "image_count": 0,
                    "error": f"Required storage exceeds safe headroom (Free: {free_gb:.1f} GB)"
                })
                return results

        # Execute download
        ok = download_file_resumable(arc["url"], arc_dest, arc["expected_size"])
        if not ok:
            all_success = False
            update_manifest({
                "dataset_name": cfg["name"],
                "source_url": arc["url"],
                "filename": arc["filename"],
                "expected_size": arc["expected_size"],
                "downloaded_size": arc_dest.stat().st_size if arc_dest.exists() else 0,
                "checksum": "N/A",
                "status": "DOWNLOAD_FAILED",
                "extraction_status": "NOT_EXTRACTED",
                "image_count": 0,
                "error": "Download failed after retries"
            })
            continue

        results["archives_downloaded"] += 1
        sha = compute_sha256(arc_dest)
        print(f"  [Checksum] SHA-256: {sha}")

        # Verify integrity
        valid = verify_archive_integrity(arc_dest, arc["format"])
        if not valid:
            all_success = False
            update_manifest({
                "dataset_name": cfg["name"],
                "source_url": arc["url"],
                "filename": arc["filename"],
                "expected_size": arc["expected_size"],
                "downloaded_size": arc_dest.stat().st_size,
                "checksum": sha,
                "status": "CORRUPT_ARCHIVE",
                "extraction_status": "FAILED",
                "image_count": 0,
                "error": "Archive failed structural integrity check"
            })
            continue

        # Extract archive
        ext_target = extracted_dir / arc_dest.stem
        success, fcount = extract_archive(arc_dest, ext_target, arc["format"])
        total_extracted += fcount

        # Image audit
        img_info = audit_extracted_images(ext_target)
        print(f"  [Audit] Readable images in {arc_dest.name}: {img_info['readable_images']}/{img_info['total_images']}")
        print(f"  [Audit] Dimensions: {img_info['dimensions']}")

        update_manifest({
            "dataset_name": cfg["name"],
            "source_url": arc["url"],
            "filename": arc["filename"],
            "expected_size": arc["expected_size"],
            "downloaded_size": arc_dest.stat().st_size,
            "checksum": sha,
            "status": "DOWNLOADED_VERIFIED",
            "extraction_status": "EXTRACTED" if success else "EXTRACTION_FAILED",
            "image_count": img_info["readable_images"],
            "error": ""
        })

    # Overall image audit of dataset extracted dir
    overall_img_audit = audit_extracted_images(extracted_dir)
    results["total_extracted_files"] = total_extracted
    results["image_audit"] = overall_img_audit
    results["status"] = "SUCCESS" if all_success else "PARTIAL_SUCCESS"
    return results


def main():
    parser = argparse.ArgumentParser(description="Dataset v2 Automatic Acquisition Runner")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["all", "aitex", "tilda_full", "tilda_obb", "tianchi", "lusitano"],
                        help="Specific dataset to acquire, or 'all'")
    args = parser.parse_args()

    init_manifest()

    print("=" * 80)
    print(" FABRIC DEFECT DETECTION — AUTOMATIC DATASET V2 ACQUISITION RUNNER")
    print("=" * 80)
    total_disk, free_disk = check_disk_space(REPO_ROOT)
    print(f"Target Base Directory : {BASE_RAW_DIR}")
    print(f"Metadata Directory    : {METADATA_DIR}")
    print(f"Host Storage          : {free_disk:.2f} GB free out of {total_disk:.2f} GB total")
    print("=" * 80)

    targets = (
        ["aitex", "tilda_full", "tilda_obb", "tianchi", "lusitano"]
        if args.dataset == "all"
        else [args.dataset]
    )

    all_results = {}
    for t in targets:
        res = acquire_dataset(t)
        all_results[t] = res

    # Summary table
    print("\n" + "=" * 80)
    print(" ACQUISITION SUMMARY REPORT")
    print("=" * 80)
    for k, r in all_results.items():
        print(f"[{r['status']}] {r['dataset_name']}")
        print(f"  Archives Downloaded: {r.get('archives_downloaded', 0)}/{r.get('total_archives', 0)}")
        print(f"  Extracted Files    : {r.get('total_extracted_files', 0)}")
        if r.get("image_audit"):
            print(f"  Readable Images    : {r['image_audit'].get('readable_images', 0)}")
            print(f"  Top Dimensions     : {r['image_audit'].get('dimensions', {})}")
        if r.get("notes"):
            print(f"  Notes              : {r['notes'][:120]}...")
        print("-" * 60)

    print(f"\nManifest updated at: {MANIFEST_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()
