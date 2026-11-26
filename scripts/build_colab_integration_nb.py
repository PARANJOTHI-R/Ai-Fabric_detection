import json
import ast

c1 = """# Cell 1: Environment Setup & Missing Dependency Installation
import sys
import subprocess

print("Checking and installing missing production backend dependencies...")
required_packages = ["ultralytics", "fastapi", "uvicorn", "python-multipart"]
for pkg in required_packages:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        print(f"Installing missing package: {pkg}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("All required dependencies are installed and available.")"""

c2 = """# Cell 2: Mount Drive & Extract backend.zip
import os
import sys
import zipfile
from pathlib import Path

# Mount Google Drive if running in Google Colab and not already mounted
try:
    from google.colab import drive
    if not os.path.exists("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass

DRIVE_DIR = Path("/content/drive/MyDrive")
BACKEND_ZIP_CANDIDATES = [
    Path("/content/backend.zip"),
    DRIVE_DIR / "backend.zip",
    DRIVE_DIR / "fabric_defect_detection_v2" / "backend.zip",
    DRIVE_DIR / "AI-Fabric-Defect-Detection" / "backend.zip"
]

backend_zip_path = None
for candidate in BACKEND_ZIP_CANDIDATES:
    if candidate.exists():
        backend_zip_path = candidate
        break

if backend_zip_path is None:
    raise FileNotFoundError(
        "backend.zip not found! Searched: " + str([str(c) for c in BACKEND_ZIP_CANDIDATES]) +
        ". Please upload backend.zip to Colab (/content/) or place it in Google Drive."
    )

print(f"Found backend.zip at: {backend_zip_path} ({backend_zip_path.stat().st_size / (1024*1024):.2f} MB)")

EXTRACT_DIR = Path("/content/production_backend")
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(backend_zip_path, "r") as zf:
    zf.extractall(EXTRACT_DIR)

print(f"Extracted backend package to: {EXTRACT_DIR}")

# Prepend EXTRACT_DIR to sys.path so 'import backend...' works seamlessly
extract_str = str(EXTRACT_DIR)
if extract_str not in sys.path:
    sys.path.insert(0, extract_str)
print("sys.path successfully updated with production backend.")"""

c3 = """# Cell 3: SHA-256 Checksum & State-Dict Deep Comparison for Classifier Checkpoints
import os
import hashlib
from pathlib import Path
import torch

def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

zip_clf_path = Path("/content/production_backend/backend/models/fabric_classifier_best.pth")
drive_clf_path = Path("/content/drive/MyDrive/fabric_defect_detection_v2/checkpoints/classifier/fabric_classifier_best.pth")

print("=" * 70)
print("TASK 4 & 5: CLASSIFIER CHECKPOINT AUDIT & VERIFICATION")
print("=" * 70)
print(f"Checkpoint A (backend.zip): {zip_clf_path}")
print(f"Checkpoint B (Drive V2):    {drive_clf_path}")

if not zip_clf_path.exists():
    raise FileNotFoundError(f"Missing checkpoint in backend.zip: {zip_clf_path}")

sha_a = compute_sha256(zip_clf_path)
print(f"\\n[SHA-256] backend.zip checkpoint: {sha_a}")

if drive_clf_path.exists():
    sha_b = compute_sha256(drive_clf_path)
    print(f"[SHA-256] Drive V2 checkpoint:    {sha_b}")
    print(f"[Checksum Match]: {sha_a == sha_b}")

    # Load both checkpoints for deep tensor & state-dict comparison
    ckpt_a = torch.load(zip_clf_path, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(drive_clf_path, map_location="cpu", weights_only=False)

    print("\\n--- Metadata Audit ---")
    print("  Architecture A:", ckpt_a.get("architecture"), "| B:", ckpt_b.get("architecture"))
    print("  Epoch A:       ", ckpt_a.get("epoch"), "| B:", ckpt_b.get("epoch"))
    print("  Val Acc A:     ", ckpt_a.get("val_acc"), "| B:", ckpt_b.get("val_acc"))
    print("  Val F1 A:      ", ckpt_a.get("val_f1"), "| B:", ckpt_b.get("val_f1"))
    print("  Classes A:     ", ckpt_a.get("classes"))
    print("  Classes B:     ", ckpt_b.get("classes"))

    state_a = ckpt_a.get("model_state_dict", {})
    state_b = ckpt_b.get("model_state_dict", {})
    keys_a = set(state_a.keys())
    keys_b = set(state_b.keys())

    assert keys_a == keys_b, f"Mismatch in parameter keys: missing={keys_a ^ keys_b}"
    print(f"\\nVerified 100% parameter key alignment across all {len(keys_a)} tensors.")

    max_diff = 0.0
    for k in keys_a:
        t_a = state_a[k].float()
        t_b = state_b[k].float()
        diff = torch.max(torch.abs(t_a - t_b)).item()
        if diff > max_diff:
            max_diff = diff

    print(f"Max absolute weight difference across all parameters: {max_diff:.8e}")
    if max_diff < 1e-6:
        print("[VERDICT] Checkpoint state dicts are 100% numerically identical!")
    else:
        print(f"[NOTICE] Weight difference observed (max delta: {max_diff})")
else:
    print(f"\\n[NOTICE] Drive checkpoint not found at {drive_clf_path}. Checkpoint A in backend.zip will be used directly.")"""

c4 = """# Cell 4: ModelService & ClassifierService Initialization & Priority Check
import os
import sys

print("=" * 70)
print("TASK 6: IMPORT PRODUCTION MODULES & VERIFY MODEL SELECTION")
print("=" * 70)

from backend.config import InspectionConfig
from backend.model_service import ModelService
from backend.classifier_service import ClassifierService
from backend.decision_engine import evaluate_hybrid_decision
from backend.preprocessing import preprocess_image
from backend.image_quality import assess_image_quality
from backend.schemas import Detection, BoundingBox, ClassificationResult

# Initialize ModelService
ms = ModelService()
print(f"ModelService Loaded Path: {ms.model_path}")
selected_model_name = os.path.basename(ms.model_path)
print(f"Selected Model Filename: {selected_model_name}")

# Strict Assertion: Must select yolov8s_detector_v1_best.pt and NEVER a rejected V2 checkpoint
assert selected_model_name == "yolov8s_detector_v1_best.pt", (
    f"ERROR: Expected yolov8s_detector_v1_best.pt to be selected, but got {selected_model_name}!"
)
print("[VERIFIED] Priority 1 selected: yolov8s_detector_v1_best.pt (Rejected V2 detector avoided).")

# Initialize ClassifierService
cs = ClassifierService()
print(f"ClassifierService Loaded: {cs.is_loaded}")
print(f"Classifier Classes: {cs.classes}")
assert cs.is_loaded, "ERROR: ClassifierService failed to load weights!"
print("[VERIFIED] ClassifierService initialized successfully.")

# Perform warmup passes
ms.warmup()
cs.warmup()
print("Production warmup passes complete.")"""

c5 = """# Cell 5: Minimal Real Production Inference Test
import cv2
import numpy as np

print("=" * 70)
print("TASK 7: REAL PRODUCTION INFERENCE PIPELINE VERIFICATION")
print("=" * 70)

# Create realistic test fabric frame (or replace with disk image if available)
test_frame_bgr = np.full((512, 512, 3), 160, dtype=np.uint8)
cv2.circle(test_frame_bgr, (256, 256), 20, (30, 30, 30), -1)

# Quality pre-assessment
iq = assess_image_quality(test_frame_bgr)
print(f"Frame Quality: Mean Brightness={iq.mean_brightness:.1f}, Variance={iq.variance:.1f}, Sharpness={iq.sharpness:.1f}, Is_Standby={iq.is_standby}")

# Step A: YOLO Spatial Detection
yolo_raw = ms.predict(test_frame_bgr)
yolo_dets = [
    Detection(
        source="yolo",
        class_name=d["class_name"],
        confidence=d["confidence"],
        bbox=BoundingBox(**d["bbox"])
    )
    for d in yolo_raw
]
print(f"YOLO Detections: {len(yolo_dets)} bounding boxes found.")

# Step B: MobileNetV3-Small Whole-Image Classification
clf_raw = cs.predict(test_frame_bgr)
clf_res = ClassificationResult(**clf_raw) if clf_raw else None
print(f"Classifier Prediction: {clf_res.class_name} (Conf: {clf_res.confidence:.4f}, Defective: {clf_res.is_defective})")

# Step C: Production Decision Engine Arbitration
decision = evaluate_hybrid_decision(
    yolo_detections=yolo_dets,
    clf_result=clf_res,
    is_standby=iq.is_standby,
    warning=iq.warning,
    config=InspectionConfig,
    image=test_frame_bgr
)

print("\\n" + "=" * 60)
print("HYBRID ARBITRATION RESULT:")
print(f"  Quality Status:           {decision.quality_status}")
print(f"  Primary Defect:           {decision.primary_defect}")
print(f"  Arbitrated Confidence:    {decision.confidence}")
print(f"  Detection Source:         {decision.detection_source}")
print(f"  Total Defect Probability: {decision.total_defect_probability}")
print(f"  Status Code:              {decision.status_code}")
print("=" * 60)
print("[SUCCESS] Minimal production backend integration test completed successfully!")"""

cells = [c1, c2, c3, c4, c5]
for idx, cell_code in enumerate(cells, 1):
    ast.parse(cell_code)
    print(f"Cell {idx} AST validated successfully!")

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"name": "Backend_Colab_Integration_Test.ipynb", "provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Fabric Defect Detection — Production Backend Minimal Colab Integration Test\n",
                "\n",
                "This notebook verifies real production backend execution in Google Colab using `backend.zip` (30.69 MB) without transferring the 18 GB project directory.\n",
                "\n",
                "### Workflow:\n",
                "1. Install missing runtime dependencies\n",
                "2. Extract `backend.zip` and configure `sys.path`\n",
                "3. Compare classifier SHA-256 and state-dict compatibility\n",
                "4. Initialize `ModelService` and `ClassifierService` (verify detector priority selection)\n",
                "5. Execute minimal real hybrid inference through the production arbitration engine\n"
            ]
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c1]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c2]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c3]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c4]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c5]}
    ]
}

with open("Backend_Colab_Integration_Test.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("Generated Backend_Colab_Integration_Test.ipynb successfully.")

