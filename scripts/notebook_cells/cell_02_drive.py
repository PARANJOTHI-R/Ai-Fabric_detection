# Cell 2: Google Drive Mounting and Persistent Directory Architecture
import os
import sys
from pathlib import Path

print("=" * 70)
print("GOOGLE DRIVE MOUNTING & PERSISTENT PATH CONFIGURATION")
print("=" * 70)

# Mount Google Drive if running in Google Colab environment
IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/fabric_defect_detection_v2")
    LOCAL_WORKSPACE = Path("/content/fabric_defect_detection")
else:
    # Standalone / offline test environment fallback
    DRIVE_ROOT = Path("./drive_fabric_defect_detection_v2").resolve()
    LOCAL_WORKSPACE = Path("./local_fabric_defect_detection").resolve()

# Drive Persistence Paths
DRIVE_CHECKPOINTS_YOLO = DRIVE_ROOT / "checkpoints" / "yolo"
DRIVE_CHECKPOINTS_CLS = DRIVE_ROOT / "checkpoints" / "classifier"
DRIVE_RESULTS = DRIVE_ROOT / "results"
DRIVE_EXPORT = DRIVE_RESULTS / "final_model_package"

# Create all persistent Drive directories
DRIVE_CHECKPOINTS_YOLO.mkdir(parents=True, exist_ok=True)
DRIVE_CHECKPOINTS_CLS.mkdir(parents=True, exist_ok=True)
DRIVE_RESULTS.mkdir(parents=True, exist_ok=True)
DRIVE_EXPORT.mkdir(parents=True, exist_ok=True)
LOCAL_WORKSPACE.mkdir(parents=True, exist_ok=True)

print(f"Google Drive Project Root: {DRIVE_ROOT}")
print(f"YOLO Checkpoint Store:     {DRIVE_CHECKPOINTS_YOLO}")
print(f"Classifier Checkpoint Store:{DRIVE_CHECKPOINTS_CLS}")
print(f"Evaluation & Export Store: {DRIVE_EXPORT}")
print(f"Fast Local NVMe Scratch:   {LOCAL_WORKSPACE}")

