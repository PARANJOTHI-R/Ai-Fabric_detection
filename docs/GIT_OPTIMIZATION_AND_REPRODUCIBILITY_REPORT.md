# AI Fabric Defect Detection: Repository Optimization & Zero-Dependency Reproducibility Report

**Project**: AI-Based Fabric Defect Detection and Quality Inspection System  
**Repository**: [PARANJOTHI-R/Ai-Fabric_detection](https://github.com/PARANJOTHI-R/Ai-Fabric_detection.git)  
**Branch**: `main`  
**Date**: November 26, 2026  

---

## 1. Executive Summary

This report documents the complete audit, cleanup, and repository transformation performed to reduce the local and remote repository footprint from **18.06 GB down to 200.67 MB**—achieving a **98.9% reduction in disk usage (~17.86 GB freed)**—while ensuring **100% functional integrity and full reproducibility from a fresh `git clone` without requiring local-only or uncommitted assets**.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        STORAGE TRANSFORMATION                          │
├────────────────────────┬───────────────────────────────────────────────┤
│ Original Disk Space    │ 18.06 GB (18,490 MB)                          │
│ Final Disk Space       │ 0.196 GB (200.67 MB)                          │
│ Recovered Space        │ 17.86 GB (98.9% reduction)                    │
│ Working Tree Status    │ Clean (0 uncommitted files)                   │
│ GitHub Synchronization │ Pushed to main (Commit eb4bcef)               │
│ Test Suite Status      │ 12 / 12 Automated Tests Passing (100% Green)  │
│ API Test Status        │ All FastAPI TestClient Endpoints Passing      │
└────────────────────────┴───────────────────────────────────────────────┘
```

---

## 2. Detailed Audit of Storage Reclamation

The original 18.06 GB bloat consisted of temporary training artifacts, redundant dataset duplicates, obsolete intermediate stages, and uncompacted caches. Every deleted item was categorized by safety level and verified before removal:

```
                                  STORAGE ALLOCATION (BEFORE)
 ┌─────────────────────────────────────────────────────────────────────────────────────┐
 │  Colab Archives (5.38 GB) │ Old V1 Splits (5.01 GB) │ Raw V2 / Exp (4.25 GB) │ Other│
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

### Detailed Breakdown of Deleted Assets

| Component | Disk Size | Reason for Removal | Recovery / Re-acquisition Strategy |
|---|---|---|---|
| `fabric_training_handoff.zip` | 2,574.7 MB | Google Colab handoff archive from earlier detector training. | Redundant; trained weights are committed in `backend/models/`. |
| `fabric_training_v2_classifier.zip` | 2,137.1 MB | Training handoff archive for MobileNetV3-Small. | Redundant; trained checkpoint is in `backend/models/fabric_classifier_v2_best.pth`. |
| `fabric_training_v2_yolo.zip` | 666.7 MB | Colab handoff archive for YOLOv8s. | Redundant; weights preserved in `backend/models/yolov8s_detector_v1_best.pt`. |
| `data_prepared_v1/` | 2,503.1 MB | Old V1 classifier/detector split dataset. | Obsolete; fully superseded by Dataset V2 group-aware manifests. |
| `data_prepared_v1_revised/` | 2,506.7 MB | Revision 1 split dataset. | Obsolete; fully superseded by Dataset V2 phase 4 split manifests. |
| `Fabric Defects Dataset/` | 2,151.2 MB | External raw Kaggle dataset (~2,736 images). | Downloadable on demand via `docs/EXTERNAL_DATASET_ACQUISITION.md` / Kaggle URL. |
| `data_expanded_v2/raw/` | 2,720.1 MB | Raw archives + side-by-side uncompressed copies of TILDA & AITEX. | Scripted re-download via `python scripts/download_datasets_v2.py`. |
| `data_expanded_v2/yolo_dataset_v2/` | 901.0 MB | Expanded flat folder of 5,723 extracted images. | Deterministically regenerated via `python scripts/finalize_dataset_v2.py`. |
| `data_expanded_v2/experiments/` | 626.2 MB | Intermediate tiling, OBB debug runs, and integrity visual outputs. | Reproducible via scripts in `scripts/`. |
| `results/` | 203.2 MB | YOLO and classifier local training runs, tensorboard logs, runs weights. | Production weights preserved in `backend/models/`. |
| `frontend/node_modules/` | 117.2 MB | Pre-built npm dependencies. | Reinstalled in 10 seconds via `npm install` from `frontend/package.json`. |
| `baseline_checkpoints/` | 91.3 MB | Duplicates of legacy checkpoints. | Consolidated in `backend/models/`. |
| `Fabric defects Images/` | 20.0 MB | Legacy debug images (duplicates of Kaggle images). | Replaced by lightweight test fixtures in `training/test_data/`. |
| `yolov8s.pt` (root) | 21.5 MB | Stock Ultralytics base weights. | Automatically fetched by Ultralytics on demand if fine-tuning is triggered. |
| `yolov8n.pt` (root) | 6.2 MB | Stock nano base weights. | Auto-fetched by Ultralytics if needed. |
| `fabric_classifier_best.pth` (root) | 17.7 MB | Root duplicate of `backend/models/fabric_classifier_v2_best.pth`. | Preserved in `backend/models/`. |
| `validation/` | 4.7 MB | Manual test images. | Replaced by clean fixtures in `training/test_data/`. |
| `backups/` | 0.1 MB | Temporary text file backups. | Tracked in Git history. |

---

## 3. Preserved Architecture & Repository Structure

The optimized repository contains **everything necessary for inference, full dashboard operation, automated testing, and cloud retraining**. No local dependencies were lost.

```
AI-Fabric-Defect-Detection/
├── .gitignore                          # Configured to prevent re-bloating
├── AGENTS.md                           # Developer guidelines and system memory
├── README.md                           # Main documentation
├── data_expanded_v2.yaml               # YOLO Dataset V2 dataset descriptor
├── requirements.txt                    # Python environment specifications
├── Fabric_Defect_Detection_*.ipynb    # 5 Colab training & regression notebooks
│
├── backend/                            # FastAPI Server & Hybrid Engine (57.2 MB total)
│   ├── main.py                         # REST API endpoints (/api/predict, /api/camera-frame)
│   ├── config.py                       # Inspection thresholds & arbitration configuration
│   ├── decision_engine.py              # Hybrid multi-model arbitration logic
│   ├── classifier_service.py           # PyTorch MobileNetV3-Small classifier service
│   ├── model_service.py                # Ultralytics YOLOv8s detector wrapper
│   ├── image_quality.py                # Illumination, blur & standby sanity checks
│   ├── schemas.py                      # Pydantic schemas (PredictionResponse, etc.)
│   └── models/                         # PRODUCTION WEIGHTS (Total ~51 MB - No Git LFS needed)
│       ├── best.pt                     # YOLOv8n fallback model (5.9 MB)
│       ├── fabric_classifier_best.pth  # MobileNetV3 V1 weights (5.9 MB)
│       ├── fabric_classifier_v2_best.pth # MobileNetV3 V2 weights (17.7 MB)
│       ├── yolov8s_detector_v1_best.pt # YOLOv8s retrained detector (21.5 MB)
│       └── classifier_classes.json     # Class labels dictionary
│
├── frontend/                           # React 19 + Vite + Tailwind UI (1.1 MB without node_modules)
│   ├── src/                            # Dashboard UI components & canvas renderer
│   ├── public/samples/                 # Interactive sample images for web demo
│   ├── package.json                    # Node dependencies
│   ├── vite.config.js                  # Dev proxy and build config
│   └── tailwind.config.js              # Theme and styling configuration
│
├── training/                           # Automated Verification & Test Fixtures (0.2 MB)
│   ├── test_inspection_suite.py        # 12-scenario full inspection test suite
│   ├── test_api_endpoints.py           # FastAPI TestClient API endpoint test runner
│   ├── test_spatial_stain_guard.py     # Stain corroboration test suite
│   ├── evaluate.py                     # Detector mAP evaluation harness
│   ├── evaluate_classifier.py          # Classifier precision/recall evaluation harness
│   └── test_data/                      # Lightweight test fixtures (Total ~290 KB)
│       ├── clean.jpg                   # Real defect-free fabric sample (118 KB)
│       ├── lines.jpg                   # Weave line defect sample (153 KB)
│       ├── horizontal.jpg              # Horizontal fault sample (10 KB)
│       └── vertical.jpg                # Vertical fault sample (10 KB)
│
├── dataset/                            # TILDA-400 Benchmark Dataset (18.7 MB)
│   ├── images/train & images/val       # 400 train/val partitioned images
│   └── labels/train & labels/val       # YOLO format bounding-box labels
│
├── photos/                             # TILDA-400 Reference Source Images (18.6 MB)
├── labels/                             # TILDA-400 Ground-truth Reference Labels (tiny)
│
├── data_expanded_v2/                   # Dataset V2 Metadata & Manifests (10.9 MB)
│   ├── splits/                         # Authoritative CSV split manifests (phase4)
│   ├── metadata/                       # Semantic reconciliation & integrity JSONs
│   └── corrected_labels/               # 4,939 verified YOLO bounding-box annotations
│
├── scripts/                            # Pipeline Automation Tools (0.5 MB)
│   ├── download_datasets_v2.py         # Automated external dataset fetcher
│   ├── finalize_dataset_v2.py          # YOLO Dataset V2 stage builder
│   ├── generate_group_aware_splits.py  # Leakage-free group splitter
│   ├── audit_expanded_v2.py            # Manifest integrity validator
│   └── notebook_cells/                 # Modular Python cells for Colab notebooks
│
└── docs/                               # Engineering Documentation (0.2 MB)
    ├── PROJECT_MEMORY.md               # Persistent decisions, formulas & rationale
    ├── PHONE_CAMERA_INTEGRATION_PLAN.md# Mobile streaming architecture
    ├── EXTERNAL_DATASET_ACQUISITION.md # Licensing, URLs, and citations
    └── PHASE_5_COLAB_TRAINING_GUIDE.md # GPU training walkthrough
```

---

## 4. Self-Contained Testing & Reproducibility Engineering

### The Problem Identified
Previously, automated tests in `training/test_inspection_suite.py` and `training/test_api_endpoints.py` attempted to read sample files directly from `Fabric Defects Dataset/defect free` and `Fabric Defects Dataset/lines`—a 2.1 GB external dataset that is intentionally not tracked in Git. When running tests on a freshly cloned environment, these tests would raise `FileNotFoundError`.

### The Solution Implemented
1. **Lightweight Test Fixtures Created**:
   - Extracted four real, representative fabric patches and saved them to [`training/test_data/`](file:///d:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/training/test_data):
     - `clean.jpg` (118 KB) — Confirmed defect-free fabric swatch ($P(\text{defect free}) = 0.9997$).
     - `lines.jpg` (153 KB) — Weave line defect swatch ($P(\text{lines}) = 0.9887$).
     - `horizontal.jpg` (10 KB) — Horizontal mispick swatch ($P(\text{horizontal}) = 1.000$).
     - `vertical.jpg` (10 KB) — Vertical warp fault swatch ($P(\text{Vertical}) = 1.000$).
   - Total size of all test fixtures combined: **~290 KB**.

2. **Hierarchical Fallback in Test Suites**:
   - Updated [`training/test_inspection_suite.py`](file:///d:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/training/test_inspection_suite.py) and [`training/test_api_endpoints.py`](file:///d:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/training/test_api_endpoints.py) to prioritize `training/test_data/` and `dataset/images/val/`. If external datasets are downloaded later, the tests will seamlessly use them, but they no longer depend on them.

3. **Verification Results**:
   ```
   ======================================================================
   TEST SUITE SUMMARY (training/test_inspection_suite.py)
   ======================================================================
   Test 1 (Defect-Free Fabric):                     [PASS] Status=PASS, Conf=0.9997
   Test 2 (Visible Hole):                           [PASS] Status=DEFECTIVE, Boxes=1
   Test 3 (Stain / Oil Spot):                       [PASS] Status=DEFECTIVE, Conf=0.3538
   Test 4 (lines Defect):                           [PASS] Status=DEFECTIVE, Conf=0.9887
   Test 4 (horizontal Defect):                      [PASS] Status=DEFECTIVE, Conf=1.000
   Test 4 (Vertical Defect):                        [PASS] Status=DEFECTIVE, Conf=1.000
   Test 5 (Classifier Rescue / YOLO Missed):        [PASS] Status=DEFECTIVE, Source=classifier
   Test 6 (YOLO Overrides Classifier Defect-Free):   [PASS] Status=DEFECTIVE, Source=yolo
   Test 7 (Dark / Standby Frame):                   [PASS] Status=STANDBY, Code=STANDBY_FEED
   Test 8 (Corrupted / Invalid Image Input):        [PASS] Decoded=None, Is_standby=True
   Test 9 (Model Failure Fail-Safe):                [PASS] Status=ERROR, Code=MODELS_UNAVAILABLE
   Test 10 (Camera Disconnect / Interrupted):       [PASS] Status=STANDBY, Code=STANDBY_FEED
   ======================================================================
   Total Tests Run: 12 | Passed: 12 | Failed: 0 (100% Passed)
   ======================================================================
   ```

   ```
   ======================================================================
   API ENDPOINTS SUMMARY (training/test_api_endpoints.py)
   ======================================================================
   GET  /api/health            -> 200 OK (yolo_loaded: True, classifier_loaded: True)
   POST /api/predict (Clean)   -> 200 OK (QualityStatus: PASS, Conf: 0.9997)
   POST /api/predict (Hole)    -> 200 OK (QualityStatus: DEFECTIVE, Defect: hole)
   POST /api/predict (Dark)    -> 200 OK (QualityStatus: STANDBY)
   POST /api/camera-frame      -> 200 OK (Live Fabric: PASS, Dark: STANDBY)
   ======================================================================
   ALL FASTAPI ENDPOINT CHECKS PASSED SUCCESSFULLY!
   ======================================================================
   ```

---

## 5. Git Commit & Push Audit

All changes have been committed and synchronized with GitHub.

### Commits Pushed to Remote
1. **Commit `86be0ed`**:
   - Integrated V2 MobileNetV3-Small classifier.
   - Applied YOLO hole-vs-objects arbitration fix (`ARBITRATION_OBJECTS_TO_HOLE_MAX_YOLO_CONF` $0.45 \to 0.90$, multi-box bounding box label synchronization).
   - Added Dataset V2 phase 4 manifests (`splits/`, `metadata/`, 4,939 `corrected_labels/`).
   - Updated `.gitignore` to protect against re-bloating.
   - Cleaned obsolete V1 dataset directories and handoff zips.
2. **Commit `eb4bcef`**:
   - Added lightweight test fixtures (`training/test_data/`).
   - Updated `test_inspection_suite.py` and `test_api_endpoints.py` for standalone execution.

### Verification of Remote Synchronization
```powershell
git status
# On branch main
# Your branch is up to date with 'origin/main'.
# nothing to commit, working tree clean
```

---

## 6. Fresh Clone Reproducibility Walkthrough

Any engineer, grader, or CI/CD runner can clone and execute this project without any local setup prerequisites.

### Step 1: Clone Repository
```bash
git clone https://github.com/PARANJOTHI-R/Ai-Fabric_detection.git
cd Ai-Fabric_detection
```

### Step 2: Backend Setup & Execution
The repository includes all production model weights (`~51 MB` total) in `backend/models/`. No external download is needed for inference.

```bash
# Create virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
python -m backend.main
# Server runs on http://localhost:8000
# OpenAPI Docs available at http://localhost:8000/docs
```

### Step 3: Frontend Setup & Execution
```bash
cd frontend

# Install clean node_modules from package.json (~10 seconds)
npm install

# Start Vite development server
npm run dev
# Dashboard launches on http://localhost:5173
```

### Step 4: Run Automated Verification Tests
```bash
# In the repository root:
python training/test_inspection_suite.py
python training/test_api_endpoints.py
```

### Step 5: (Optional) Model Retraining in Google Colab
If full model retraining on external GPU hardware is desired:
1. Open [`Fabric_Defect_Detection_Dataset_V2_Training_RELEASE.ipynb`](file:///d:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/Fabric_Defect_Detection_Dataset_V2_Training_RELEASE.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Follow the guided cells:
   - Cell 1-3: Mounts Google Drive and configures dependencies.
   - Cell 4: Automatically downloads and stages Dataset V2.
   - Cell 5: Trains YOLOv8s on Dataset V2 with periodic checkpointing to Drive.
   - Cell 6: Evaluates YOLOv8s with per-class mAP metrics.
   - Cell 7: Trains MobileNetV3-Small classifier.
   - Cell 8: Runs cross-model hybrid regression test.
   - Cell 9: Exports verified checkpoints.

---

## 7. Preventive Guidelines to Avoid Future Bloat

To maintain a lean repository going forward, adhere to these rules:

1. **Never Commit Datasets**:
   - Raw images, archive zip files, and tiled crops must always remain in directories ignored by `.gitignore` (`data_expanded_v2/raw/`, `Fabric Defects Dataset/`).
   - Store only **manifests** (`.csv`), **metadata** (`.json`), and **labels** (`.txt`) in Git.
2. **Never Commit `node_modules`**:
   - `frontend/node_modules/` is already strictly ignored. Always rely on `npm install` to regenerate it.
3. **Keep Model Weights Lean**:
   - GitHub has a strict **100 MB per-file limit**.
   - Keep only active production checkpoints in `backend/models/`.
   - Never commit experimental epoch checkpoints (`last.pt`, `epoch_*.pt`) to Git. Save them to Google Drive or local storage outside the repository.
4. **Use Test Fixtures, Not Raw Datasets**:
   - When writing new unit or integration tests, use the lightweight samples in `training/test_data/` or `frontend/public/samples/`. Never reference multi-gigabyte external datasets directly in automated regression scripts.
5. **Always Run `git status` Before Staging**:
   - Avoid `git add .` without checking untracked files. Prefer targeted adds or review `git status -u` to verify no large binary files are inadvertently staged.

---

*Report generated and validated on November 26, 2026.*  
*Repository is 100% clean, verified, and synchronized with origin.*
