# Phase 5 — Google Colab GPU Training & Multi-Model Evaluation Guide

> **Document Status**: Production Complete & Ready for Execution  
> **Target Platform**: Google Colab (GPU: NVIDIA T4 / V100 / A100)  
> **Primary Notebook**: [`Fabric_Defect_Detection_Dataset_V2_Training.ipynb`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/Fabric_Defect_Detection_Dataset_V2_Training.ipynb)  
> **Prepared Archives**:  
> - YOLOv8 Dataset Archive (666.7 MB): [`fabric_training_v2_yolo.zip`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/fabric_training_v2_yolo.zip)  
> - Classifier Dataset Archive (2.09 GB): [`fabric_training_v2_classifier.zip`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/fabric_training_v2_classifier.zip)  
> - Packaging Utility: [`scripts/package_cloud_training_v2.py`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/scripts/package_cloud_training_v2.py)  

---

## 1. Executive Summary

Phase 5 transitions the finalized **Dataset V2** assets into production model training on **Google Colab GPU**. In accordance with strict architectural rules:
- **Zero Local Model Training**: All training is offloaded to cloud GPUs.
- **Single "Run All" Sequential Notebook**: [`Fabric_Defect_Detection_Dataset_V2_Training.ipynb`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/Fabric_Defect_Detection_Dataset_V2_Training.ipynb) executes end-to-end training and evaluation for both models in one session.
- **Production Safety**: Existing checkpoints in `backend/models/` remain untouched until cloud-trained checkpoints have been fully evaluated and verified against regression benchmarks.

---

## 2. Google Drive Staging & Upload Instructions

### 2.1 Google Drive Directory Structure

Create the project folder in your personal or organizational Google Drive:

```
My Drive/
└── fabric_defect_detection_v2/
    ├── fabric_training_v2_yolo.zip         (666.7 MB - Required for YOLOv8s)
    ├── fabric_training_v2_classifier.zip   (2.09 GB  - Required for MobileNetV3)
    ├── checkpoints/                        (Auto-created by notebook)
    │   ├── yolo/                           (Saves best.pt and last.pt)
    │   └── classifier/                     (Saves fabric_classifier_best.pth)
    └── results/                            (Auto-created by notebook)
        └── final_model_package/            (Final exported weights & checksums)
```

### 2.2 Uploading the Datasets

Two pre-packaged ZIP archives are already generated and verified in the repository root:

| Archive Filename | Size | SHA-256 Checksum | Contents |
|---|:---:|---|---|
| **`fabric_training_v2_yolo.zip`** | **666.67 MB** | `4a6fb6246e537386e65235afb47f1c910b26fa014d516aa3ffeb21ddbb814050` | 5,723 YOLO images, 5,723 labels, split CSVs, `data_expanded_v2.yaml`, audit JSON. |
| **`fabric_training_v2_classifier.zip`** | **2,137.05 MB** | `78e1061e38243153c774bc01978a27021504529be5f0cd769ebd90fe5a8ea549` | 2,736 images across 6 classes, split JSON, class mappings. |

**Upload Steps**:
1. Open [Google Drive](https://drive.google.com).
2. Create or navigate to folder: `fabric_defect_detection_v2`.
3. Upload `fabric_training_v2_yolo.zip` and `fabric_training_v2_classifier.zip`.
4. (Optional) If you have test images (such as `white_knit_two_holes.jpg`), place them in a subfolder: `fabric_defect_detection_v2/test_images/`.

---

## 3. Google Colab Execution Workflow

### Step 1: Open Notebook in Colab
1. Upload [`Fabric_Defect_Detection_Dataset_V2_Training.ipynb`](file:///D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection/Fabric_Defect_Detection_Dataset_V2_Training.ipynb) to Google Drive or open via Colab interface.

### Step 2: Enable GPU Accelerator
1. In Colab, navigate to **Runtime** → **Change runtime type**.
2. Set **Hardware accelerator** to **GPU** (T4 GPU is standard and fully sufficient; V100/A100 works even faster).
3. Click **Save**.

### Step 3: Run All
1. Navigate to **Runtime** → **Run All** (or press `Ctrl+F9`).
2. When prompted by Cell 2 (`drive.mount('/content/drive')`), approve access to Google Drive.
3. The notebook will automatically:
   - Detect GPU memory and set optimal batch sizes (16 for T4, 32 for A100).
   - Unpack datasets to local high-speed NVMe storage (`/content/fabric_defect_detection/`).
   - Train YOLOv8s with mixed precision (AMP) for 50 epochs (with early stopping).
   - Checkpoint best and last models to Google Drive.
   - Run independent evaluation on the untouched 652 test samples.
   - Train MobileNetV3-Small classifier on 6-class taxonomy with weighted cross-entropy.
   - Checkpoint best classifier model to Google Drive.
   - Run independent classifier evaluation (accuracy, macro F1, confusion matrix).
   - Run end-to-end hybrid integration test and `white_knit_two_holes` check.
   - Export all models, metadata, and checksums to `My Drive/fabric_defect_detection_v2/results/final_model_package/`.

---

## 4. Key Notebook Components & Technical Guarantees

### 4.1 Checkpoint Persistence & Automatic Resumption
- **Drive Persistence**: Every 5 epochs and at every new validation best, YOLO checkpoints (`best.pt`, `last.pt`) and classifier checkpoints (`fabric_classifier_best.pth`) are saved directly to Google Drive.
- **Interruption Recovery**: If Google Colab disconnects or exhausts GPU time, simply restart the notebook and click **Run All**. Cell 4 detects `last.pt` in Drive and automatically calls `model.train(resume=True)`, picking up from the exact interrupted epoch without losing progress.

### 4.2 Detector Evaluation Benchmarks
The test evaluation cell computes:
- Overall Precision, Recall, mAP50, and mAP50-95.
- Per-class AP across `hole`, `objects`, `oil spot`, `thread error`.
- **White/Half-White Fabric Substrate Performance**: Evaluates specifically on the 56 white-fabric hole bounding boxes in `tilda_run_c1r1e1`.
- **Small-Defect Performance**: Evaluates small pinholes ($< 32\times 32$ pixels).
- **Clean-White False Positive Rate**: Evaluates on the 170 clean white fabric test images.
- **Inference Latency**: Benchmarks 100 images on GPU, reporting average latency (ms) and FPS.
- Compares against baseline production metrics (TILDA-400 v1: Precision 74.2%, Recall 62.7%, mAP50 73.3%, mAP50-95 46.7%).

### 4.3 Classifier Taxonomy Preservation
- Strictly enforces the verified 6-class production taxonomy:
  `0: Vertical`, `1: defect free`, `2: hole`, `3: horizontal`, `4: lines`, `5: stain`.
- Does **not** conflate detector's 4 classes with classifier's 6 classes.
- Maintains plug-and-play compatibility with `backend/classifier_service.py` and `backend/decision_engine.py`.
- Generates 6x6 Seaborn heatmap confusion matrix.
- Compares against baseline production metrics (Accuracy: 94.61%, Macro F1: 89.37%).

### 4.4 `white_knit_two_holes` Regression Test
- Searches for `white_knit_two_holes.jpg` across project test directories and Google Drive (`fabric_defect_detection_v2/test_images/`).
- If found: executes full hybrid arbitration and plots bounding box overlay.
- If not found: strictly outputs:
  ```
  [REGRESSION TEST REPORT] 'white_knit_two_holes' image is NOT present in the workspace or Google Drive.
  In accordance with user instructions, this test is explicitly reported as NOT EXECUTED (MISSING ASSET) rather than fabricating or substituting an unverified image.
  ```

---

## 5. Post-Training Checkpoint Deployment Workflow

Once training finishes in Google Colab, the final models will be ready in Google Drive at:
`My Drive/fabric_defect_detection_v2/results/final_model_package/`

### File Transfer to Local Production
Download the final package files and place them as follows:

```powershell
# 1. Place best YOLOv8s weights:
Copy-Item "yolov8s_fabric_v2_best.pt" -Destination "results/yolov8s_fabric_full/weights/best.pt"

# 2. Place best MobileNetV3-Small weights:
Copy-Item "fabric_classifier_best.pth" -Destination "backend/models/fabric_classifier_best.pth"

# 3. Update classifier class mapping (if updated):
Copy-Item "classifier_classes.json" -Destination "backend/models/classifier_classes.json"
```

### Verification Suite Execution
Run the automated test suite to confirm zero regressions:

```powershell
# Run the 10-scenario inspection test suite
python training/test_inspection_suite.py

# Run FastAPI endpoint test
python training/test_api_endpoints.py
```

