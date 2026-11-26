"""
Builds Fabric_Defect_Detection_Dataset_V2_Training_FIXED.ipynb
Directly embeds syntax-verified cell files from scripts/notebook_cells/
"""

import json
from pathlib import Path
import ast

ROOT = Path("D:/AI-Fabric-Defect-Detection/AI-Fabric-Defect-Detection")
FINAL_NOTEBOOK_PATH = ROOT / "Fabric_Defect_Detection_Dataset_V2_Training_FINAL.ipynb"
FIXED_NOTEBOOK_PATH = ROOT / "Fabric_Defect_Detection_Dataset_V2_Training_FIXED.ipynb"
CELLS_DIR = ROOT / "scripts" / "notebook_cells"


def create_markdown_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    }


def create_code_cell_from_file(py_file_path: Path):
    with open(py_file_path, "r", encoding="utf-8") as f:
        content = f.read()
    # Verify AST syntax
    ast.parse(content)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in content.splitlines()]
    }


def main():
    cells = []

    # 1. Header Markdown
    cells.append(create_markdown_cell("""# AI-Based Fabric Defect Detection & Quality Inspection System
## Dataset V2 Complete GPU Training & Multi-Model Evaluation Pipeline [FIXED]

> **Target Platform**: Google Colab (GPU: NVIDIA T4 / V100 / A100)  
> **Architecture**: Hybrid Computer Vision Quality Inspection  
> 1. **Spatial Detector**: Ultralytics **YOLOv8s** (4 canonical classes: `hole`, `objects`, `oil spot`, `thread error`)  
> 2. **Context Classifier**: PyTorch **MobileNetV3-Small** (6 production classes: `Vertical`, `defect free`, `hole`, `horizontal`, `lines`, `stain`)  
> **Workflow**: Single **"Run All"** sequence with automated Drive checkpointing, genuine resume, strict integrity assertions, and zero local training load.

---

### Google Drive Upload Instructions

1. Create a folder in your Google Drive: `My Drive/fabric_defect_detection_v2/`
2. Upload the two pre-packaged archives to that folder:
   - `fabric_training_v2_yolo.zip` (666.67 MB)
   - `fabric_training_v2_classifier.zip` (2,137.05 MB)
3. Select **GPU runtime** in Colab: **Runtime** → **Change runtime type** → **Hardware accelerator: GPU**.
4. Click **Runtime** → **Run All**.
5. All trained weights, logs, metrics, and checksums will be saved automatically to `My Drive/fabric_defect_detection_v2/results/final_model_package/`."""))

    # 2. Cell 1: Setup & GPU
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_01_setup.py"))

    # 3. Cell 2: Drive & Paths
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_02_drive.py"))

    # 4. Cell 3: Staging & Assertions
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_03_stage.py"))

    # 5. Markdown: YOLOv8 Training
    cells.append(create_markdown_cell("""## 1. YOLOv8s Spatial Detector Training

- **Model Architecture**: Ultralytics YOLOv8s initialized from pretrained `yolov8s.pt`.
- **Dataset**: Dataset V2 Staged (Phase 4 Final, 5,723 samples, 2,119 bounding boxes across 4 classes).
- **GPU Acceleration**: Mixed precision (`amp=True`), memory-aware batch sizing with automatic OOM recovery.
- **Checkpoint Persistence**: Saves `last.pt` and `best.pt` directly to Google Drive periodically during training, with genuine resume support."""))

    # 6. Cell 4: Train YOLO
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_04_train_yolo.py"))

    # 7. Markdown: YOLOv8 Evaluation
    cells.append(create_markdown_cell("""## 2. Independent YOLOv8s Test Set Evaluation

- **Untouched Test Split**: 652 samples (392 bounding boxes), completely held out from training and checkpoint selection.
- **Substrate-Specific Benchmarks**: Evaluates White/Half-White hole recall (56 boxes from `tilda_run_c1r1e1`), small pinhole detection ($< 32\\times 32$ px), and clean-white image-level false positive rate.
- **Exact Baseline Comparison**: Evaluates delta against verified production baseline checkpoint `results/yolov8s_fabric_full/weights/best.pt` (mAP50: 0.7330, mAP50-95: 0.4667)."""))

    # 8. Cell 5: Eval YOLO
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_05_eval_yolo.py"))

    # 9. Markdown: Classifier Architecture & Taxonomy Compatibility
    cells.append(create_markdown_cell("""## 3. MobileNetV3-Small Classifier Training

### Taxonomy Compatibility Analysis
The classifier serves a complementary role to the spatial localizer. The detector's 4 classes and the classifier's 6 classes are **not interchangeable**:
- The classifier handles directional weave anomaly categorization (`Vertical` vs `horizontal` vs `lines`), which YOLO unifies into `thread error`.
- The classifier evaluates whole-image defect probability to rescue subtle, non-localized fabric anomalies.
- Using the verified 6-class taxonomy (`Vertical`, `defect free`, `hole`, `horizontal`, `lines`, `stain`) guarantees 100% plug-and-play compatibility with `backend/classifier_service.py` and `backend/decision_engine.py` without modifying any backend code."""))

    # 10. Cell 6: Prep Classifier
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_06_prep_classifier.py"))

    # 11. Cell 7: Train Classifier
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_07_train_classifier.py"))

    # 12. Markdown: Classifier Evaluation
    cells.append(create_markdown_cell("""## 4. Independent Classifier Test Set Evaluation

- **Untouched Test Split**: 408 verified samples from `dataset_split.json`.
- **Metrics**: Accuracy, Macro F1, Weighted F1, Defective-vs-Clean Binary Triage Recall, 6x6 Confusion Matrix, and GPU Latency.
- **Exact Baseline Comparison**: Evaluates delta against verified production baseline checkpoint `backend/models/fabric_classifier_best.pth` (Accuracy: 0.9461, Macro F1: 0.8937)."""))

    # 13. Cell 8: Eval Classifier
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_08_eval_classifier.py"))

    # 14. Markdown: Hybrid Regression Suite
    cells.append(create_markdown_cell("""## 5. Hybrid Decision-Engine Integration & Regression Suite

Executes the exact decision-arbitration algorithm from `backend/decision_engine.py`:
- Spatial YOLO Localizer runs first ($conf \\ge 0.08$).
- If detections exist $\\rightarrow$ `DEFECTIVE` (bounding boxes rendered).
- If YOLO finds 0 boxes, Classifier evaluates total defect probability ($P(\\text{defect total}) \\ge 0.50$ or top defect $\\ge 0.45$) $\\rightarrow$ `DEFECTIVE` (Classifier rescue).
- Otherwise $\\rightarrow$ `PASS`.
- Includes regression test for `white_knit_two_holes`."""))

    # 15. Cell 9: Hybrid Regression
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_09_hybrid_regression.py"))

    # 16. Markdown: Export & Manifest
    cells.append(create_markdown_cell("""## 6. Final Google Drive Export & Checksum Generation

Exports all models, metadata, metrics, and visualization curves to `My Drive/fabric_defect_detection_v2/results/final_model_package/`, and verifies that all files exist and are non-empty before declaring success."""))

    # 17. Cell 10: Export & Verification
    cells.append(create_code_cell_from_file(CELLS_DIR / "cell_10_export.py"))

    notebook_data = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    with open(FINAL_NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_data, f, indent=2)

    with open(FIXED_NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_data, f, indent=2)

    print(f"Generated FINAL notebook at: {FINAL_NOTEBOOK_PATH}")
    print(f"Generated FIXED notebook at: {FIXED_NOTEBOOK_PATH}")
    print(f"Total cells: {len(cells)} (Code cells: 10, Markdown cells: 7)")


if __name__ == "__main__":
    main()

