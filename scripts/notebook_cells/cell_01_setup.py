# Cell 1: Environment Setup, GPU Detection, Safe Batch Sizing & Dependency Installation
import os
import sys
import subprocess
import time
import json
import shutil
import hashlib
import random
import gc
from pathlib import Path

# Set global seed for 100% reproducibility
SEED = 42
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

print("=" * 70)
print("PHASE 5: GPU TRAINING PIPELINE INITIALIZATION")
print("=" * 70)

# Install required dependencies cleanly via Python subprocess
print("[1/3] Verifying and installing dependencies...")
required_packages = [
    "ultralytics",
    "torchvision",
    "scikit-learn",
    "seaborn",
    "matplotlib",
    "pyyaml",
    "pillow",
    "opencv-python-headless"
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + required_packages)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from PIL import Image

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True

# Hardware Detection & Safe Memory Allocation
print("\n[2/3] Detecting GPU Hardware & VRAM...")
if not torch.cuda.is_available():
    raise SystemError(
        "CRITICAL ERROR: CUDA GPU is not available! "
        "Per strict project instructions, training cannot proceed on CPU. "
        "Please select a GPU runtime in Colab: Runtime -> Change runtime type -> Hardware accelerator: GPU."
    )

gpu_name = torch.cuda.get_device_name(0)
total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"  Active GPU:      {gpu_name}")
print(f"  Available VRAM:  {total_vram_gb:.2f} GB")
print(f"  CUDA Version:    {torch.version.cuda}")
print(f"  PyTorch Version: {torch.__version__}")

# Memory-aware Batch Size Allocation
if total_vram_gb >= 24:
    yolo_batch = 32
    cls_batch = 128
    num_workers = 4
elif total_vram_gb >= 12:
    yolo_batch = 16
    cls_batch = 64
    num_workers = 2
else:
    yolo_batch = 8
    cls_batch = 32
    num_workers = 2

print("\n[3/3] Initial Hardware-Optimized Training Parameters:")
print(f"  YOLOv8s Initial Batch Size:    {yolo_batch}")
print(f"  Classifier Initial Batch Size: {cls_batch}")
print(f"  DataLoader Worker Threads:     {num_workers}")
print(f"  Mixed Precision (AMP):         Enabled (FP16)")

