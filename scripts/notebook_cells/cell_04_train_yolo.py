# Cell 4: YOLOv8s Training with Atomic Drive Sync, Safe Resume & OOM Recovery
import os
import sys
import time
import shutil
import gc
from pathlib import Path
import torch
from ultralytics import YOLO

print("=" * 70)
print("TRAINING YOLOV8s SPATIAL DETECTOR (DATASET V2)")
print("=" * 70)

drive_last_checkpoint = DRIVE_CHECKPOINTS_YOLO / "last.pt"
drive_best_checkpoint = DRIVE_CHECKPOINTS_YOLO / "best.pt"

# Verify existing resume checkpoint integrity and ensure run is incomplete
resume_training = False
target_total_epochs = 50

if drive_last_checkpoint.exists():
    print(f"Inspecting existing YOLO checkpoint in Drive: {drive_last_checkpoint}")
    try:
        test_load = torch.load(drive_last_checkpoint, map_location="cpu")
        if "model" in test_load or "ema" in test_load:
            last_epoch = test_load.get("epoch", -1)
            # Ensure checkpoint is not from an already completed training run
            if last_epoch >= (target_total_epochs - 1):
                print(f"NOTICE: Existing checkpoint in Drive completed all {last_epoch + 1} epochs.")
                print("Skipping redundant re-training. Proceeding directly to test set evaluation.")
                model = YOLO(str(drive_best_checkpoint if drive_best_checkpoint.exists() else drive_last_checkpoint))
                resume_training = False
                training_already_done = True
            else:
                print(f"VERIFIED VALID CHECKPOINT: Completed Epoch {last_epoch}. Resuming training...")
                resume_training = True
                training_already_done = False
        else:
            raise ValueError("Checkpoint file does not contain valid model weights.")
        del test_load
        gc.collect()
    except Exception as err:
        raise RuntimeError(
            f"CRITICAL ERROR: Existing Drive checkpoint {drive_last_checkpoint} failed integrity check ({err})! "
            "Per strict instructions, execution is stopped to prevent overwriting or training on invalid state. "
            "Please remove corrupted checkpoint file or check Drive synchronization."
        ) from err
else:
    training_already_done = False

# Atomic Drive Sync Callback (writes to .tmp before replacing to avoid corruption)
def atomic_sync_yolo_to_drive(trainer):
    try:
        # 1. Sync last.pt atomically
        if trainer.last and Path(trainer.last).exists():
            tmp_last = DRIVE_CHECKPOINTS_YOLO / "last.pt.tmp"
            shutil.copy2(trainer.last, tmp_last)
            os.replace(tmp_last, drive_last_checkpoint)

        # 2. Sync best.pt atomically (only if valid and non-empty)
        if trainer.best and Path(trainer.best).exists():
            if Path(trainer.best).stat().st_size > 1024 * 1024:
                tmp_best = DRIVE_CHECKPOINTS_YOLO / "best.pt.tmp"
                shutil.copy2(trainer.best, tmp_best)
                os.replace(tmp_best, drive_best_checkpoint)

        # 3. Sync training logs (results.csv)
        csv_path = Path(trainer.save_dir) / "results.csv"
        if csv_path.exists():
            tmp_csv = DRIVE_RESULTS / "yolo_results.csv.tmp"
            shutil.copy2(csv_path, tmp_csv)
            os.replace(tmp_csv, DRIVE_RESULTS / "yolo_results.csv")
    except Exception as sync_err:
        print(f"[Drive Sync Warning] Non-fatal sync error: {sync_err}")

# Training Execution with Dynamic CUDA OOM Fallback
yolo_run_dir = Path("/content/runs/detect/yolov8s_v2")
max_retries = 3
current_yolo_batch = yolo_batch

if not training_already_done:
    training_completed = False
    for attempt in range(max_retries):
        print(f"\nTraining Attempt {attempt + 1}/{max_retries} | Active Batch Size: {current_yolo_batch} | Mixed Precision: FP16")
        try:
            torch.cuda.empty_cache()
            gc.collect()

            if resume_training:
                model = YOLO(str(drive_last_checkpoint))
                model.add_callback("on_fit_epoch_end", atomic_sync_yolo_to_drive)
                results = model.train(resume=True)
            else:
                model = YOLO("yolov8s.pt")
                model.add_callback("on_fit_epoch_end", atomic_sync_yolo_to_drive)
                results = model.train(
                    data=str(local_yaml_path),
                    epochs=target_total_epochs,
                    imgsz=640,
                    batch=current_yolo_batch,
                    device=0,
                    amp=True,
                    patience=15,
                    save=True,
                    save_period=5,
                    project="/content/runs/detect",
                    name="yolov8s_v2",
                    exist_ok=True,
                    seed=SEED,
                    optimizer="AdamW",
                    lr0=0.001,
                    lrf=0.01,
                    weight_decay=0.0005,
                    warmup_epochs=3.0,
                    box=7.5,
                    cls=0.5,
                    dfl=1.5,
                    plots=True,
                    verbose=True
                )
            training_completed = True
            break

        except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_err:
            err_str = str(oom_err).lower()
            if "out of memory" in err_str or isinstance(oom_err, torch.cuda.OutOfMemoryError):
                print(f"\n[CUDA OOM DETECTED] GPU memory exhausted with batch size {current_yolo_batch}.")
                torch.cuda.empty_cache()
                gc.collect()
                if current_yolo_batch > 4:
                    current_yolo_batch = current_yolo_batch // 2
                    print(f"Halving batch size to {current_yolo_batch} and retrying training on GPU...")
                    resume_training = drive_last_checkpoint.exists()
                    continue
                else:
                    raise RuntimeError(
                        f"CUDA OOM occurred even at minimum batch size {current_yolo_batch}! "
                        "Cannot train on GPU. Execution stopped per strict rules (no CPU fallback)."
                    ) from oom_err
            else:
                raise oom_err

    if not training_completed:
        raise RuntimeError("YOLOv8s training failed to complete after maximum retries!")

    # Final Verification of Exported Checkpoint
    local_best_pt = yolo_run_dir / "weights" / "best.pt"
    if local_best_pt.exists():
        tmp_b = DRIVE_CHECKPOINTS_YOLO / "best.pt.tmp"
        shutil.copy2(local_best_pt, tmp_b)
        os.replace(tmp_b, drive_best_checkpoint)

if not drive_best_checkpoint.exists() or drive_best_checkpoint.stat().st_size < 1024 * 1024:
    raise RuntimeError("CRITICAL ERROR: Valid best.pt checkpoint was not persisted to Google Drive!")

print("\nYOLOv8s Checkpoint Persistence Verified:")
print(f"  Best Checkpoint: {drive_best_checkpoint} ({drive_best_checkpoint.stat().st_size / (1024*1024):.2f} MB)")
if drive_last_checkpoint.exists():
    print(f"  Last Checkpoint: {drive_last_checkpoint} ({drive_last_checkpoint.stat().st_size / (1024*1024):.2f} MB)")
