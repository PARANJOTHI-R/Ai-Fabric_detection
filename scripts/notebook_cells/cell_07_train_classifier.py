# Cell 7: MobileNetV3-Small Training with Atomic Checkpointing, Clean OOM Recovery & Strict Resume
import os
import sys
import time
import copy
import gc
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.metrics import accuracy_score, f1_score

print("=" * 70)
print("TRAINING MOBILENETV3-SMALL CLASSIFIER (6 CLASSES)")
print("=" * 70)

cls_best_checkpoint_path = DRIVE_CHECKPOINTS_CLS / "fabric_classifier_best.pth"
cls_last_checkpoint_path = DRIVE_CHECKPOINTS_CLS / "fabric_classifier_last.pth"

# Model Definition with ImageNet Pretrained Weights
def build_classifier(num_classes: int):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model

classifier_model = build_classifier(len(EXPECTED_CLASSES)).cuda()

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
total_epochs = 15
optimizer = torch.optim.AdamW(classifier_model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)
scaler = torch.cuda.amp.GradScaler()

start_epoch = 1
best_val_macro_f1 = 0.0

# Mandatory Checkpoint Resume Verification (NO SILENT FRESH START)
if cls_last_checkpoint_path.exists():
    print(f"Inspecting existing classifier checkpoint in Drive: {cls_last_checkpoint_path}")
    try:
        ckpt = torch.load(cls_last_checkpoint_path, map_location="cuda")
        required_keys = ["model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "epoch", "best_val_f1"]
        for rk in required_keys:
            if rk not in ckpt:
                raise KeyError(f"Missing required key '{rk}' in checkpoint!")
        
        classifier_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_macro_f1 = float(ckpt["best_val_f1"])
        print(f"VERIFIED RESUME: Successfully restored Classifier state. Resuming from Epoch {start_epoch} (Best Val F1: {best_val_macro_f1:.4f})...")
        del ckpt
        gc.collect()
    except Exception as resume_err:
        raise RuntimeError(
            f"CRITICAL ERROR: Existing classifier checkpoint {cls_last_checkpoint_path} failed verification ({resume_err})! "
            "Per strict instructions, execution is stopped to prevent silent fresh start or corrupted training. "
            "Please remove invalid checkpoint or verify Drive synchronization."
        ) from resume_err

# Atomic Checkpoint Persistence Helper
def save_checkpoint_atomically(state_dict, target_path):
    tmp_path = target_path.with_suffix(".pth.tmp")
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, target_path)

# Training Loop with Epoch-Start State Restoration on OOM
history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
start_train_time = time.time()
epoch = start_epoch

while epoch <= total_epochs:
    epoch_start_time = time.time()
    
    # Snapshot exact epoch-start state in CPU memory before training batches
    epoch_start_state = {
        "model": copy.deepcopy(classifier_model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "scheduler": copy.deepcopy(scheduler.state_dict()),
        "scaler": copy.deepcopy(scaler.state_dict())
    }

    try:
        # 1. Training Phase
        classifier_model.train()
        running_loss = 0.0

        for imgs, lbls in train_loader:
            imgs, lbls = imgs.cuda(), lbls.cuda()
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outs = classifier_model(imgs)
                loss = criterion(outs, lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        # 2. Validation Phase
        classifier_model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.cuda(), lbls.cuda()
                with torch.cuda.amp.autocast():
                    outs = classifier_model(imgs)
                    loss = criterion(outs, lbls)
                val_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(outs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(lbls.cpu().numpy())

        val_loss = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        is_best = val_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_f1
            # Atomically save Best Model Checkpoint to Google Drive
            save_checkpoint_atomically({
                "epoch": epoch,
                "model_state_dict": classifier_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_acc": val_acc,
                "classes": EXPECTED_CLASSES
            }, cls_best_checkpoint_path)

        # Atomically save Resumable Last Checkpoint to Google Drive (every epoch)
        save_checkpoint_atomically({
            "epoch": epoch,
            "model_state_dict": classifier_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_f1": best_val_macro_f1,
            "classes": EXPECTED_CLASSES
        }, cls_last_checkpoint_path)

        ep_duration = time.time() - epoch_start_time
        status_tag = "[BEST SAVED ATOMICALLY]" if is_best else "[LAST SAVED ATOMICALLY]"
        print(f"Epoch {epoch:2d}/{total_epochs} ({ep_duration:4.1f}s) | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f} {status_tag}")
        
        # Advance to next epoch only upon complete successful epoch execution
        epoch += 1

    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
        err_msg = str(oom_e).lower()
        if "out of memory" in err_msg or isinstance(oom_e, torch.cuda.OutOfMemoryError):
            print(f"\n[CUDA OOM in Epoch {epoch}] Memory exhausted. Restoring epoch-start weights to prevent corruption...")
            torch.cuda.empty_cache()
            gc.collect()

            # Restore clean uncorrupted epoch-start state
            classifier_model.load_state_dict(epoch_start_state["model"])
            optimizer.load_state_dict(epoch_start_state["optimizer"])
            scheduler.load_state_dict(epoch_start_state["scheduler"])
            scaler.load_state_dict(epoch_start_state["scaler"])

            if current_cls_batch > 8:
                current_cls_batch = current_cls_batch // 2
                print(f"Halving batch size to {current_cls_batch} and rebuilding DataLoaders...")
                train_loader = DataLoader(FabricClassificationDataset(resolved_splits["train"], train_transform),
                                          batch_size=current_cls_batch, shuffle=True, num_workers=num_workers, pin_memory=True)
                val_loader = DataLoader(FabricClassificationDataset(resolved_splits["val"], val_test_transform),
                                        batch_size=current_cls_batch, shuffle=False, num_workers=num_workers, pin_memory=True)
                test_loader = DataLoader(FabricClassificationDataset(resolved_splits["test"], val_test_transform),
                                         batch_size=current_cls_batch, shuffle=False, num_workers=num_workers, pin_memory=True)
                print(f"Retrying Epoch {epoch} cleanly on GPU with pristine state...")
                continue
            else:
                raise RuntimeError(
                    f"CUDA OOM occurred even at minimum classifier batch size {current_cls_batch}! "
                    "Cannot train on GPU. Execution stopped per strict rules (no CPU fallback)."
                ) from oom_e
        else:
            raise oom_e

total_cls_duration = (time.time() - start_train_time) / 60
print(f"\nClassifier Training Finished in {total_cls_duration:.2f} minutes!")
print(f"Best Validation Macro F1: {best_val_macro_f1:.4f}")
print(f"Verified Best Checkpoint: {cls_best_checkpoint_path} ({cls_best_checkpoint_path.stat().st_size / (1024*1024):.2f} MB)")
