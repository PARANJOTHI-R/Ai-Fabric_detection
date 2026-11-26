# Cell 8: Independent Evaluation of MobileNetV3-Small on Untouched Test Set
import os
import sys
import time
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_recall_fscore_support

print("=" * 70)
print("INDEPENDENT CLASSIFIER EVALUATION ON UNTOUCHED TEST SET (408 SAMPLES)")
print("=" * 70)

# Load best checkpoint verified from Google Drive
if not cls_best_checkpoint_path.exists():
    raise FileNotFoundError(f"Best classifier checkpoint missing at {cls_best_checkpoint_path}!")

print(f"Loading best classifier weights from: {cls_best_checkpoint_path}")
eval_ckpt = torch.load(cls_best_checkpoint_path, map_location="cuda")
eval_classifier = build_classifier(len(EXPECTED_CLASSES)).cuda()
eval_classifier.load_state_dict(eval_ckpt["model_state_dict"])
eval_classifier.eval()

test_preds = []
test_targets = []
test_latencies = []

with torch.no_grad():
    for imgs, lbls in test_loader:
        imgs = imgs.cuda()
        t0 = time.time()
        with torch.cuda.amp.autocast():
            outs = eval_classifier(imgs)
        torch.cuda.synchronize()
        batch_lat = (time.time() - t0) * 1000 / imgs.size(0)
        test_latencies.append(batch_lat)
        preds = torch.argmax(outs, dim=1)
        test_preds.extend(preds.cpu().numpy())
        test_targets.extend(lbls.numpy())

# Overall Metrics (Image-Level)
cls_acc = float(accuracy_score(test_targets, test_preds))
cls_macro_f1 = float(f1_score(test_targets, test_preds, average="macro"))
cls_weighted_f1 = float(f1_score(test_targets, test_preds, average="weighted"))
cls_mean_latency = float(np.mean(test_latencies))

print("\n" + "=" * 60)
print("MOBILENETV3-SMALL OVERALL TEST PERFORMANCE (IMAGE-LEVEL):")
print(f"  Overall Accuracy:   {cls_acc:.4f} ({cls_acc*100:.2f}%)")
print(f"  Macro F1-Score:     {cls_macro_f1:.4f} ({cls_macro_f1*100:.2f}%)")
print(f"  Weighted F1:        {cls_weighted_f1:.4f} ({cls_weighted_f1*100:.2f}%)")
print(f"  Inference Latency:  {cls_mean_latency:.2f} ms/image ({1000.0/cls_mean_latency:.1f} FPS)")
print("=" * 60)

# Per-Class Precision, Recall, and F1
prec, rec, f1s, supp = precision_recall_fscore_support(test_targets, test_preds, average=None)
per_class_cls_metrics = {}
print("\nPER-CLASS CLASSIFIER METRICS (IMAGE-LEVEL):")
for i, cname in enumerate(EXPECTED_CLASSES):
    p_val, r_val, f_val, s_val = float(prec[i]), float(rec[i]), float(f1s[i]), int(supp[i])
    per_class_cls_metrics[cname] = {
        "precision": p_val,
        "recall": r_val,
        "f1_score": f_val,
        "support": s_val
    }
    print(f"  {cname:<15}: Precision={p_val:.4f}, Recall={r_val:.4f}, F1={f_val:.4f} (Support: {s_val:3d})")

# Corrected Binary Quality Triage Metrics (Defective vs Defect-Free)
defect_free_idx = EXPECTED_CLASS_TO_IDX["defect free"]
bin_targets = np.array([0 if t == defect_free_idx else 1 for t in test_targets])
bin_preds = np.array([0 if p == defect_free_idx else 1 for p in test_preds])

# True Positives: Ground truth defective and predicted defective
tp = int(np.sum((bin_targets == 1) & (bin_preds == 1)))
# False Negatives: Ground truth defective but misclassified as defect-free
fn = int(np.sum((bin_targets == 1) & (bin_preds == 0)))
# True Negatives: Ground truth defect-free and correctly classified as defect-free
tn = int(np.sum((bin_targets == 0) & (bin_preds == 0)))
# False Positives: Ground truth defect-free but falsely flagged as defective
fp = int(np.sum((bin_targets == 0) & (bin_preds == 1)))

binary_triage_acc = float((tp + tn) / len(bin_targets))
defect_sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
clean_specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
clean_fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
clean_npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

print("\nBINARY QUALITY TRIAGE PERFORMANCE (IMAGE-LEVEL):")
print(f"  Binary Triage Accuracy:            {binary_triage_acc:.4f} ({binary_triage_acc*100:.2f}%)")
print(f"  Defect Sensitivity (Recall):       {defect_sensitivity:.4f} ({defect_sensitivity*100:.2f}%) [TP/(TP+FN) = {tp}/{tp+fn}]")
print(f"  Clean Fabric Specificity:          {clean_specificity:.4f} ({clean_specificity*100:.2f}%) [TN/(TN+FP) = {tn}/{tn+fp}]")
print(f"  Clean False-Positive Rate (FPR):   {clean_fpr:.4f} ({clean_fpr*100:.2f}%) [FP/(TN+FP) = {fp}/{tn+fp}]")
print(f"  Clean Negative Pred Value (NPV):   {clean_npv:.4f} ({clean_npv*100:.2f}%) [TN/(TN+FN) = {tn}/{tn+fn}]")

# 6x6 Confusion Matrix Visualization
cm = confusion_matrix(test_targets, test_preds)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=EXPECTED_CLASSES, yticklabels=EXPECTED_CLASSES)
plt.title(f"MobileNetV3-Small Test Confusion Matrix (Accuracy: {cls_acc:.2%})")
plt.xlabel("Predicted Class")
plt.ylabel("Ground Truth Class")
plt.tight_layout()
cm_plot_path = DRIVE_RESULTS / "classifier_confusion_matrix.png"
plt.savefig(cm_plot_path, dpi=300)
plt.close()
print(f"\nSaved Confusion Matrix Plot to: {cm_plot_path}")

# Comparison with Verified Production Baseline
print("\n" + "=" * 60)
print("COMPARISON WITH VERIFIED PRODUCTION BASELINE:")
print("  Baseline Checkpoint: backend/models/fabric_classifier_best.pth (Epoch 6, MobileNetV3-Small)")
print("  Baseline Metrics:    Accuracy=0.9461, Macro F1=0.8937, Defect Sensitivity=0.9873")
print(f"  Cloud-Trained Model: Accuracy={cls_acc:.4f}, Macro F1={cls_macro_f1:.4f}, Defect Sensitivity={defect_sensitivity:.4f}")
delta_acc = cls_acc - 0.9461
delta_f1 = cls_macro_f1 - 0.8937
delta_sens = defect_sensitivity - 0.9873
print(f"  Delta Accuracy:          {delta_acc:+.4f} ({delta_acc*100:+.2f}%)")
print(f"  Delta Macro F1:          {delta_f1:+.4f} ({delta_f1*100:+.2f}%)")
print(f"  Delta Defect Sensitivity:{delta_sens:+.4f} ({delta_sens*100:+.2f}%)")
print("=" * 60)

# Save Detailed Classifier Metrics Report
classifier_report = {
    "model": "MobileNetV3-Small",
    "dataset": "Fabric Defects Dataset (Verified 6-Class)",
    "test_samples_total": len(test_targets),
    "metrics_image_level": {
        "accuracy": cls_acc,
        "macro_f1": cls_macro_f1,
        "weighted_f1": cls_weighted_f1,
        "binary_triage_accuracy": binary_triage_acc,
        "defect_recall_sensitivity": defect_sensitivity,
        "clean_specificity": clean_specificity,
        "clean_false_positive_rate": clean_fpr,
        "clean_negative_predictive_value": clean_npv,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn
    },
    "per_class": per_class_cls_metrics,
    "latency": {
        "mean_latency_ms": cls_mean_latency,
        "fps": 1000.0 / cls_mean_latency
    },
    "baseline_comparison": {
        "baseline_checkpoint": "backend/models/fabric_classifier_best.pth",
        "baseline_accuracy": 0.9461,
        "baseline_macro_f1": 0.8937,
        "baseline_defect_sensitivity": 0.9873,
        "delta_accuracy": delta_acc,
        "delta_macro_f1": delta_f1,
        "delta_defect_sensitivity": delta_sens
    },
    "confusion_matrix": cm.tolist()
}

with open(DRIVE_RESULTS / "classifier_test_metrics.json", "w") as f:
    json.dump(classifier_report, f, indent=2)

print(f"Saved classifier metrics report to: {DRIVE_RESULTS / 'classifier_test_metrics.json'}")
