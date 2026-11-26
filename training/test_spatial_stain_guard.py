"""
Unit Test Suite for Conservative Spatial Corroboration Guard
============================================================
Verifies:
1. Clean grey false-positive sample becomes PASS when the guard flag is enabled.
2. Guard disabled preserves original baseline behaviour (clean grey is DEFECTIVE).
3. Five genuine stain samples remain DEFECTIVE (no false negatives).
4. Dark, blurred, and overexposed images preserve DEFECTIVE (inconclusive fail-safe).
5. Other classifier defect classes (hole, lines, horizontal, Vertical) are unaffected.
6. YOLO-supported defects are unaffected (localization authority preserved).
"""

import os
import sys
import unittest
import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend.config import InspectionConfig
from backend.decision_engine import evaluate_hybrid_decision, verify_spatial_stain_anomaly
from backend.schemas import Detection, BoundingBox, ClassificationResult


class SpatialStainGuardUnitTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Locate clean grey sample
        cls.clean_grey_path = os.path.join(REPO_ROOT, "..", "testphotos", "WhatsApp Image 2026-10-23 at 10.20.52 AM.jpeg")
        if not os.path.exists(cls.clean_grey_path):
            # Fallback path if run from different cwd
            cls.clean_grey_path = os.path.join(REPO_ROOT, "testphotos", "WhatsApp Image 2026-10-23 at 10.20.52 AM.jpeg")

        cls.stain_sample_paths = [
            os.path.join(REPO_ROOT, "Fabric Defects Dataset", "stain", "100.jpg"),
            os.path.join(REPO_ROOT, "Fabric Defects Dataset", "stain", "101.jpg"),
            os.path.join(REPO_ROOT, "Fabric Defects Dataset", "stain", "102.jpg"),
            os.path.join(REPO_ROOT, "Fabric Defects Dataset", "stain", "105.jpg"),
            os.path.join(REPO_ROOT, "Fabric Defects Dataset", "stain", "109.jpg"),
        ]

    def test_1_guard_disabled_preserves_original_baseline(self):
        """When CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED is False (default), clean grey remains DEFECTIVE."""
        class GuardDisabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = False

        img = cv2.imread(self.clean_grey_path) if os.path.exists(self.clean_grey_path) else np.full((480, 640, 3), 173, dtype=np.uint8)
        clf = ClassificationResult(
            source="classifier",
            class_name="stain",
            confidence=0.9323,
            is_defective=True,
            all_probs={"stain": 0.9323, "defect free": 0.0534, "hole": 0.0062, "horizontal": 0.0057, "lines": 0.0022, "Vertical": 0.0001}
        )

        dec = evaluate_hybrid_decision([], clf, config=GuardDisabledConfig, image=img)
        self.assertEqual(dec.quality_status, "DEFECTIVE", "Baseline: must remain DEFECTIVE when guard is disabled")
        self.assertEqual(dec.primary_defect, "stain")
        self.assertEqual(dec.detection_source, "classifier")

    def test_2_clean_grey_becomes_pass_when_guard_enabled(self):
        """When CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED is True, clean grey is rescued to PASS."""
        class GuardEnabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = True

        img = cv2.imread(self.clean_grey_path) if os.path.exists(self.clean_grey_path) else np.full((480, 640, 3), 173, dtype=np.uint8)
        clf = ClassificationResult(
            source="classifier",
            class_name="stain",
            confidence=0.9323,
            is_defective=True,
            all_probs={"stain": 0.9323, "defect free": 0.0534, "hole": 0.0062, "horizontal": 0.0057, "lines": 0.0022, "Vertical": 0.0001}
        )

        dec = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=img)
        self.assertEqual(dec.quality_status, "PASS", "Guard: clean uniform grey fabric must be demoted to PASS")
        self.assertIsNone(dec.primary_defect, "Clean PASS must never report a defect name")
        self.assertEqual(dec.detection_source, "none")
        self.assertIn("suppressed", dec.warning.lower())

    def test_3_five_genuine_stains_remain_defective(self):
        """Five genuine stain samples where YOLO=0 must all remain DEFECTIVE (zero false negatives)."""
        class GuardEnabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = True

        for path in self.stain_sample_paths:
            self.assertTrue(os.path.exists(path), f"Stain sample {path} must exist")
            img = cv2.imread(path)
            clf = ClassificationResult(
                source="classifier",
                class_name="stain",
                confidence=0.965,
                is_defective=True,
                all_probs={"stain": 0.965, "defect free": 0.025, "hole": 0.005, "lines": 0.002, "horizontal": 0.002, "Vertical": 0.001}
            )

            dec = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=img)
            self.assertEqual(
                dec.quality_status, "DEFECTIVE",
                f"Sample {os.path.basename(path)} is a genuine stain and must remain DEFECTIVE"
            )
            self.assertEqual(dec.primary_defect, "stain")
            self.assertEqual(dec.detection_source, "classifier")

    def test_4_inconclusive_conditions_preserve_defective(self):
        """Dark, blurred, or overexposed images must NEVER suppress defects (fail-safe)."""
        class GuardEnabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = True

        clf = ClassificationResult(
            source="classifier",
            class_name="stain",
            confidence=0.88,
            is_defective=True,
            all_probs={"stain": 0.88, "defect free": 0.08}
        )

        # 4a: Dark frame (mean < 35)
        dark_img = np.full((480, 640, 3), 20, dtype=np.uint8)
        dec_dark = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=dark_img)
        self.assertEqual(dec_dark.quality_status, "DEFECTIVE", "Dark image must preserve DEFECTIVE")

        # 4b: Overexposed frame (mean > 230)
        bright_img = np.full((480, 640, 3), 245, dtype=np.uint8)
        dec_bright = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=bright_img)
        self.assertEqual(dec_bright.quality_status, "DEFECTIVE", "Overexposed image must preserve DEFECTIVE")

        # 4c: Extremely blurred frame (Gaussian blurred with high sigma -> low Laplacian variance)
        sharp_img = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
        blurred_img = cv2.GaussianBlur(sharp_img, (51, 51), 30)
        dec_blur = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=blurred_img)
        self.assertEqual(dec_blur.quality_status, "DEFECTIVE", "Blurred image must preserve DEFECTIVE")

    def test_5_other_classifier_defect_classes_unaffected(self):
        """Hole, lines, horizontal, Vertical must NEVER be suppressed by the stain guard."""
        class GuardEnabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = True

        # Use clean grey image: even though it is uniform, non-stain defects must NOT be suppressed
        img = cv2.imread(self.clean_grey_path) if os.path.exists(self.clean_grey_path) else np.full((480, 640, 3), 173, dtype=np.uint8)

        other_classes = ["hole", "lines", "horizontal", "Vertical"]
        for defect_name in other_classes:
            clf = ClassificationResult(
                source="classifier",
                class_name=defect_name,
                confidence=0.75,
                is_defective=True,
                all_probs={defect_name: 0.75, "defect free": 0.10, "stain": 0.05}
            )

            dec = evaluate_hybrid_decision([], clf, config=GuardEnabledConfig, image=img)
            self.assertEqual(
                dec.quality_status, "DEFECTIVE",
                f"Defect class '{defect_name}' must NOT be suppressed by the stain guard"
            )
            self.assertEqual(dec.primary_defect, defect_name)
            self.assertEqual(dec.detection_source, "classifier")

    def test_6_yolo_supported_defects_unaffected(self):
        """YOLO detections always win (Rule A) and are never suppressed by the spatial guard."""
        class GuardEnabledConfig(InspectionConfig):
            CLASSIFIER_STAIN_SPATIAL_GUARD_ENABLED = True

        img = cv2.imread(self.clean_grey_path) if os.path.exists(self.clean_grey_path) else np.full((480, 640, 3), 173, dtype=np.uint8)
        yolo_box = BoundingBox(x1=50.0, y1=50.0, x2=150.0, y2=150.0)
        yolo_dets = [
            Detection(source="yolo", class_name="oil spot", confidence=0.82, bbox=yolo_box)
        ]
        clf = ClassificationResult(
            source="classifier",
            class_name="stain",
            confidence=0.90,
            is_defective=True,
            all_probs={"stain": 0.90, "defect free": 0.05}
        )

        dec = evaluate_hybrid_decision(yolo_dets, clf, config=GuardEnabledConfig, image=img)
        self.assertEqual(dec.quality_status, "DEFECTIVE", "YOLO detection must remain DEFECTIVE")
        self.assertEqual(dec.primary_defect, "oil spot")
        self.assertEqual(dec.detection_source, "both")
        self.assertEqual(len(yolo_dets), 1)
        self.assertEqual(yolo_dets[0].bbox.x1, 50.0)


if __name__ == "__main__":
    unittest.main()
