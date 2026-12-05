from __future__ import annotations

import unittest

import numpy as np

from benchmark.tasks.failure_analysis import (
    analyze_image_detections,
    compute_iou_matrix,
    select_top_k_failures,
)


class TestFailureAnalysis(unittest.TestCase):
    def test_iou_matrix_exact_and_disjoint(self) -> None:
        a = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
        b = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 30.0, 30.0],
            ],
            dtype=np.float32,
        )
        iou = compute_iou_matrix(a, b)
        self.assertEqual(iou.shape, (1, 2))
        self.assertAlmostEqual(float(iou[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(iou[0, 1]), 0.0, places=5)

    def test_classifies_tp_cls_loc_fp_and_fn(self) -> None:
        class_names = {0: "person", 1: "bicycle", 2: "car", 7: "truck"}
        gt_boxes = np.array(
            [
                [0.0, 0.0, 100.0, 100.0],     # matched as TP (class 0)
                [200.0, 0.0, 300.0, 100.0],   # matched by wrong-class pred (class 2 -> cls) => also FN
                [0.0, 200.0, 100.0, 300.0],   # poor IoU same-class pred (class 1 -> loc) => also FN
                [400.0, 400.0, 500.0, 500.0], # completely missed (FN)
            ],
            dtype=np.float32,
        )
        gt_classes = np.array([0, 2, 1, 0], dtype=np.int64)

        pred_boxes = np.array(
            [
                [0.0, 0.0, 100.0, 100.0],     # TP (IoU=1.0, class 0)
                [205.0, 0.0, 300.0, 100.0],   # CLS (IoU>0.5, predicted class 7 vs GT 2)
                [0.0, 200.0, 50.0, 260.0],    # LOC (IoU=0.30 in [0.1, 0.5), same class 1)
                [600.0, 600.0, 650.0, 650.0], # FP (IoU=0.0)
                [600.0, 600.0, 650.0, 650.0], # below threshold -> ignored
            ],
            dtype=np.float32,
        )
        pred_scores = np.array([0.95, 0.85, 0.70, 0.60, 0.05], dtype=np.float32)
        pred_classes = np.array([0, 7, 1, 2, 2], dtype=np.int64)

        res = analyze_image_detections(
            gt_boxes=gt_boxes,
            gt_classes=gt_classes,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_classes=pred_classes,
            class_names=class_names,
            score_threshold=0.20,
        )

        self.assertEqual(res["counts"], {"tp": 1, "cls": 1, "loc": 1, "fn": 3, "fp": 1})
        self.assertEqual(len(res["predictions"]), 4)
        self.assertEqual(res["predictions"][0]["error_type"], "tp")
        self.assertEqual(res["predictions"][1]["error_type"], "cls")
        self.assertEqual(res["predictions"][1]["matched_gt_class"], "car")
        self.assertEqual(res["predictions"][2]["error_type"], "loc")
        self.assertIn("matched_gt_box", res["predictions"][2])
        self.assertEqual(res["predictions"][3]["error_type"], "fp")

        missed_flags = [g["missed"] for g in res["ground_truth"]]
        self.assertEqual(missed_flags, [False, True, True, True])

    def test_select_top_k_failures_balanced_round_robin(self) -> None:
        analyses = [
            {
                "image_id": 1,
                "counts": {"tp": 0, "cls": 2, "loc": 0, "fn": 0, "fp": 0},
                "severity": {"cls": 1.8, "loc": 0.0, "fn": 0.0, "fp": 0.0},
            },
            {
                "image_id": 2,
                "counts": {"tp": 0, "cls": 1, "loc": 0, "fn": 0, "fp": 0},
                "severity": {"cls": 0.9, "loc": 0.0, "fn": 0.0, "fp": 0.0},
            },
            {
                "image_id": 3,
                "counts": {"tp": 0, "cls": 0, "loc": 1, "fn": 0, "fp": 0},
                "severity": {"cls": 0.0, "loc": 0.7, "fn": 0.0, "fp": 0.0},
            },
            {
                "image_id": 4,
                "counts": {"tp": 0, "cls": 0, "loc": 0, "fn": 3, "fp": 0},
                "severity": {"cls": 0.0, "loc": 0.0, "fn": 3.0, "fp": 0.0},
            },
            {
                "image_id": 5,
                "counts": {"tp": 0, "cls": 0, "loc": 0, "fn": 0, "fp": 2},
                "severity": {"cls": 0.0, "loc": 0.0, "fn": 0.0, "fp": 1.5},
            },
        ]
        selected = select_top_k_failures(analyses, max_samples=4)
        self.assertEqual([s["image_id"] for s in selected], [1, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
