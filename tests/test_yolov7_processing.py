from __future__ import annotations

import ast
from pathlib import Path
import sys
import types
from typing import Any
import unittest

import numpy as np


def _ensure_cv2() -> Any:
    mod = sys.modules.get("cv2")
    if mod is None:
        try:
            import cv2  # noqa: F401
            return cv2
        except (ImportError, OSError):
            mod = types.ModuleType("cv2")
            sys.modules["cv2"] = mod

    if not hasattr(mod, "COLOR_BGR2RGB"):
        mod.COLOR_BGR2RGB = 4  # type: ignore[attr-defined]
    if not hasattr(mod, "INTER_LINEAR"):
        mod.INTER_LINEAR = 1  # type: ignore[attr-defined]
    if not hasattr(mod, "BORDER_CONSTANT"):
        mod.BORDER_CONSTANT = 0  # type: ignore[attr-defined]

    if not hasattr(mod, "cvtColor"):
        def _cvt_color(img: np.ndarray, code: int) -> np.ndarray:
            return img[..., ::-1].copy()

        mod.cvtColor = _cvt_color  # type: ignore[attr-defined]

    if not hasattr(mod, "resize"):
        def _resize(
            img: np.ndarray, dsize: tuple[int, int], interpolation: int = 1
        ) -> np.ndarray:
            new_w, new_h = int(dsize[0]), int(dsize[1])
            orig_h, orig_w = img.shape[:2]
            ys = np.clip(
                (np.arange(new_h) * (orig_h / new_h)).astype(np.int64), 0, orig_h - 1
            )
            xs = np.clip(
                (np.arange(new_w) * (orig_w / new_w)).astype(np.int64), 0, orig_w - 1
            )
            return img[np.ix_(ys, xs)]

        mod.resize = _resize  # type: ignore[attr-defined]

    if not hasattr(mod, "copyMakeBorder"):
        def _copy_make_border(
            img: np.ndarray,
            top: int,
            bottom: int,
            left: int,
            right: int,
            borderType: int,
            value: tuple[int, int, int] = (0, 0, 0),
        ) -> np.ndarray:
            h, w, c = img.shape
            out = np.empty((h + top + bottom, w + left + right, c), dtype=img.dtype)
            out[:] = value
            out[top : top + h, left : left + w] = img
            return out

        mod.copyMakeBorder = _copy_make_border  # type: ignore[attr-defined]

    return mod


_ensure_cv2()

from processing.detection import YoloV7, YoloV7_ONNX, _nms_boxes  # noqa: E402
from processing.registry import get_processing  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _inv_sigmoid(p: float) -> float:
    p_clipped = min(max(p, 1e-6), 1.0 - 1e-6)
    return float(np.log(p_clipped / (1.0 - p_clipped)))


class TestYoloV7Processing(unittest.TestCase):
    def test_no_torch_or_torchvision_imports(self) -> None:
        src_path = REPO_ROOT / "processing" / "detection.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden = {"torch", "torchvision"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

        self.assertIs(get_processing("yolov7"), YoloV7)
        self.assertIs(YoloV7_ONNX, YoloV7)

    def test_preprocess_letterbox_shape_and_normalization_modes(self) -> None:
        img_bgr = np.full((480, 640, 3), 200, dtype=np.uint8)

        proc_norm = YoloV7({"image_size": [3, 640, 640], "input_normalized_in_model": False})
        out_norm = proc_norm.preprocess(img_bgr)
        self.assertEqual(out_norm.shape, (1, 3, 640, 640))
        self.assertEqual(out_norm.dtype, np.float32)
        self.assertGreaterEqual(float(out_norm.min()), 0.0)
        self.assertLessEqual(float(out_norm.max()), 1.0)

        proc_raw = YoloV7({"image_size": [640, 640], "input_normalized_in_model": True})
        out_raw = proc_raw.preprocess(img_bgr)
        self.assertEqual(out_raw.shape, (1, 3, 640, 640))
        self.assertEqual(out_raw.dtype, np.float32)
        self.assertGreater(float(out_raw.max()), 100.0)
        self.assertLessEqual(float(out_raw.max()), 255.0)

    def _make_synthetic_heads(self) -> list[np.ndarray]:
        # Default logits strongly negative (-20.0) -> sigmoid ~ 0.0
        heads = [
            np.full((1, 3, 80, 80, 85), -20.0, dtype=np.float32),
            np.full((1, 3, 40, 40, 85), -20.0, dtype=np.float32),
            np.full((1, 3, 20, 20, 85), -20.0, dtype=np.float32),
        ]
        # Place one object on stride-32 head (20x20), anchor 0 ([142, 110]), grid (gx=10, gy=10).
        # With sigmoid(tx)=0.5 -> cx = (0.5*2 - 0.5 + 10) * 32 = 10.5 * 32 = 336.0
        # With sigmoid(ty)=0.5 -> cy = (0.5*2 - 0.5 + 10) * 32 = 10.5 * 32 = 336.0
        # With sigmoid(tw)=0.5 -> bw = (0.5*2)^2 * 142 = 142.0
        # With sigmoid(th)=0.5 -> bh = (0.5*2)^2 * 110 = 110.0
        # In 640x640 padded space: [336-71, 336-55, 336+71, 336+55] = [265, 281, 407, 391].
        head32 = heads[2]
        head32[0, 0, 10, 10, 0] = 0.0  # sigmoid(0) = 0.5
        head32[0, 0, 10, 10, 1] = 0.0
        head32[0, 0, 10, 10, 2] = 0.0
        head32[0, 0, 10, 10, 3] = 0.0
        head32[0, 0, 10, 10, 4] = _inv_sigmoid(0.9)
        head32[0, 0, 10, 10, 5 + 7] = _inv_sigmoid(0.8)  # class 7
        return heads

    def test_known_box_roundtrip_on_non_square_image(self) -> None:
        # 480x640 image letterboxed to 640x640: scale = 1.0, pad_x = 0, pad_y = 80
        # Padded [265, 281, 407, 391] -> original [265, 201, 407, 311]
        proc = YoloV7({"image_size": [640, 640], "score_threshold": 0.25})
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        proc.preprocess(img)

        heads = self._make_synthetic_heads()
        boxes, scores, class_ids = proc.postprocess(heads)

        self.assertEqual(boxes.shape, (1, 4))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.shape, (1,))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.shape, (1,))
        self.assertEqual(class_ids.dtype, np.int64)

        self.assertEqual(int(class_ids[0]), 7)
        self.assertAlmostEqual(float(scores[0]), 0.72, places=3)
        np.testing.assert_allclose(
            boxes[0], np.array([265.0, 201.0, 407.0, 311.0], dtype=np.float32), atol=1.0
        )

    def test_head_layout_and_stride_order_invariance(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        heads_5d = self._make_synthetic_heads()

        proc_ref = YoloV7()
        proc_ref.preprocess(img)
        ref_boxes, ref_scores, ref_cls = proc_ref.postprocess(heads_5d)

        # (1, 255, H, W) ONNX NCHW layout in reversed stride order [20, 40, 80]
        heads_nchw = [
            h[0].transpose(0, 3, 1, 2).reshape(1, 255, h.shape[2], h.shape[3])
            for h in reversed(heads_5d)
        ]
        proc_nchw = YoloV7()
        proc_nchw.preprocess(img)
        b1, s1, c1 = proc_nchw.postprocess(heads_nchw)
        np.testing.assert_allclose(b1, ref_boxes, atol=1e-5)
        np.testing.assert_allclose(s1, ref_scores, atol=1e-5)
        np.testing.assert_array_equal(c1, ref_cls)

        # (H, W, 255) batchless Hailo NHWC layout in reversed stride order
        heads_nhwc_batchless = [
            h[0].transpose(1, 2, 0, 3).reshape(h.shape[2], h.shape[3], 255)
            for h in reversed(heads_5d)
        ]
        proc_nhwc = YoloV7()
        proc_nhwc.preprocess(img)
        b2, s2, c2 = proc_nhwc.postprocess(heads_nhwc_batchless)
        np.testing.assert_allclose(b2, ref_boxes, atol=1e-5)
        np.testing.assert_allclose(s2, ref_scores, atol=1e-5)
        np.testing.assert_array_equal(c2, ref_cls)

    def test_class_aware_nms(self) -> None:
        boxes = np.array(
            [
                [10.0, 10.0, 50.0, 50.0],
                [11.0, 11.0, 50.0, 50.0],  # same class as 0 -> suppressed
                [10.0, 10.0, 50.0, 50.0],  # different class -> kept
            ],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        class_ids = np.array([0, 0, 1], dtype=np.int64)

        keep = _nms_boxes(boxes, scores, class_ids, iou_threshold=0.45)
        self.assertEqual(keep.tolist(), [0, 2])

    def test_empty_detections_contract(self) -> None:
        proc = YoloV7({"score_threshold": 0.5})
        proc.preprocess(np.zeros((480, 640, 3), dtype=np.uint8))
        empty_heads = [
            np.full((1, 3, 80, 80, 85), -20.0, dtype=np.float32),
            np.full((1, 3, 40, 40, 85), -20.0, dtype=np.float32),
            np.full((1, 3, 20, 20, 85), -20.0, dtype=np.float32),
        ]
        boxes, scores, class_ids = proc.postprocess(empty_heads)
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.shape, (0,))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.shape, (0,))
        self.assertEqual(class_ids.dtype, np.int64)


if __name__ == "__main__":
    unittest.main()
