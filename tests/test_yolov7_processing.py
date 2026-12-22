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

from processing.detection import YoloV7, YoloV7PPU, YoloV7_ONNX, _nms_boxes  # noqa: E402
from processing.registry import get_processing  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _inv_sigmoid(p: float) -> float:
    p_clipped = min(max(p, 1e-6), 1.0 - 1e-6)
    return float(np.log(p_clipped / (1.0 - p_clipped)))


def _pack_ppu_type0_record(
    buf: np.ndarray,
    index: int,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    grid_y: int,
    grid_x: int,
    box_idx: int,
    layer_idx: int,
    score: float,
    label: int,
) -> None:
    """Pack one 32-byte DEEPX PPU type-0 DeviceBoundingBox_t record into `buf[index]`."""
    rec = np.zeros((32,), dtype=np.uint8)
    rec[0:16] = np.asarray([x, y, w, h], dtype=np.float32).view(np.uint8)
    rec[16:20] = np.asarray([grid_y, grid_x, box_idx, layer_idx], dtype=np.uint8)
    rec[20:24] = np.asarray([score], dtype=np.float32).view(np.uint8)
    rec[24:28] = np.asarray([label], dtype=np.uint32).view(np.uint8)
    buf[index] = rec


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
        self.assertIs(get_processing("yolo_3head"), YoloV7)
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
        self.assertEqual(out_raw.dtype, np.uint8)
        self.assertGreater(int(out_raw.max()), 100)
        self.assertLessEqual(int(out_raw.max()), 255)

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

        # Dict of 3 NHWC heads in 20/40/80 order (e.g. HailoRT raw output dict)
        heads_dict = {
            "yolov7/conv_20": heads_nhwc_batchless[0],
            "yolov7/conv_40": heads_nhwc_batchless[1],
            "yolov7/conv_80": heads_nhwc_batchless[2],
        }
        proc_dict = YoloV7()
        proc_dict.preprocess(img)
        b3, s3, c3 = proc_dict.postprocess(heads_dict)
        np.testing.assert_allclose(b3, ref_boxes, atol=1e-5)
        np.testing.assert_allclose(s3, ref_scores, atol=1e-5)
        np.testing.assert_array_equal(c3, ref_cls)

    def test_apply_sigmoid_false_matches_raw_logits(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_heads = self._make_synthetic_heads()
        prob_heads = [1.0 / (1.0 + np.exp(-np.clip(h, -60.0, 60.0))) for h in raw_heads]

        proc_logits = YoloV7({"score_threshold": 0.25, "apply_sigmoid": True})
        proc_logits.preprocess(img)
        b_raw, s_raw, c_raw = proc_logits.postprocess(raw_heads)

        proc_probs = YoloV7({"score_threshold": 0.25, "apply_sigmoid": False})
        proc_probs.preprocess(img)
        b_prob, s_prob, c_prob = proc_probs.postprocess(prob_heads)

        np.testing.assert_allclose(b_prob, b_raw, atol=1e-5)
        np.testing.assert_allclose(s_prob, s_raw, atol=1e-5)
        np.testing.assert_array_equal(c_prob, c_raw)

        # Also check dict in 80/40/20 order
        heads_dict_80_40_20 = {
            "yolov7/conv_80": raw_heads[0][0].transpose(1, 2, 0, 3).reshape(80, 80, 255),
            "yolov7/conv_40": raw_heads[1][0].transpose(1, 2, 0, 3).reshape(40, 40, 255),
            "yolov7/conv_20": raw_heads[2][0].transpose(1, 2, 0, 3).reshape(20, 20, 255),
        }
        b_dict_80, s_dict_80, c_dict_80 = proc_logits.postprocess(heads_dict_80_40_20)
        np.testing.assert_allclose(b_dict_80, b_raw, atol=1e-5)
        np.testing.assert_allclose(s_dict_80, s_raw, atol=1e-5)
        np.testing.assert_array_equal(c_dict_80, c_raw)

    def test_single_raw_flat_output_dynamic_size_and_classes(self) -> None:
        # Non-default image_size=(416, 416) and num_classes=10 -> grids 52x52, 26x26, 13x13
        cfg = {"image_size": [416, 416], "num_classes": 10, "score_threshold": 0.25}
        c_dim = 5 + 10
        heads = [
            np.full((1, 3, 52, 52, c_dim), -20.0, dtype=np.float32),
            np.full((1, 3, 26, 26, c_dim), -20.0, dtype=np.float32),
            np.full((1, 3, 13, 13, c_dim), -20.0, dtype=np.float32),
        ]
        # Object on stride-16 head (26x26), anchor 1, grid (12, 13)
        heads[1][0, 1, 13, 12, 0:4] = 0.0
        heads[1][0, 1, 13, 12, 4] = _inv_sigmoid(0.9)
        heads[1][0, 1, 13, 12, 5 + 3] = _inv_sigmoid(0.85)

        img = np.zeros((312, 416, 3), dtype=np.uint8)
        proc_3h = YoloV7(cfg)
        proc_3h.preprocess(img)
        ref_b, ref_s, ref_c = proc_3h.postprocess(heads)

        flat_1d = np.concatenate([h.reshape(-1) for h in heads], axis=0)
        proc_1d = YoloV7(cfg)
        proc_1d.preprocess(img)
        split_heads = proc_1d._split_raw_heads(flat_1d)
        self.assertEqual(
            [tuple(h.shape) for h in split_heads],
            [(1, 3, 52, 52, 15), (1, 3, 26, 26, 15), (1, 3, 13, 13, 15)],
        )
        b_1d, s_1d, c_1d = proc_1d.postprocess([flat_1d])
        np.testing.assert_allclose(b_1d, ref_b, atol=1e-5)
        np.testing.assert_allclose(s_1d, ref_s, atol=1e-5)
        np.testing.assert_array_equal(c_1d, ref_c)

        # (1, L) 2D buffer
        flat_2d = flat_1d[None, :]
        b_2d, s_2d, c_2d = proc_1d.postprocess(flat_2d)
        np.testing.assert_allclose(b_2d, ref_b, atol=1e-5)
        np.testing.assert_allclose(s_2d, ref_s, atol=1e-5)
        np.testing.assert_array_equal(c_2d, ref_c)

        # Size mismatch raises clear ValueError
        with self.assertRaises(ValueError):
            proc_1d._split_raw_heads(flat_1d[:-1])

    def test_single_already_decoded_output_nms_and_rescale(self) -> None:
        # 480x640 image letterboxed to 640x640: scale=1.0, pad_x=0, pad_y=80
        proc = YoloV7({"image_size": [640, 640], "score_threshold": 0.25, "iou_threshold": 0.45})
        proc.preprocess(np.zeros((480, 640, 3), dtype=np.uint8))

        out = np.zeros((1, 25200, 85), dtype=np.float32)
        # Box 0: class 2, high score, padded [200, 180, 300, 280] -> orig [200, 100, 300, 200]
        out[0, 0, 0:4] = [250.0, 230.0, 100.0, 100.0]
        out[0, 0, 4] = 0.9
        out[0, 0, 5 + 2] = 0.8  # score 0.72
        # Box 1: class 2, overlapping with Box 0, lower score -> suppressed by NMS
        out[0, 1, 0:4] = [252.0, 232.0, 100.0, 100.0]
        out[0, 1, 4] = 0.8
        out[0, 1, 5 + 2] = 0.7  # score 0.56
        # Box 2: class 5, same location as Box 0 -> kept by class-aware NMS
        out[0, 2, 0:4] = [250.0, 230.0, 100.0, 100.0]
        out[0, 2, 4] = 0.85
        out[0, 2, 5 + 5] = 0.6  # score 0.51

        boxes, scores, class_ids = proc.postprocess([out])
        self.assertEqual(boxes.shape, (2, 4))
        np.testing.assert_allclose(
            boxes,
            np.array([[200.0, 100.0, 300.0, 200.0], [200.0, 100.0, 300.0, 200.0]], dtype=np.float32),
            atol=1e-4,
        )
        np.testing.assert_allclose(scores, np.array([0.72, 0.51], dtype=np.float32), atol=1e-5)
        np.testing.assert_array_equal(class_ids, np.array([2, 5], dtype=np.int64))

    def test_explicit_single_output_decoded_false_override(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_heads = self._make_synthetic_heads()

        proc_ref = YoloV7({"image_size": [640, 640], "score_threshold": 0.25})
        proc_ref.preprocess(img)
        ref_b, ref_s, ref_c = proc_ref.postprocess(raw_heads)

        # Reshape raw heads into (1, 25200, 85) and force raw splitting via single_output_decoded=False
        raw_concat = np.concatenate([h.reshape(-1) for h in raw_heads], axis=0).reshape(1, 25200, 85)
        proc_raw = YoloV7({
            "image_size": [640, 640],
            "score_threshold": 0.25,
            "single_output_decoded": False,
        })
        proc_raw.preprocess(img)
        b_out, s_out, c_out = proc_raw.postprocess([raw_concat])
        np.testing.assert_allclose(b_out, ref_b, atol=1e-5)
        np.testing.assert_allclose(s_out, ref_s, atol=1e-5)
        np.testing.assert_array_equal(c_out, ref_c)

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

    def test_ppu_type0_decode_nms_and_letterbox_rescale(self) -> None:
        # 480x640 image letterboxed to 640x640: scale=1.0, pad_x=0, pad_y=80
        buf = np.zeros((160, 32), dtype=np.uint8)

        # Record 0: stride-32 (layer 2), anchor 0 ([142, 110]), grid (gx=10, gy=10), class 7
        # cx = (0.5*2 - 0.5 + 10) * 32 = 336, cy = 336, bw = 142, bh = 110
        # padded [265, 281, 407, 391] -> orig [265, 201, 407, 311]
        _pack_ppu_type0_record(
            buf, 0,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=0, layer_idx=2,
            score=0.82, label=7,
        )
        # Record 1: same class (7) overlapping Record 0, lower score -> suppressed by NMS
        _pack_ppu_type0_record(
            buf, 1,
            x=0.52, y=0.51, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=0, layer_idx=2,
            score=0.61, label=7,
        )
        # Record 2: different class (2) same location -> kept by class-aware NMS
        _pack_ppu_type0_record(
            buf, 2,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=0, layer_idx=2,
            score=0.73, label=2,
        )
        # Record 3: stride-8 (layer 0), anchor 1 ([19, 36]), grid (gx=12, gy=15), class 0
        # cx = (0.5*2 - 0.5 + 12) * 8 = 100, cy = 124, bw = 19, bh = 36
        # padded [90.5, 106, 109.5, 142] -> orig [90.5, 26, 109.5, 62]
        _pack_ppu_type0_record(
            buf, 3,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=15, grid_x=12, box_idx=1, layer_idx=0,
            score=0.55, label=0,
        )
        # Record 4: stride-16 (layer 1), anchor 2 ([72, 146]), grid (gx=10, gy=10), corrupt layer_idx=9 -> ignored
        _pack_ppu_type0_record(
            buf, 4,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=2, layer_idx=9,
            score=0.95, label=1,
        )
        # Record 5: valid layer_idx=1 but out-of-bounds box_idx=7 -> ignored
        _pack_ppu_type0_record(
            buf, 5,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=7, layer_idx=1,
            score=0.90, label=3,
        )
        # Remaining rows (6..159) are zero-padded.

        img = np.zeros((480, 640, 3), dtype=np.uint8)

        # (1, 160, 32) uint8 via YoloV7 auto-detect
        proc_auto = YoloV7({"image_size": [640, 640], "score_threshold": 0.25, "iou_threshold": 0.45})
        proc_auto.preprocess(img)
        boxes, scores, class_ids = proc_auto.postprocess([buf[None, ...]])

        self.assertEqual(boxes.shape, (3, 4))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.shape, (3,))
        self.assertEqual(class_ids.dtype, np.int64)

        np.testing.assert_array_equal(class_ids, np.array([7, 2, 0], dtype=np.int64))
        np.testing.assert_allclose(scores, np.array([0.82, 0.73, 0.55], dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(
            boxes,
            np.array(
                [
                    [265.0, 201.0, 407.0, 311.0],
                    [265.0, 201.0, 407.0, 311.0],
                    [90.5, 26.0, 109.5, 62.0],
                ],
                dtype=np.float32,
            ),
            atol=1e-4,
        )

        # 1D flat (5120,) uint8 buffer via YoloV7PPU produces identical results
        proc_ppu = YoloV7PPU({"image_size": [640, 640], "score_threshold": 0.25, "iou_threshold": 0.45})
        proc_ppu.preprocess(img)
        b_flat, s_flat, c_flat = proc_ppu.postprocess(buf.reshape(-1))
        np.testing.assert_allclose(b_flat, boxes, atol=1e-5)
        np.testing.assert_allclose(s_flat, scores, atol=1e-5)
        np.testing.assert_array_equal(c_flat, class_ids)

    def test_ppu_type0_empty_and_score_threshold_filter(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        empty_buf = np.zeros((1, 160, 32), dtype=np.uint8)

        proc_empty = YoloV7PPU({"image_size": [640, 640], "score_threshold": 0.25})
        proc_empty.preprocess(img)
        boxes, scores, class_ids = proc_empty.postprocess([empty_buf])
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.shape, (0,))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.shape, (0,))
        self.assertEqual(class_ids.dtype, np.int64)

        # Runtime score_threshold stricter than compile-time PPU conf_thres
        buf = np.zeros((160, 32), dtype=np.uint8)
        _pack_ppu_type0_record(
            buf, 0,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=10, grid_x=10, box_idx=0, layer_idx=2,
            score=0.35, label=4,
        )
        _pack_ppu_type0_record(
            buf, 1,
            x=0.5, y=0.5, w=0.5, h=0.5,
            grid_y=5, grid_x=5, box_idx=0, layer_idx=1,
            score=0.78, label=2,
        )
        proc_strict = YoloV7PPU({"image_size": [640, 640], "score_threshold": 0.6})
        proc_strict.preprocess(img)
        boxes_s, scores_s, cls_s = proc_strict.postprocess([buf[None, ...]])
        self.assertEqual(boxes_s.shape, (1, 4))
        self.assertEqual(int(cls_s[0]), 2)
        np.testing.assert_allclose(scores_s, np.array([0.78], dtype=np.float32), atol=1e-5)

    def test_ppu_registry_configure_io_and_modes(self) -> None:
        self.assertIs(get_processing("yolov7_ppu"), YoloV7PPU)
        self.assertIs(get_processing("yolo_ppu"), YoloV7PPU)

        proc = YoloV7PPU({})
        self.assertEqual(proc.ppu_mode, "type0")
        proc.configure_io(
            input_details={"input": (1, 416, 416, 3)},
            output_details={"output": (1, 160, 32)},
            input_dtypes={"input": np.uint8},
            target_input_layout="NHWC",
        )
        self.assertEqual(proc.image_size, (416, 416))
        self.assertTrue(proc.input_normalized_in_model)

        # ppu_mode="off" disables auto PPU detection
        proc_off = YoloV7({"image_size": [640, 640], "ppu_mode": "off"})
        proc_off.preprocess(np.zeros((480, 640, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            proc_off.postprocess([np.zeros((1, 160, 32), dtype=np.uint8)])

        # Invalid ppu_mode raises ValueError
        with self.assertRaises(ValueError):
            YoloV7({"ppu_mode": "invalid"})

        # Dense (1, N, 32) when num_classes==27 (5+27==32) must not trigger auto PPU
        proc_c27 = YoloV7({"num_classes": 27, "ppu_mode": "auto"})
        self.assertFalse(proc_c27._is_ppu_type0_output(np.zeros((1, 100, 32), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
