from __future__ import annotations

import unittest

import numpy as np

from processing import get_processing, list_processing
from processing.detection import HailoNms


class TestHailoNmsProcessing(unittest.TestCase):
    def test_registry_resolves_hailo_nms(self) -> None:
        self.assertIn("hailo_nms", list_processing())
        self.assertIs(get_processing("hailo_nms"), HailoNms)

    def test_preprocess_defaults_uint8_letterbox_and_float32_option(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        proc_u8 = HailoNms({})
        out_u8 = proc_u8.preprocess(img)
        self.assertEqual(out_u8.shape, (1, 3, 640, 640))
        self.assertEqual(out_u8.dtype, np.uint8)
        # 480x640 -> scale=1.0, pad_x=0, pad_y=80
        self.assertEqual(proc_u8._last_meta, (480, 640, 1.0, 0.0, 80.0))

        proc_f32 = HailoNms({"processing": {"input_normalized_in_model": False, "letterbox": False}})
        out_f32 = proc_f32.preprocess(img)
        self.assertEqual(out_f32.shape, (1, 3, 640, 640))
        self.assertEqual(out_f32.dtype, np.float32)

    def test_list_of_80_arrays_letterbox_and_coordinate_swap(self) -> None:
        proc = HailoNms({"score_threshold": 0.25, "image_size": [640, 640]})
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        proc.preprocess(img)

        # In 640x640 letterboxed space for a 480x640 image, pad_y = 80, scale = 1.0.
        # Original box [x1=64, y1=80, x2=320, y2=240] -> model pixels [64, 160, 320, 320]
        # -> normalized [y_min=160/640=0.25, x_min=64/640=0.10, y_max=320/640=0.50, x_max=320/640=0.50]
        per_class = [np.empty((0, 5), dtype=np.float32) for _ in range(80)]
        per_class[0] = np.array(
            [
                [0.25, 0.10, 0.50, 0.50, 0.90],
                [0.00, 0.00, 0.10, 0.10, 0.10],  # below threshold
            ],
            dtype=np.float32,
        )
        per_class[17] = np.array([[0.125, 0.25, 0.875, 0.75, 0.65]], dtype=np.float32)

        # Wrap in outer batch list as HailoRT often returns [per_class]
        boxes, scores, class_ids = proc.postprocess([per_class])

        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.dtype, np.int64)
        self.assertEqual(boxes.shape, (2, 4))
        self.assertEqual(scores.shape, (2,))
        self.assertEqual(class_ids.shape, (2,))

        np.testing.assert_allclose(boxes[0], [64.0, 80.0, 320.0, 240.0], atol=1e-4)
        # Class 17: y_min=0.125*640=80 -> 0; y_max=0.875*640=560 -> 480; x=160..480
        np.testing.assert_allclose(boxes[1], [160.0, 0.0, 480.0, 480.0], atol=1e-4)
        np.testing.assert_allclose(scores, [0.90, 0.65], atol=1e-5)
        np.testing.assert_array_equal(class_ids, [0, 17])

    def test_dense_padded_tensor_1_80_5_80(self) -> None:
        proc = HailoNms({"score_threshold": 0.2})
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        proc.preprocess(img)

        dense = np.zeros((1, 80, 5, 80), dtype=np.float32)
        # Class 5, box 0: [y_min, x_min, y_max, x_max, score]
        dense[0, 5, :, 0] = [0.25, 0.50, 0.75, 1.00, 0.75]

        boxes, scores, class_ids = proc.postprocess([dense])
        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], [320.0, 80.0, 640.0, 400.0], atol=1e-4)
        np.testing.assert_allclose(scores, [0.75], atol=1e-5)
        np.testing.assert_array_equal(class_ids, [5])

    def test_empty_detections_return_empty_arrays(self) -> None:
        proc = HailoNms({"score_threshold": 0.5})
        proc.preprocess(np.zeros((480, 640, 3), dtype=np.uint8))

        per_class = [np.empty((0, 5), dtype=np.float32) for _ in range(80)]
        boxes, scores, class_ids = proc.postprocess(per_class)
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(scores.shape, (0,))
        self.assertEqual(class_ids.shape, (0,))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(class_ids.dtype, np.int64)

    def test_1d_packed_hailo_nms_by_class_buffer_32080(self) -> None:
        proc = HailoNms({"score_threshold": 0.2, "image_size": [640, 640], "num_classes": 80})
        img = np.zeros((426, 640, 3), dtype=np.uint8)
        proc.preprocess(img)

        # Build a realistic 1D packed (32080,) float32 buffer:
        # 80 classes * (1 + 80 * 5) = 32080
        # Class 0: 2 boxes; Class 1: 0 boxes; Class 2: 1 box; remaining 77 classes: 0 boxes
        packed = np.zeros((32080,), dtype=np.float32)
        idx = 0
        # Class 0
        packed[idx] = 2.0
        idx += 1
        packed[idx : idx + 5] = [0.4128, 0.6589, 0.6321, 0.7220, 0.7529]
        idx += 5
        packed[idx : idx + 5] = [0.4340, 0.5984, 0.5032, 0.6351, 0.7294]
        idx += 5
        # Class 1 (0 boxes)
        packed[idx] = 0.0
        idx += 1
        # Class 2 (1 box)
        packed[idx] = 1.0
        idx += 1
        packed[idx : idx + 5] = [0.2500, 0.1000, 0.7500, 0.5000, 0.6100]

        boxes, scores, class_ids = proc.postprocess([packed])

        self.assertEqual(len(boxes), 3)
        self.assertEqual(boxes.shape, (3, 4))
        np.testing.assert_allclose(scores, [0.7529, 0.7294, 0.6100], atol=1e-4)
        np.testing.assert_array_equal(class_ids, [0, 0, 2])
        self.assertTrue(np.all(boxes[:, 0] < boxes[:, 2]))
        self.assertTrue(np.all(boxes[:, 1] < boxes[:, 3]))
        self.assertTrue(np.all(boxes[:, 0] >= 0.0) and np.all(boxes[:, 2] <= 640.0))
        self.assertTrue(np.all(boxes[:, 1] >= 0.0) and np.all(boxes[:, 3] <= 426.0))


if __name__ == "__main__":
    unittest.main()
