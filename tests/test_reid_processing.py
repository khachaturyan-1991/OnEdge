from __future__ import annotations

import unittest

import numpy as np

from processing import get_processing
from processing.reid import ReidEmbedding


class TestReidProcessing(unittest.TestCase):
    def test_registry_resolves_reid_and_market_reid(self) -> None:
        cls_a = get_processing("reid")
        cls_b = get_processing("market_reid")
        self.assertIs(cls_a, ReidEmbedding)
        self.assertIs(cls_b, ReidEmbedding)
        proc_a = cls_a()
        self.assertEqual(proc_a.output_layout, "NCHW")
        self.assertEqual(proc_a.image_size, (256, 128))
        self.assertFalse(proc_a.input_normalized_in_model)

    def test_preprocess_float32_imagenet_normalization_and_bgr_to_rgb(self) -> None:
        proc = ReidEmbedding()
        # Pure blue in BGR: B=255, G=0, R=0 -> RGB=(0, 0, 255)
        bgr = np.zeros((100, 50, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255

        out = proc.preprocess(bgr)
        self.assertEqual(out.shape, (1, 3, 256, 128))
        self.assertEqual(out.dtype, np.float32)

        expected_r = (0.0 - 0.485) / 0.229
        expected_g = (0.0 - 0.456) / 0.224
        expected_b = (1.0 - 0.406) / 0.225
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), expected_r, places=5)
        self.assertAlmostEqual(float(out[0, 1, 0, 0]), expected_g, places=5)
        self.assertAlmostEqual(float(out[0, 2, 0, 0]), expected_b, places=5)

    def test_preprocess_uint8_mode(self) -> None:
        proc = ReidEmbedding({"image_size": [128, 64], "input_normalized_in_model": True})
        bgr = np.zeros((80, 40, 3), dtype=np.uint8)
        bgr[:, :, 0] = 200  # Blue
        bgr[:, :, 2] = 50   # Red

        out = proc.preprocess(bgr)
        self.assertEqual(out.shape, (1, 3, 128, 64))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0, 10, 10]), 50)   # R channel
        self.assertEqual(int(out[0, 2, 10, 10]), 200)  # B channel

    def test_configure_io_infers_hw_and_uint8_and_respects_overrides(self) -> None:
        proc = ReidEmbedding()
        proc.configure_io(
            input_details={"input_layer1": (1, 384, 192, 3)},
            output_details={"output_layer1": (1, 512)},
            input_dtypes={"input_layer1": "uint8"},
            target_input_layout="NHWC",
        )
        self.assertEqual(proc.image_size, (384, 192))
        self.assertTrue(proc.input_normalized_in_model)

        explicit = ReidEmbedding(
            {"image_size": [256, 128], "input_normalized_in_model": False}
        )
        explicit.configure_io(
            input_details={"input_layer1": (1, 384, 192, 3)},
            output_details={"output_layer1": (1, 512)},
            input_dtypes={"input_layer1": "uint8"},
            target_input_layout="NHWC",
        )
        self.assertEqual(explicit.image_size, (256, 128))
        self.assertFalse(explicit.input_normalized_in_model)

    def test_postprocess_unwraps_and_l2_normalizes(self) -> None:
        proc = ReidEmbedding()
        raw = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)

        vec_from_list = proc.postprocess([raw])
        self.assertEqual(vec_from_list.shape, (4,))
        self.assertEqual(vec_from_list.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vec_from_list)), 1.0, places=6)
        np.testing.assert_allclose(vec_from_list, [0.6, 0.8, 0.0, 0.0], atol=1e-6)

        vec_from_dict = proc.postprocess({"emb": raw.reshape(1, 1, 4)})
        np.testing.assert_allclose(vec_from_dict, [0.6, 0.8, 0.0, 0.0], atol=1e-6)

        zero_vec = proc.postprocess(np.zeros((1, 8), dtype=np.float32))
        self.assertEqual(zero_vec.shape, (8,))
        self.assertTrue(np.all(np.isfinite(zero_vec)))
        np.testing.assert_allclose(zero_vec, np.zeros(8, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
