from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np

from loader.load_core import LoadCore
from processing.classification import MobilenetV2
from processing.detection import HailoNms, YoloV7, YoloV8
from processing.processing_core import (
    ProcessingCore,
    extract_hw_from_input_details,
    infer_input_is_uint8,
)


class _RecordingConfigureIOProcessing(ProcessingCore):
    output_layout: str | None = "NCHW"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        self.configured_calls: list[dict[str, Any]] = []

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        self.configured_calls.append(
            {
                "input_details": input_details,
                "output_details": output_details,
                "input_dtypes": input_dtypes,
                "target_input_layout": target_input_layout,
            }
        )

    def preprocess(self, x: Any) -> Any:
        return x

    def postprocess(self, x: Any) -> Any:
        return x


class _FakeIOBackend(LoadCore):
    def __init__(
        self,
        config_path: str,
        processing: type[ProcessingCore] | None = None,
        *,
        mock_input_details: dict[str, Any],
        mock_output_details: dict[str, Any] | None = None,
        mock_input_dtypes: dict[str, Any] | None = None,
        mock_input_dtype: Any = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._mock_input_details = mock_input_details
        self._mock_output_details = mock_output_details or {"out": (1, 10)}
        if mock_input_dtypes is not None:
            self.input_dtypes = mock_input_dtypes
        if mock_input_dtype is not None:
            self.input_dtype = mock_input_dtype
        self.last_infer_input: Any = None

    def _load_model(self) -> None:
        pass

    def _load_io_details(self) -> None:
        self.input_details = dict(self._mock_input_details)
        self.output_details = dict(self._mock_output_details)

    def _infer(self, x: Any) -> Any:
        self.last_infer_input = x
        return [np.zeros((1, 10), dtype=np.float32)]

    def _release_resources(self) -> None:
        pass


class TestConfigureIOHelpers(unittest.TestCase):
    def test_extract_hw_from_input_details_4d_3d_and_dynamic(self) -> None:
        self.assertEqual(
            extract_hw_from_input_details({"images": (1, 3, 416, 640)}, "NCHW"),
            (416, 640),
        )
        self.assertEqual(
            extract_hw_from_input_details({"images": (1, 416, 640, 3)}, "NHWC"),
            (416, 640),
        )
        self.assertEqual(
            extract_hw_from_input_details({"images": (416, 640, 3)}, None),
            (416, 640),
        )
        self.assertEqual(
            extract_hw_from_input_details({"images": (3, 416, 640)}, None),
            (416, 640),
        )
        # Dynamic spatial dims -> None
        self.assertIsNone(
            extract_hw_from_input_details({"images": (1, 3, None, None)}, "NCHW")
        )
        self.assertIsNone(
            extract_hw_from_input_details({"images": (1, 3, -1, 640)}, "NCHW")
        )
        self.assertIsNone(
            extract_hw_from_input_details({"images": (1, 3, "height", "width")}, "NCHW")
        )
        self.assertIsNone(extract_hw_from_input_details({}, "NCHW"))

    def test_infer_input_is_uint8_variants(self) -> None:
        self.assertTrue(infer_input_is_uint8({"x": np.uint8}))
        self.assertTrue(infer_input_is_uint8({"x": np.dtype(np.uint8)}))
        self.assertTrue(infer_input_is_uint8({"x": "uint8"}))
        self.assertTrue(infer_input_is_uint8({"x": "tensor(uint8)"}))

        self.assertFalse(infer_input_is_uint8({"x": np.float32}))
        self.assertFalse(infer_input_is_uint8({"x": "float32"}))
        self.assertFalse(infer_input_is_uint8({"x": "float16"}))
        self.assertFalse(infer_input_is_uint8({"x": "tensor(float)"}))

        self.assertIsNone(infer_input_is_uint8({}))
        self.assertIsNone(infer_input_is_uint8(None))
        self.assertIsNone(infer_input_is_uint8({"x": "int32"}))


class TestLoadCoreConfigureIOIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, cfg: dict[str, Any] | None = None) -> str:
        p = self.tmp_path / "cfg.json"
        p.write_text(json.dumps(cfg or {"model_path": "m.bin"}), encoding="utf-8")
        return str(p)

    def test_load_calls_configure_io_with_resolved_metadata(self) -> None:
        cfg_path = self._write_config()
        backend = _FakeIOBackend(
            cfg_path,
            processing=_RecordingConfigureIOProcessing,
            mock_input_details={"input": (416, 416, 3)},
            mock_output_details={"boxes": (1, 80, 5)},
            mock_input_dtype=np.dtype(np.uint8),
        )
        backend.load()
        proc = backend.processing
        assert isinstance(proc, _RecordingConfigureIOProcessing)
        self.assertEqual(len(proc.configured_calls), 1)
        call = proc.configured_calls[0]
        self.assertEqual(call["input_details"], {"input": (416, 416, 3)})
        self.assertEqual(call["output_details"], {"boxes": (1, 80, 5)})
        self.assertEqual(call["input_dtypes"], {"input": np.dtype(np.uint8)})
        self.assertEqual(call["target_input_layout"], "NHWC")
        backend.close()

    def test_hailo_nms_yolov7_yolov8_mobilenet_auto_configure_from_io(self) -> None:
        cfg_path = self._write_config()
        sample_img = np.full((300, 400, 3), 128, dtype=np.uint8)

        # HailoNms with (416, 416, 3) uint8
        hailo_backend = _FakeIOBackend(
            cfg_path,
            processing=HailoNms,
            mock_input_details={"input": (416, 416, 3)},
            mock_input_dtype=np.uint8,
        )
        with hailo_backend:
            pre = hailo_backend.processing.preprocess(sample_img)
            self.assertEqual(pre.shape, (1, 3, 416, 416))
            self.assertEqual(pre.dtype, np.uint8)

        # HailoNms with (1, 3, 640, 640) float32 -> auto-switches to float32 / 255.0
        hailo_f32 = _FakeIOBackend(
            cfg_path,
            processing=HailoNms,
            mock_input_details={"images": (1, 3, 640, 640)},
            mock_input_dtypes={"images": "float32"},
        )
        with hailo_f32:
            pre_f32 = hailo_f32.processing.preprocess(sample_img)
            self.assertEqual(pre_f32.shape, (1, 3, 640, 640))
            self.assertEqual(pre_f32.dtype, np.float32)

        # YoloV7 with (1, 3, 416, 416) float32
        y7_backend = _FakeIOBackend(
            cfg_path,
            processing=YoloV7,
            mock_input_details={"images": (1, 3, 416, 416)},
            mock_input_dtypes={"images": "float32"},
        )
        with y7_backend:
            pre_y7 = y7_backend.processing.preprocess(sample_img)
            self.assertEqual(pre_y7.shape, (1, 3, 416, 416))
            self.assertEqual(pre_y7.dtype, np.float32)

        # YoloV8 with (1, 416, 416, 3) uint8
        y8_backend = _FakeIOBackend(
            cfg_path,
            processing=YoloV8,
            mock_input_details={"images": (1, 416, 416, 3)},
            mock_input_dtypes={"images": "uint8"},
        )
        with y8_backend:
            pre_y8 = y8_backend.processing.preprocess(sample_img)
            self.assertEqual(pre_y8.shape, (1, 416, 416, 3))
            self.assertEqual(pre_y8.dtype, np.uint8)

        # MobilenetV2 with (1, 3, 192, 192) float32
        mn_backend = _FakeIOBackend(
            cfg_path,
            processing=MobilenetV2,
            mock_input_details={"input": (1, 3, 192, 192)},
            mock_input_dtypes={"input": "float32"},
        )
        with mn_backend:
            pre_mn = mn_backend.processing.preprocess(sample_img)
            self.assertEqual(pre_mn.shape, (1, 3, 192, 192))
            self.assertEqual(pre_mn.dtype, np.float32)

    def test_explicit_config_overrides_are_not_overwritten_by_configure_io(self) -> None:
        cfg_path = self._write_config(
            {
                "model_path": "m.bin",
                "processing": {
                    "image_size": [320, 320],
                    "input_normalized_in_model": False,
                },
            }
        )
        backend = _FakeIOBackend(
            cfg_path,
            processing=HailoNms,
            mock_input_details={"input": (640, 640, 3)},
            mock_input_dtype=np.uint8,
        )
        with backend:
            proc = backend.processing
            assert isinstance(proc, HailoNms)
            self.assertEqual(proc.image_size, (320, 320))
            self.assertFalse(proc.input_normalized_in_model)

    def test_dynamic_spatial_shape_retains_processor_default_size(self) -> None:
        cfg_path = self._write_config()
        backend = _FakeIOBackend(
            cfg_path,
            processing=MobilenetV2,
            mock_input_details={"images": (1, 3, None, None)},
            mock_input_dtypes={"images": "float32"},
        )
        with backend:
            proc = backend.processing
            assert isinstance(proc, MobilenetV2)
            self.assertEqual(proc.image_size, (224, 224))


if __name__ == "__main__":
    unittest.main()
