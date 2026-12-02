from __future__ import annotations

from enum import Enum, auto
import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

try:
    import hailo_platform  # noqa: F401
except ModuleNotFoundError:
    fake_hailo = types.ModuleType("hailo_platform")

    class _FormatType(Enum):
        AUTO = auto()
        UINT8 = auto()
        UINT16 = auto()
        FLOAT32 = auto()

    class _HailoSchedulingAlgorithm(Enum):
        ROUND_ROBIN = auto()

    fake_hailo.FormatType = _FormatType  # type: ignore[attr-defined]
    fake_hailo.HailoSchedulingAlgorithm = _HailoSchedulingAlgorithm  # type: ignore[attr-defined]
    fake_hailo.VDevice = MagicMock(name="VDevice")  # type: ignore[attr-defined]
    sys.modules["hailo_platform"] = fake_hailo

from hailo_platform import FormatType  # noqa: E402
from loader.hailo import (  # noqa: E402
    DTYPE_TO_FORMAT_TYPE,
    FORMAT_TYPE_TO_DTYPE,
    STR_TO_FORMAT_TYPE,
    LoadHailo,
    dtype_to_format_type,
    format_type_to_dtype,
)


class _FakeStream:
    def __init__(self, shape: tuple[int, ...], fmt_type: Any) -> None:
        self.shape = shape
        self.format = types.SimpleNamespace(type=fmt_type)
        self.set_format_type = MagicMock(side_effect=self._apply_format)

    def _apply_format(self, fmt_type: Any) -> None:
        self.format.type = fmt_type


class _FakeHarness:
    def __init__(
        self,
        input_stream: _FakeStream,
        output_streams: dict[str, _FakeStream],
        input_name: str = "input_layer",
    ) -> None:
        self.input_stream = input_stream
        self.output_streams = output_streams
        self.last_input_buffer: np.ndarray | None = None
        self.bound_outputs: dict[str, np.ndarray] = {}

        self.input_binding = MagicMock()
        self.input_binding.set_buffer.side_effect = self._record_input

        self.bindings = MagicMock()
        self.bindings.input.return_value = self.input_binding

        self.configured_model = MagicMock()
        self.configured_model.create_bindings.side_effect = self._create_bindings
        self.configured_model.run.side_effect = self._run

        self.infer_model = MagicMock()
        self.infer_model.input_names = [input_name]
        self.infer_model.output_names = list(output_streams.keys())
        self.infer_model.input.return_value = input_stream
        self.infer_model.output.side_effect = lambda name: output_streams[name]
        self.infer_model.configure.return_value = self.configured_model

        self.vdevice_instance = MagicMock()
        self.vdevice_instance.create_infer_model.return_value = self.infer_model

        self.vdevice_cls = MagicMock(return_value=self.vdevice_instance)
        self.vdevice_cls.create_params.return_value = types.SimpleNamespace(
            scheduling_algorithm=None
        )

    def _record_input(self, buf: np.ndarray) -> None:
        self.last_input_buffer = buf

    def _create_bindings(self, output_buffers: dict[str, np.ndarray]) -> MagicMock:
        self.bound_outputs = output_buffers
        return self.bindings

    def _run(self, bindings_list: list[Any], timeout: int = 1000) -> None:
        for idx, buf in enumerate(self.bound_outputs.values(), start=1):
            buf.fill(idx)


class TestHailoDtypeMapping(unittest.TestCase):
    def test_bidirectional_mapping(self) -> None:
        expected = (
            ("uint8", FormatType.UINT8, np.uint8),
            ("uint16", FormatType.UINT16, np.uint16),
            ("float32", FormatType.FLOAT32, np.float32),
        )
        for name, fmt, scalar_type in expected:
            self.assertEqual(STR_TO_FORMAT_TYPE[name], fmt)
            self.assertEqual(FORMAT_TYPE_TO_DTYPE[fmt], np.dtype(scalar_type))
            self.assertEqual(DTYPE_TO_FORMAT_TYPE[np.dtype(scalar_type)], fmt)

            self.assertEqual(dtype_to_format_type(name), fmt)
            self.assertEqual(dtype_to_format_type(name.upper()), fmt)
            self.assertEqual(dtype_to_format_type(scalar_type), fmt)
            self.assertEqual(dtype_to_format_type(np.dtype(scalar_type)), fmt)
            self.assertEqual(format_type_to_dtype(fmt), np.dtype(scalar_type))

    def test_invalid_mapping_inputs_raise_value_error(self) -> None:
        for bad in ("int8", "float16", "float64", "", None, True, 123, np.int32):
            with self.assertRaises(ValueError) as ctx:
                dtype_to_format_type(bad)
            msg = str(ctx.exception)
            self.assertIn("uint8", msg)
            self.assertIn("uint16", msg)
            self.assertIn("float32", msg)

        with self.assertRaises(ValueError):
            format_type_to_dtype(FormatType.AUTO)


class TestLoadHailoDtypes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.hef_path = self.tmp_path / "model.hef"
        self.hef_path.write_bytes(b"fake-hef")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, extra: dict[str, Any] | None = None) -> str:
        cfg: dict[str, Any] = {"model_path": str(self.hef_path)}
        if extra:
            cfg.update(extra)
        cfg_path = self.tmp_path / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(cfg_path)

    def test_default_uses_native_stream_formats(self) -> None:
        in_stream = _FakeStream((4, 4, 3), FormatType.UINT8)
        out_stream = _FakeStream((10,), FormatType.UINT16)
        harness = _FakeHarness(in_stream, {"output0": out_stream}, input_name="images")
        cfg_path = self._write_config()

        with patch("loader.hailo.VDevice", harness.vdevice_cls):
            loader = LoadHailo(cfg_path)
            loader.load()

            in_stream.set_format_type.assert_not_called()
            out_stream.set_format_type.assert_not_called()

            self.assertEqual(loader.input_details, {"images": (4, 4, 3)})
            self.assertEqual(loader.output_details, {"output0": (10,)})
            self.assertEqual(loader.input_dtype, np.uint8)
            self.assertEqual(loader.input_dtypes, {"images": np.dtype(np.uint8)})
            self.assertEqual(loader.output_dtypes, {"output0": np.dtype(np.uint16)})
            self.assertEqual(harness.bound_outputs["output0"].dtype, np.uint16)

            # Pass float64 input with batch dim 1; _infer should cast to uint8 and strip batch dim.
            sample = np.full((1, 4, 4, 3), 7.0, dtype=np.float64)
            outputs = loader.run(sample)

            self.assertIsNotNone(harness.last_input_buffer)
            assert harness.last_input_buffer is not None
            self.assertEqual(harness.last_input_buffer.dtype, np.uint8)
            self.assertEqual(harness.last_input_buffer.shape, (4, 4, 3))
            self.assertTrue(harness.last_input_buffer.flags["C_CONTIGUOUS"])

            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].dtype, np.uint16)
            np.testing.assert_array_equal(outputs[0], np.ones((10,), dtype=np.uint16))

            loader.close()
            self.assertIsNone(loader.input_dtype)
            self.assertEqual(loader.input_dtypes, {})
            self.assertEqual(loader.output_dtypes, {})
            harness.vdevice_instance.release.assert_called_once()

    def test_string_config_override_input_and_outputs(self) -> None:
        in_stream = _FakeStream((2, 2, 3), FormatType.UINT8)
        out0 = _FakeStream((5,), FormatType.UINT8)
        out1 = _FakeStream((8,), FormatType.UINT16)
        harness = _FakeHarness(in_stream, {"out0": out0, "out1": out1})
        cfg_path = self._write_config(
            {"input_dtype": "FLOAT32", "output_dtype": "float32"}
        )

        with patch("loader.hailo.VDevice", harness.vdevice_cls):
            loader = LoadHailo(cfg_path)
            loader.load()

            in_stream.set_format_type.assert_called_once_with(FormatType.FLOAT32)
            out0.set_format_type.assert_called_once_with(FormatType.FLOAT32)
            out1.set_format_type.assert_called_once_with(FormatType.FLOAT32)

            self.assertEqual(loader.input_dtype, np.float32)
            self.assertEqual(
                loader.output_dtypes,
                {"out0": np.dtype(np.float32), "out1": np.dtype(np.float32)},
            )
            self.assertEqual(harness.bound_outputs["out0"].dtype, np.float32)
            self.assertEqual(harness.bound_outputs["out1"].dtype, np.float32)

            outputs = loader.run(np.ones((2, 2, 3), dtype=np.uint8))
            assert harness.last_input_buffer is not None
            self.assertEqual(harness.last_input_buffer.dtype, np.float32)
            self.assertEqual([o.dtype for o in outputs], [np.float32, np.float32])

            loader.close()

    def test_per_output_dict_override_leaves_unlisted_native(self) -> None:
        in_stream = _FakeStream((2, 2, 3), FormatType.UINT8)
        out_boxes = _FakeStream((4,), FormatType.UINT16)
        out_scores = _FakeStream((4,), FormatType.UINT8)
        harness = _FakeHarness(
            in_stream,
            {"boxes": out_boxes, "scores": out_scores},
        )
        cfg_path = self._write_config({"output_dtype": {"scores": "Float32"}})

        with patch("loader.hailo.VDevice", harness.vdevice_cls):
            loader = LoadHailo(cfg_path)
            loader.load()

            in_stream.set_format_type.assert_not_called()
            out_boxes.set_format_type.assert_not_called()
            out_scores.set_format_type.assert_called_once_with(FormatType.FLOAT32)

            self.assertEqual(loader.output_dtypes["boxes"], np.uint16)
            self.assertEqual(loader.output_dtypes["scores"], np.float32)
            self.assertEqual(harness.bound_outputs["boxes"].dtype, np.uint16)
            self.assertEqual(harness.bound_outputs["scores"].dtype, np.float32)

            outputs = loader.run(np.zeros((2, 2, 3), dtype=np.uint8))
            self.assertEqual(outputs[0].dtype, np.uint16)
            self.assertEqual(outputs[1].dtype, np.float32)

            loader.close()

    def test_auto_format_falls_back_to_float32(self) -> None:
        in_stream = _FakeStream((2, 2, 3), FormatType.AUTO)
        out_auto = _FakeStream((3,), FormatType.AUTO)
        out_u8 = _FakeStream((3,), FormatType.UINT8)
        harness = _FakeHarness(in_stream, {"auto_out": out_auto, "u8_out": out_u8})
        cfg_path = self._write_config()

        with patch("loader.hailo.VDevice", harness.vdevice_cls):
            loader = LoadHailo(cfg_path)
            loader.load()

            in_stream.set_format_type.assert_called_once_with(FormatType.FLOAT32)
            out_auto.set_format_type.assert_called_once_with(FormatType.FLOAT32)
            out_u8.set_format_type.assert_not_called()

            self.assertEqual(loader.input_dtype, np.float32)
            self.assertEqual(loader.output_dtypes["auto_out"], np.float32)
            self.assertEqual(loader.output_dtypes["u8_out"], np.uint8)
            self.assertEqual(harness.bound_outputs["auto_out"].dtype, np.float32)
            self.assertEqual(harness.bound_outputs["u8_out"].dtype, np.uint8)

            loader.close()

    def test_invalid_dtype_and_unknown_output_raise_value_error_and_rollback(self) -> None:
        invalid_configs: list[dict[str, Any]] = [
            {"input_dtype": "int8"},
            {"input_dtype": 32},
            {"output_dtype": "bfloat16"},
            {"output_dtype": ["float32"]},
            {"output_dtype": {"out0": "int16"}},
            {"output_dtype": {"out0": None}},
            {"output_dtype": {"nonexistent_output": "float32"}},
        ]

        for bad_cfg in invalid_configs:
            with self.subTest(config=bad_cfg):
                in_stream = _FakeStream((2, 2, 3), FormatType.UINT8)
                out_stream = _FakeStream((4,), FormatType.UINT8)
                harness = _FakeHarness(in_stream, {"out0": out_stream})
                cfg_path = self._write_config(bad_cfg)

                with patch("loader.hailo.VDevice", harness.vdevice_cls):
                    loader = LoadHailo(cfg_path)
                    with self.assertRaises(ValueError) as ctx:
                        loader.load()

                    err_msg = str(ctx.exception)
                    if "nonexistent_output" in str(bad_cfg):
                        self.assertIn("nonexistent_output", err_msg)
                    else:
                        for supported in ("uint8", "uint16", "float32"):
                            self.assertIn(supported, err_msg)

                    # Rollback-on-error must release VDevice and clear state.
                    harness.vdevice_instance.release.assert_called_once()
                    self.assertIsNone(loader._target)
                    self.assertIsNone(loader._input_dtype)
                    self.assertEqual(loader._output_dtypes, {})
                    self.assertEqual(loader._outputs, {})


if __name__ == "__main__":
    unittest.main()
