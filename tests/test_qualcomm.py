from __future__ import annotations

from enum import Enum, auto
import json
import os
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

from loader.backends.qualcomm import QNN_HOST_ARCH, LoadQCOM  # noqa: E402


def _make_fake_qai_appbuilder(context_factory: Any) -> tuple[types.ModuleType, MagicMock]:
    mod = types.ModuleType("qai_appbuilder")

    class _Runtime(Enum):
        HTP = auto()
        CPU = auto()

    class _LogLevel(Enum):
        ERROR = auto()
        WARN = auto()
        INFO = auto()
        VERBOSE = auto()
        DEBUG = auto()

    class _ProfilingLevel(Enum):
        OFF = auto()
        BASIC = auto()
        DETAILED = auto()

    qnn_config = MagicMock()
    qnn_config.Config = MagicMock()

    mod.Runtime = _Runtime  # type: ignore[attr-defined]
    mod.LogLevel = _LogLevel  # type: ignore[attr-defined]
    mod.ProfilingLevel = _ProfilingLevel  # type: ignore[attr-defined]
    mod.QNNConfig = qnn_config  # type: ignore[attr-defined]
    mod.QNNContext = context_factory  # type: ignore[attr-defined]
    return mod, qnn_config


class _LegacyContext:
    """Simulates AppBuilder 2.38 QNNContext with no metadata getter methods."""

    def __init__(self, outputs: list[Any]) -> None:
        self._outputs = outputs
        self.last_inputs: list[Any] | None = None
        self.last_input_was_contiguous: bool | None = None

    def Inference(self, inputs: list[Any]) -> list[Any]:
        self.last_inputs = inputs
        if inputs and isinstance(inputs[0], np.ndarray):
            self.last_input_was_contiguous = bool(inputs[0].flags["C_CONTIGUOUS"])
        return self._outputs


class _ProbedContext(_LegacyContext):
    def __init__(
        self,
        outputs: list[Any],
        input_shapes: list[list[int]],
        output_shapes: list[list[int]],
        input_names: list[str] | None = None,
        output_names: list[str] | None = None,
        input_dtypes: list[str] | None = None,
        output_dtypes: list[str] | None = None,
    ) -> None:
        super().__init__(outputs)
        self._input_shapes = input_shapes
        self._output_shapes = output_shapes
        self._input_names = input_names
        self._output_names = output_names
        self._input_dtypes = input_dtypes
        self._output_dtypes = output_dtypes

    def getInputShapes(self) -> list[list[int]]:
        return self._input_shapes

    def getOutputShapes(self) -> list[list[int]]:
        return self._output_shapes

    def getInputName(self) -> list[str] | None:
        return self._input_names

    def getOutputName(self) -> list[str] | None:
        return self._output_names

    def getInputDataType(self) -> list[str] | None:
        return self._input_dtypes

    def getOutputDataType(self) -> list[str] | None:
        return self._output_dtypes


class TestLoadQCOM(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.model_path = self.tmp_path / "model.bin"
        self.model_path.write_bytes(b"fake-qnn-bin")

        self.sdk_root = self.tmp_path / "qairt_sdk"
        self.host_libs = self.sdk_root / "lib" / QNN_HOST_ARCH
        self.dsp_libs = self.sdk_root / "lib" / "hexagon-v68" / "unsigned"
        self.host_libs.mkdir(parents=True)
        self.dsp_libs.mkdir(parents=True)

        for lib_path in (
            self.host_libs / "libQnnHtp.so",
            self.host_libs / "libQnnSystem.so",
            self.host_libs / "libQnnHtpV68Stub.so",
            self.dsp_libs / "libQnnHtpV68Skel.so",
        ):
            lib_path.write_bytes(b"so")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, extra: dict[str, Any] | None = None) -> str:
        cfg: dict[str, Any] = {
            "name": "test_qnn",
            "model_path": str(self.model_path),
        }
        if extra:
            cfg.update(extra)
        path = self.tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(path)

    def test_dynamic_probing_populates_details_and_dtypes(self) -> None:
        ctx = _ProbedContext(
            outputs=[np.zeros((1, 10), dtype=np.float32)],
            input_shapes=[[1, 3, 224, 224]],
            output_shapes=[[1, 10]],
            input_names=["images"],
            output_names=["logits"],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )
        fake_mod, _ = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))
        cfg_path = self._write_config()

        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            loader = LoadQCOM(cfg_path)
            with loader:
                self.assertEqual(loader.input_details, {"images": (1, 3, 224, 224)})
                self.assertEqual(loader.output_details, {"logits": (1, 10)})
                self.assertEqual(loader.input_dtypes, {"images": "float32"})
                self.assertEqual(loader.output_dtypes, {"logits": "float32"})

            self.assertEqual(loader._native_output_shapes, [])
            self.assertEqual(loader.input_dtypes, {})
            self.assertEqual(loader.output_dtypes, {})

    def test_legacy_context_fallback_to_config_or_empty(self) -> None:
        ctx = _LegacyContext(outputs=[np.zeros((4,), dtype=np.float32)])
        fake_mod, _ = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))

        # With config fallback
        cfg_with_details = self._write_config(
            {
                "input_details": {"x": [1, 3, 4, 4]},
                "output_details": {"y": [1, 4]},
            }
        )
        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_with_details) as loader:
                self.assertEqual(loader.input_details, {"x": (1, 3, 4, 4)})
                self.assertEqual(loader.output_details, {"y": (1, 4)})
                self.assertEqual(loader.input_dtypes, {})
                self.assertEqual(loader.output_dtypes, {})

        # Without config fallback -> empty dicts
        cfg_no_details = self._write_config()
        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_no_details) as loader:
                self.assertEqual(loader.input_details, {})
                self.assertEqual(loader.output_details, {})

    def test_flat_1d_output_reshaping_and_mismatch_error(self) -> None:
        flat_tensor = np.arange(19200, dtype=np.float32)
        ctx = _ProbedContext(
            outputs=[flat_tensor],
            input_shapes=[[1, 3, 64, 64]],
            output_shapes=[[1, 3, 20, 20, 16]],
            input_names=["images"],
            output_names=["head0"],
        )
        fake_mod, _ = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))
        cfg_path = self._write_config()

        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_path) as loader:
                outputs = loader.run(np.zeros((1, 3, 64, 64), dtype=np.float32))
                self.assertEqual(len(outputs), 1)
                self.assertEqual(outputs[0].shape, (1, 3, 20, 20, 16))
                np.testing.assert_array_equal(
                    outputs[0], flat_tensor.reshape(1, 3, 20, 20, 16)
                )

                # Element-count mismatch raises ValueError
                ctx._outputs = [np.zeros((100,), dtype=np.float32)]
                with self.assertRaises(ValueError):
                    loader.run(np.zeros((1, 3, 64, 64), dtype=np.float32))

    def test_reshaping_uses_native_order_before_output_order_permutation(self) -> None:
        flat_a = np.arange(12, dtype=np.float32)  # native shape (1, 3, 4)
        flat_b = np.arange(6, dtype=np.float32)  # native shape (1, 2, 3)
        ctx = _ProbedContext(
            outputs=[flat_a, flat_b],
            input_shapes=[[1, 3, 4, 4]],
            output_shapes=[[1, 3, 4], [1, 2, 3]],
            input_names=["input"],
            output_names=["head_a", "head_b"],
        )
        fake_mod, _ = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))
        cfg_path = self._write_config({"output_order": ["head_b", "head_a"]})

        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_path) as loader:
                self.assertEqual(
                    list(loader.output_details.keys()), ["head_b", "head_a"]
                )
                outputs = loader.run(np.zeros((1, 3, 4, 4), dtype=np.float32))
                self.assertEqual(outputs[0].shape, (1, 2, 3))
                self.assertEqual(outputs[1].shape, (1, 3, 4))
                np.testing.assert_array_equal(outputs[0], flat_b.reshape(1, 2, 3))
                np.testing.assert_array_equal(outputs[1], flat_a.reshape(1, 3, 4))

    def test_cpu_runtime_skips_dsp_libs_and_validates_settings(self) -> None:
        # Remove DSP libs and add libQnnCpu.so to verify CPU runtime only checks CPU + System
        for p in self.dsp_libs.glob("*"):
            p.unlink()
        (self.host_libs / "libQnnHtp.so").unlink()
        (self.host_libs / "libQnnHtpV68Stub.so").unlink()
        (self.host_libs / "libQnnCpu.so").write_bytes(b"cpu")

        ctx = _LegacyContext(outputs=[np.ones((2,), dtype=np.float32)])
        fake_mod, qnn_config = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))
        cfg_path = self._write_config(
            {
                "runtime": "cpu",
                "log_level": "info",
                "profiling_level": "detailed",
            }
        )

        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_path):
                qnn_config.Config.assert_called_once_with(
                    str(self.host_libs.resolve()),
                    fake_mod.Runtime.CPU,
                    fake_mod.LogLevel.INFO,
                    fake_mod.ProfilingLevel.DETAILED,
                )

        # Invalid runtime / log_level / profiling_level / reshape_outputs raise ValueError
        for bad_extra in (
            {"runtime": "GPU"},
            {"log_level": "TRACE"},
            {"profiling_level": "FULL"},
            {"reshape_outputs": "yes"},
        ):
            with self.subTest(extra=bad_extra):
                bad_cfg = self._write_config(bad_extra)
                with self.assertRaises(ValueError):
                    LoadQCOM(bad_cfg)

    def test_empty_outputs_raise_and_non_contiguous_input_is_copied(self) -> None:
        ctx = _LegacyContext(outputs=[np.ones((2,), dtype=np.float32)])
        fake_mod, _ = _make_fake_qai_appbuilder(MagicMock(return_value=ctx))
        cfg_path = self._write_config()

        non_contig = np.asfortranarray(np.ones((2, 3), dtype=np.float32))
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])

        with (
            patch.dict(os.environ, {"QAIRT_SDK_ROOT": str(self.sdk_root)}, clear=False),
            patch.dict(sys.modules, {"qai_appbuilder": fake_mod}),
        ):
            with LoadQCOM(cfg_path) as loader:
                loader.run(non_contig)
                self.assertTrue(ctx.last_input_was_contiguous)

                ctx._outputs = []
                with self.assertRaises(RuntimeError):
                    loader.run(non_contig)


if __name__ == "__main__":
    unittest.main()
