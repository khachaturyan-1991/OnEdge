from __future__ import annotations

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

from loader import load_model  # noqa: E402
from loader.backends.tflite import LoadTflite  # noqa: E402


class _FakeInterpreter:
    def __init__(
        self,
        *,
        model_path: str,
        experimental_delegates: list[Any] | None = None,
        num_threads: int | None = None,
        input_details: list[dict[str, Any]] | None = None,
        output_details: list[dict[str, Any]] | None = None,
        output_tensors: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.model_path = model_path
        self.experimental_delegates = experimental_delegates
        self.num_threads = num_threads
        self._input_details = input_details or [
            {"name": "images", "index": 0, "shape": [1, 4, 4, 3], "dtype": np.uint8}
        ]
        self._output_details = output_details or [
            {"name": "logits", "index": 1, "shape": [1, 2], "dtype": np.float32}
        ]
        self._output_tensors = output_tensors or {
            1: np.array([[0.25, 0.75]], dtype=np.float32)
        }
        self.allocated = False
        self.invoked = 0
        self.last_set_tensor: tuple[int, np.ndarray] | None = None

    def allocate_tensors(self) -> None:
        self.allocated = True

    def get_input_details(self) -> list[dict[str, Any]]:
        return self._input_details

    def get_output_details(self) -> list[dict[str, Any]]:
        return self._output_details

    def set_tensor(self, index: int, value: np.ndarray) -> None:
        self.last_set_tensor = (index, value)

    def invoke(self) -> None:
        self.invoked += 1

    def get_tensor(self, index: int) -> np.ndarray:
        return self._output_tensors[index]


def _make_fake_tflite_modules(
    interpreter_factory: Any,
    load_delegate_fn: Any | None = None,
) -> dict[str, types.ModuleType]:
    pkg = types.ModuleType("tflite_runtime")
    interp_mod = types.ModuleType("tflite_runtime.interpreter")
    interp_mod.Interpreter = interpreter_factory  # type: ignore[attr-defined]
    interp_mod.load_delegate = load_delegate_fn or MagicMock(return_value=object())  # type: ignore[attr-defined]
    pkg.interpreter = interp_mod  # type: ignore[attr-defined]
    return {
        "tflite_runtime": pkg,
        "tflite_runtime.interpreter": interp_mod,
    }


class TestLoadTflite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.tflite_path = self.tmp_path / "model.tflite"
        self.tflite_path.write_bytes(b"fake-tflite")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, extra: dict[str, Any] | None = None) -> str:
        cfg: dict[str, Any] = {"model_path": str(self.tflite_path)}
        if extra:
            cfg.update(extra)
        path = self.tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(path)

    def test_happy_path_lifecycle_and_copied_outputs(self) -> None:
        internal_out = np.array([[0.25, 0.75]], dtype=np.float32)
        created: list[_FakeInterpreter] = []

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(
                **kwargs,
                output_tensors={1: internal_out},
            )
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory)
        non_contig = np.asfortranarray(np.ones((1, 4, 4, 3), dtype=np.float32))
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])

        with patch.dict(sys.modules, modules):
            loader = LoadTflite(self._write_config())
            with loader as model:
                interp = created[0]
                self.assertTrue(interp.allocated)
                self.assertIsNone(interp.experimental_delegates)
                self.assertIsNone(interp.num_threads)
                self.assertEqual(model.input_details, {"images": (1, 4, 4, 3)})
                self.assertEqual(model.output_details, {"logits": (1, 2)})
                self.assertEqual(model.input_dtypes, {"images": "uint8"})
                self.assertEqual(model.output_dtypes, {"logits": "float32"})

                outputs = model.run(non_contig)
                self.assertEqual(interp.invoked, 1)
                assert interp.last_set_tensor is not None
                idx, sent_arr = interp.last_set_tensor
                self.assertEqual(idx, 0)
                self.assertTrue(sent_arr.flags["C_CONTIGUOUS"])
                self.assertEqual(sent_arr.dtype, np.uint8)
                np.testing.assert_array_equal(outputs[0], internal_out)

                outputs[0][0, 0] = 99.0
                self.assertEqual(internal_out[0, 0], 0.25)

            self.assertIsNone(loader._interpreter)
            self.assertEqual(loader._delegates, [])
            self.assertEqual(loader.input_details, {})
            self.assertEqual(loader.output_details, {})

    def test_delegate_and_num_threads_support(self) -> None:
        so1 = self.tmp_path / "libneutron_delegate.so"
        so2 = self.tmp_path / "libextra_delegate.so"
        so1.write_bytes(b"so1")
        so2.write_bytes(b"so2")

        load_delegate_mock = MagicMock(side_effect=["del1", "del2"])
        created: list[_FakeInterpreter] = []

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(**kwargs)
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory, load_delegate_mock)

        # Single string delegate + options + num_threads
        cfg_single = self._write_config(
            {
                "delegate_path": str(so1),
                "delegate_options": {"cache": "/tmp/cache"},
                "num_threads": 4,
            }
        )
        with patch.dict(sys.modules, modules):
            with LoadTflite(cfg_single):
                load_delegate_mock.assert_called_once_with(
                    str(so1), options={"cache": "/tmp/cache"}
                )
                self.assertEqual(created[-1].experimental_delegates, ["del1"])
                self.assertEqual(created[-1].num_threads, 4)

        # List of delegates without delegate_options
        load_delegate_mock.reset_mock()
        load_delegate_mock.side_effect = ["del1", "del2"]
        cfg_list = self._write_config({"delegate_path": [str(so1), str(so2)]})
        with patch.dict(sys.modules, modules):
            with LoadTflite(cfg_list):
                self.assertEqual(load_delegate_mock.call_count, 2)
                load_delegate_mock.assert_any_call(str(so1))
                load_delegate_mock.assert_any_call(str(so2))
                self.assertEqual(created[-1].experimental_delegates, ["del1", "del2"])

    def test_validation_errors_and_shape_mismatch(self) -> None:
        for bad_extra in (
            {"delegate_path": ""},
            {"delegate_path": []},
            {"delegate_path": [123]},
            {"delegate_options": "bad"},
            {"num_threads": 0},
            {"num_threads": -1},
            {"num_threads": True},
            {"input_dtype": "float64"},
        ):
            with self.subTest(bad_extra=bad_extra):
                with self.assertRaises(ValueError):
                    LoadTflite(self._write_config(bad_extra))

        # Wrong extension
        onnx_file = self.tmp_path / "wrong.onnx"
        onnx_file.write_bytes(b"onnx")
        with self.assertRaises(ValueError):
            LoadTflite(self._write_config({"model_path": str(onnx_file)})).load()

        # Missing model file
        with self.assertRaises(FileNotFoundError):
            LoadTflite(
                self._write_config({"model_path": str(self.tmp_path / "missing.tflite")})
            ).load()

        # Missing delegate file
        modules = _make_fake_tflite_modules(lambda **kw: _FakeInterpreter(**kw))
        with patch.dict(sys.modules, modules):
            with self.assertRaises(FileNotFoundError):
                LoadTflite(
                    self._write_config(
                        {"delegate_path": str(self.tmp_path / "missing.so")}
                    )
                ).load()

        # Input shape mismatch
        with patch.dict(sys.modules, modules):
            with LoadTflite(self._write_config()) as model:
                with self.assertRaises(ValueError):
                    model.run(np.zeros((1, 8, 8, 3), dtype=np.uint8))

    def test_multi_input_raises_and_cleans_up_interpreter_and_delegates(self) -> None:
        so1 = self.tmp_path / "libdel.so"
        so1.write_bytes(b"so")
        modules = _make_fake_tflite_modules(
            lambda **kw: _FakeInterpreter(
                **kw,
                input_details=[
                    {"name": "a", "index": 0, "shape": [1, 2], "dtype": np.float32},
                    {"name": "b", "index": 1, "shape": [1, 2], "dtype": np.float32},
                ],
            )
        )
        loader = LoadTflite(self._write_config({"delegate_path": str(so1)}))
        with patch.dict(sys.modules, modules):
            with self.assertRaises(NotImplementedError):
                loader.load()
        self.assertIsNone(loader._interpreter)
        self.assertEqual(loader._delegates, [])

    def test_config_input_dtype_override_casts_input(self) -> None:
        created: list[_FakeInterpreter] = []

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(**kwargs)
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory)
        cfg_path = self._write_config({"input_dtype": "INT8"})

        with patch.dict(sys.modules, modules):
            with LoadTflite(cfg_path) as model:
                model.run(np.ones((1, 4, 4, 3), dtype=np.float32))
                assert created[0].last_set_tensor is not None
                self.assertEqual(created[0].last_set_tensor[1].dtype, np.int8)

    def test_layout_adaptation_and_output_order_integration(self) -> None:
        created: list[_FakeInterpreter] = []
        out_a = np.array([[1.0]], dtype=np.float32)
        out_b = np.array([[2.0]], dtype=np.float32)

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(
                **kwargs,
                input_details=[
                    {"name": "img", "index": 0, "shape": [1, 2, 4, 3], "dtype": np.float32}
                ],
                output_details=[
                    {"name": "head_a", "index": 1, "shape": [1, 1], "dtype": np.float32},
                    {"name": "head_b", "index": 2, "shape": [1, 1], "dtype": np.float32},
                ],
                output_tensors={1: out_a, 2: out_b},
            )
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory)
        cfg_path = self._write_config(
            {
                "input_layout": "NCHW",
                "output_order": ["head_b", "head_a"],
            }
        )
        nchw = np.arange(1 * 3 * 2 * 4, dtype=np.float32).reshape(1, 3, 2, 4)

        with patch.dict(sys.modules, modules):
            with LoadTflite(cfg_path) as model:
                self.assertEqual(list(model.output_details.keys()), ["head_b", "head_a"])
                outputs = model.run(nchw)
                assert created[0].last_set_tensor is not None
                self.assertEqual(created[0].last_set_tensor[1].shape, (1, 2, 4, 3))
                np.testing.assert_array_equal(outputs[0], out_b)
                np.testing.assert_array_equal(outputs[1], out_a)

    def test_registry_autodetects_tflite_and_backend_override(self) -> None:
        model = load_model(self._write_config())
        self.assertIsInstance(model, LoadTflite)

        model2 = load_model(
            self._write_config(
                {"model_path": str(self.tmp_path / "custom.bin"), "backend": "tflite"}
            )
        )
        self.assertIsInstance(model2, LoadTflite)

    def test_logging_for_model_load_delegate_discovery_and_delegate_load_failure(self) -> None:
        so1 = self.tmp_path / "libneutron_delegate.so"
        so1.write_bytes(b"so1")
        load_delegate_mock = MagicMock(return_value="del1")
        modules = _make_fake_tflite_modules(
            lambda **kw: _FakeInterpreter(**kw),
            load_delegate_mock,
        )

        cfg = self._write_config(
            {
                "delegate_path": str(so1),
                "delegate_options": {"cache": "/tmp/cache"},
            }
        )
        with patch.dict(sys.modules, modules):
            with self.assertLogs("loader", level="INFO") as cm:
                with LoadTflite(cfg):
                    pass

        joined = "\n".join(cm.output)
        self.assertIn(f"Delegate found: {so1}", joined)
        self.assertIn(f"Delegate loaded: {so1} (options=['cache'])", joined)
        self.assertIn("Model successfully loaded", joined)

        # Delegate load failure must raise RuntimeError (no silent CPU fallback) and release resources
        failing_modules = _make_fake_tflite_modules(
            lambda **kw: _FakeInterpreter(**kw),
            MagicMock(side_effect=OSError("dlopen failed")),
        )
        loader = LoadTflite(cfg)
        with patch.dict(sys.modules, failing_modules):
            with self.assertLogs("loader", level="ERROR"):
                with self.assertRaises(RuntimeError) as ctx:
                    loader.load()
        self.assertIn("Failed to load TFLite delegate", str(ctx.exception))
        self.assertIsNone(loader._interpreter)
        self.assertEqual(loader._delegates, [])

        # load_delegate returning None must also raise RuntimeError
        none_modules = _make_fake_tflite_modules(
            lambda **kw: _FakeInterpreter(**kw),
            MagicMock(return_value=None),
        )
        loader2 = LoadTflite(cfg)
        with patch.dict(sys.modules, none_modules):
            with self.assertRaises(RuntimeError) as ctx2:
                loader2.load()
        self.assertIn("returned None", str(ctx2.exception))

    def test_quantize_input_and_dequantize_output_int8(self) -> None:
        created: list[_FakeInterpreter] = []
        raw_out = np.array([[73, 78, -27]], dtype=np.int8)

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(
                **kwargs,
                input_details=[
                    {
                        "name": "images",
                        "index": 0,
                        "shape": [1, 1, 2, 1],
                        "dtype": np.int8,
                        "quantization": (1.0 / 255.0, -128),
                    }
                ],
                output_details=[
                    {
                        "name": "head",
                        "index": 1,
                        "shape": [1, 3],
                        "dtype": np.int8,
                        "quantization": (0.2, 73),
                    }
                ],
                output_tensors={1: raw_out},
            )
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory)
        with patch.dict(sys.modules, modules):
            with LoadTflite(self._write_config()) as model:
                # 1) Float32 [0.0, 1.0] -> int8 [-128, 127]
                x_f32 = np.array([[[[0.0], [1.0]]]], dtype=np.float32)
                outputs = model.run(x_f32)
                assert created[0].last_set_tensor is not None
                sent = created[0].last_set_tensor[1]
                self.assertEqual(sent.dtype, np.int8)
                np.testing.assert_array_equal(sent, np.array([[[[-128], [127]]]], dtype=np.int8))

                # Dequantized output: (q - 73) * 0.2
                self.assertEqual(outputs[0].dtype, np.float32)
                np.testing.assert_allclose(outputs[0], np.array([[0.0, 1.0, -20.0]], dtype=np.float32), atol=1e-5)

                # 2) Already-int8 input passed through without double quantization
                x_i8 = np.array([[[[-10], [20]]]], dtype=np.int8)
                model.run(x_i8)
                assert created[0].last_set_tensor is not None
                np.testing.assert_array_equal(created[0].last_set_tensor[1], x_i8)

                # 3) uint8 [0, 255] safely shifted to int8 [-128, 127]
                x_u8 = np.array([[[[0], [255]]]], dtype=np.uint8)
                model.run(x_u8)
                assert created[0].last_set_tensor is not None
                np.testing.assert_array_equal(
                    created[0].last_set_tensor[1],
                    np.array([[[[-128], [127]]]], dtype=np.int8),
                )

            # Quantization metadata cleared on close()
            self.assertEqual(model._input_quantization, (0.0, 0))
            self.assertEqual(model._output_quantization, [])

        # 4) Explicit opt-out: quantize_inputs=False / dequantize_outputs=False
        cfg_bypass = self._write_config({"quantize_inputs": False, "dequantize_outputs": False})
        created.clear()
        with patch.dict(sys.modules, modules):
            with LoadTflite(cfg_bypass) as model:
                outputs = model.run(np.array([[[[0.0], [1.0]]]], dtype=np.float32))
                assert created[0].last_set_tensor is not None
                np.testing.assert_array_equal(
                    created[0].last_set_tensor[1],
                    np.array([[[[0], [1]]]], dtype=np.int8),
                )
                self.assertEqual(outputs[0].dtype, np.int8)
                np.testing.assert_array_equal(outputs[0], raw_out)

    def test_float32_model_without_quantization_unchanged(self) -> None:
        raw_out = np.array([[0.3, 0.7]], dtype=np.float32)
        created: list[_FakeInterpreter] = []

        def _factory(**kwargs: Any) -> _FakeInterpreter:
            interp = _FakeInterpreter(
                **kwargs,
                input_details=[
                    {
                        "name": "images",
                        "index": 0,
                        "shape": [1, 1, 2, 1],
                        "dtype": np.float32,
                        "quantization": (0.0, 0),
                    }
                ],
                output_details=[
                    {
                        "name": "out",
                        "index": 1,
                        "shape": [1, 2],
                        "dtype": np.float32,
                        "quantization": (0.0, 0),
                    }
                ],
                output_tensors={1: raw_out},
            )
            created.append(interp)
            return interp

        modules = _make_fake_tflite_modules(_factory)
        with patch.dict(sys.modules, modules):
            with LoadTflite(self._write_config()) as model:
                x = np.array([[[[0.25], [0.75]]]], dtype=np.float32)
                outputs = model.run(x)
                assert created[0].last_set_tensor is not None
                self.assertEqual(created[0].last_set_tensor[1].dtype, np.float32)
                np.testing.assert_array_equal(created[0].last_set_tensor[1], x)
                self.assertEqual(outputs[0].dtype, np.float32)
                np.testing.assert_array_equal(outputs[0], raw_out)


if __name__ == "__main__":
    unittest.main()
