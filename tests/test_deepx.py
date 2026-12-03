from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

from loader import load_model  # noqa: E402
from loader.backends.deepx import LoadDeepX  # noqa: E402


class _FakeInferenceOption:
    def __init__(self) -> None:
        self.use_ort: bool | None = None
        self.devices: list[int] | None = None
        self.buffer_count: int | None = None

    def set_use_ort(self, val: bool) -> None:
        self.use_ort = val

    def set_devices(self, val: list[int]) -> None:
        self.devices = val

    def set_buffer_count(self, val: int) -> None:
        self.buffer_count = val


class _FakeEngine:
    def __init__(
        self,
        model_path: str,
        option: Any = None,
        *,
        multi_input: bool = False,
        input_infos: list[Any] | None = None,
        output_infos: list[Any] | None = None,
        outputs: list[np.ndarray] | None = None,
        expose_getters: bool = True,
    ) -> None:
        self.model_path = model_path
        self.option = option
        self._multi_input = multi_input
        self._input_infos = input_infos
        self._output_infos = output_infos
        self._outputs = outputs
        self.last_run_inputs: list[np.ndarray] | None = None
        self.last_input_contiguous: bool | None = None

        if expose_getters:
            self.get_input_tensors_info = self._get_inputs  # type: ignore[method-assign]
            self.get_output_tensors_info = self._get_outputs  # type: ignore[method-assign]

    def is_multi_input_model(self) -> bool:
        return self._multi_input

    def _get_inputs(self) -> list[Any]:
        return self._input_infos or []

    def _get_outputs(self) -> list[Any]:
        return self._output_infos or []

    def run(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        self.last_run_inputs = inputs
        self.last_input_contiguous = bool(inputs[0].flags["C_CONTIGUOUS"])
        if self._outputs is None:
            return []
        return self._outputs


def _make_fake_dx_engine(engine_factory: Any) -> types.ModuleType:
    mod = types.ModuleType("dx_engine")
    mod.InferenceEngine = engine_factory  # type: ignore[attr-defined]
    mod.InferenceOption = _FakeInferenceOption  # type: ignore[attr-defined]
    return mod


class TestLoadDeepX(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.dxnn_path = self.tmp_path / "model.dxnn"
        self.dxnn_path.write_bytes(b"fake-dxnn")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, extra: dict[str, Any] | None = None) -> str:
        cfg: dict[str, Any] = {"model_path": str(self.dxnn_path)}
        if extra:
            cfg.update(extra)
        path = self.tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(path)

    def test_happy_path_lifecycle_and_options(self) -> None:
        internal_out = np.array([[1.0, 2.0]], dtype=np.float32)
        created_engines: list[_FakeEngine] = []

        def _factory(path: str, option: Any = None) -> _FakeEngine:
            eng = _FakeEngine(
                path,
                option,
                input_infos=[
                    types.SimpleNamespace(name="images", shape=[1, 4, 4, 3], dtype="uint8")
                ],
                output_infos=[
                    {"name": "logits", "shape": [1, 2], "type": "float32"}
                ],
                outputs=[internal_out],
            )
            created_engines.append(eng)
            return eng

        cfg_path = self._write_config(
            {"use_ort": True, "devices": [0, 1], "buffer_count": 4}
        )
        fake_mod = _make_fake_dx_engine(_factory)

        non_contig = np.asfortranarray(np.ones((1, 4, 4, 3), dtype=np.float32))
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])

        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            loader = LoadDeepX(cfg_path)
            with loader as model:
                self.assertEqual(model.input_details, {"images": (1, 4, 4, 3)})
                self.assertEqual(model.output_details, {"logits": (1, 2)})
                self.assertEqual(model.input_dtypes, {"images": "uint8"})
                self.assertEqual(model.output_dtypes, {"logits": "float32"})

                eng = created_engines[0]
                self.assertIsNotNone(eng.option)
                self.assertTrue(eng.option.use_ort)
                self.assertEqual(eng.option.devices, [0, 1])
                self.assertEqual(eng.option.buffer_count, 4)

                outputs = model.run(non_contig)
                self.assertTrue(eng.last_input_contiguous)
                assert eng.last_run_inputs is not None
                self.assertEqual(eng.last_run_inputs[0].dtype, np.uint8)
                self.assertEqual(len(outputs), 1)
                np.testing.assert_array_equal(outputs[0], internal_out)

                # Returned array must be a copy so mutating it does not mutate internal buffer
                outputs[0][0, 0] = 999.0
                self.assertEqual(internal_out[0, 0], 1.0)

            self.assertIsNone(loader._engine)
            self.assertEqual(loader.input_details, {})
            self.assertEqual(loader.output_details, {})

    def test_validation_errors_and_shape_mismatch(self) -> None:
        # Invalid config fields in __init__
        for bad_extra in (
            {"input_dtype": "float16"},
            {"input_dtype": 32},
            {"use_ort": "yes"},
            {"devices": []},
            {"devices": [-1]},
            {"devices": [True]},
            {"buffer_count": 0},
            {"buffer_count": True},
        ):
            with self.subTest(bad_extra=bad_extra):
                cfg_path = self._write_config(bad_extra)
                with self.assertRaises(ValueError):
                    LoadDeepX(cfg_path)

        # Wrong extension
        hef_file = self.tmp_path / "wrong.hef"
        hef_file.write_bytes(b"hef")
        with self.assertRaises(ValueError):
            LoadDeepX(self._write_config({"model_path": str(hef_file)})).load()

        # Missing file
        with self.assertRaises(FileNotFoundError):
            LoadDeepX(
                self._write_config({"model_path": str(self.tmp_path / "missing.dxnn")})
            ).load()

        # Input shape mismatch
        fake_mod = _make_fake_dx_engine(
            lambda p, o=None: _FakeEngine(
                p,
                o,
                input_infos=[{"name": "x", "shape": [1, 3, 4, 4], "dtype": "float32"}],
                output_infos=[{"name": "y", "shape": [1, 2], "dtype": "float32"}],
                outputs=[np.zeros((1, 2), dtype=np.float32)],
            )
        )
        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            with LoadDeepX(self._write_config()) as model:
                with self.assertRaises(ValueError):
                    model.run(np.zeros((1, 3, 8, 8), dtype=np.float32))

    def test_multi_input_raises_not_implemented_and_cleans_up(self) -> None:
        fake_mod = _make_fake_dx_engine(
            lambda p, o=None: _FakeEngine(p, o, multi_input=True)
        )
        loader = LoadDeepX(self._write_config())
        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            with self.assertRaises(NotImplementedError):
                loader.load()
        self.assertIsNone(loader._engine)

    def test_config_input_dtype_override_casts_input(self) -> None:
        engines: list[_FakeEngine] = []

        def _factory(path: str, option: Any = None) -> _FakeEngine:
            eng = _FakeEngine(
                path,
                option,
                input_infos=[{"name": "x", "shape": [1, 2], "dtype": "uint8"}],
                output_infos=[{"name": "y", "shape": [1, 2], "dtype": "float32"}],
                outputs=[np.zeros((1, 2), dtype=np.float32)],
            )
            engines.append(eng)
            return eng

        cfg_path = self._write_config({"input_dtype": "INT8"})
        fake_mod = _make_fake_dx_engine(_factory)

        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            with LoadDeepX(cfg_path) as model:
                model.run(np.array([[1.0, 2.0]], dtype=np.float32))
                assert engines[0].last_run_inputs is not None
                self.assertEqual(engines[0].last_run_inputs[0].dtype, np.int8)

    def test_config_io_details_fallback_when_getters_absent(self) -> None:
        fake_mod = _make_fake_dx_engine(
            lambda p, o=None: _FakeEngine(
                p,
                o,
                expose_getters=False,
                outputs=[np.ones((1, 5), dtype=np.float32)],
            )
        )
        cfg_path = self._write_config(
            {
                "input_details": {"in0": [1, 3, 4, 4]},
                "output_details": {"out0": [1, 5]},
            }
        )
        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            with LoadDeepX(cfg_path) as model:
                self.assertEqual(model.input_details, {"in0": (1, 3, 4, 4)})
                self.assertEqual(model.output_details, {"out0": (1, 5)})
                out = model.run(np.zeros((1, 3, 4, 4), dtype=np.float32))
                self.assertEqual(out[0].shape, (1, 5))

    def test_layout_adaptation_and_output_order_integration(self) -> None:
        engines: list[_FakeEngine] = []
        out_a = np.array([[1.0]], dtype=np.float32)
        out_b = np.array([[2.0]], dtype=np.float32)

        def _factory(path: str, option: Any = None) -> _FakeEngine:
            eng = _FakeEngine(
                path,
                option,
                input_infos=[{"name": "img", "shape": [1, 2, 4, 3], "dtype": "float32"}],
                output_infos=[
                    {"name": "head_a", "shape": [1, 1], "dtype": "float32"},
                    {"name": "head_b", "shape": [1, 1], "dtype": "float32"},
                ],
                outputs=[out_a, out_b],
            )
            engines.append(eng)
            return eng

        cfg_path = self._write_config(
            {
                "input_layout": "NCHW",
                "target_input_layout": "NHWC",
                "output_order": ["head_b", "head_a"],
            }
        )
        fake_mod = _make_fake_dx_engine(_factory)
        nchw = np.arange(1 * 3 * 2 * 4, dtype=np.float32).reshape(1, 3, 2, 4)

        with patch.dict(sys.modules, {"dx_engine": fake_mod}):
            with LoadDeepX(cfg_path) as model:
                self.assertEqual(list(model.output_details.keys()), ["head_b", "head_a"])
                outputs = model.run(nchw)
                assert engines[0].last_run_inputs is not None
                self.assertEqual(engines[0].last_run_inputs[0].shape, (1, 2, 4, 3))
                np.testing.assert_array_equal(outputs[0], out_b)
                np.testing.assert_array_equal(outputs[1], out_a)

    def test_registry_autodetects_dxnn_and_backend_override(self) -> None:
        cfg_dxnn = self._write_config()
        model = load_model(cfg_dxnn)
        self.assertIsInstance(model, LoadDeepX)

        cfg_override = self._write_config(
            {"model_path": str(self.tmp_path / "custom.bin"), "backend": "deepx"}
        )
        model2 = load_model(cfg_override)
        self.assertIsInstance(model2, LoadDeepX)


if __name__ == "__main__":
    unittest.main()
