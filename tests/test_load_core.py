from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

from loader.load_core import (  # noqa: E402
    InferenceResult,
    LoadCore,
    ModelState,
    _infer_layout_from_shape,
)
from loader.backends.qualcomm import LoadQCOM  # noqa: E402
from processing.processing_core import ProcessingCore  # noqa: E402


class _MockBackend(LoadCore):
    default_input_layout: str | None = None
    expects_batch_dim: bool = True

    def __init__(
        self,
        config_path: str,
        processing: type[ProcessingCore] | None = None,
        native_outputs: dict[str, tuple[int, ...]] | None = None,
        infer_fn: Any = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._native_outputs = (
            {"out_a": (1, 4), "out_b": (1, 2)}
            if native_outputs is None
            else native_outputs
        )
        self._infer_fn = infer_fn
        self.last_infer_input: Any = None
        self.release_calls = 0

    def _load_model(self) -> None:
        pass

    def _load_io_details(self) -> None:
        self.input_details = {"input": (1, 3, 2, 2)}
        self.output_details = dict(self._native_outputs)

    def _infer(self, x: Any) -> Any:
        self.last_infer_input = x
        if self._infer_fn is not None:
            return self._infer_fn(x)
        return x

    def _release_resources(self) -> None:
        self.release_calls += 1


class _NHWCNoBatchBackend(_MockBackend):
    default_input_layout = "NHWC"
    expects_batch_dim = False

    def _load_io_details(self) -> None:
        self.input_details = {"input": (2, 2, 3)}
        self.output_details = dict(self._native_outputs)


class _NCHWBackend(_MockBackend):
    default_input_layout = "NCHW"
    expects_batch_dim = True


class _RecordingProcessing(ProcessingCore):
    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        self.postprocess_received: Any = None

    def preprocess(self, x: Any) -> Any:
        return x

    def postprocess(self, x: Any) -> Any:
        self.postprocess_received = x
        return x


class TestLoadCoreAdaptation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, cfg: dict[str, Any] | None = None) -> str:
        path = self.tmp_path / "config.json"
        path.write_text(json.dumps(cfg or {}), encoding="utf-8")
        return str(path)

    def test_backward_compatibility_omitted_options(self) -> None:
        cfg_path = self._write_config()
        arr = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)
        non_array = {"frame": [1, 2, 3]}

        backend = _MockBackend(cfg_path)
        backend.load()
        try:
            out_arr = backend.run(arr)
            self.assertIs(out_arr, arr)
            self.assertIs(backend.last_infer_input, arr)

            out_other = backend.run(non_array)
            self.assertIs(out_other, non_array)
            self.assertIs(backend.last_infer_input, non_array)
        finally:
            backend.close()

    def test_nchw_to_nhwc_and_nhwc_to_nchw_4d_and_3d(self) -> None:
        # 4D NCHW -> NHWC
        nchw_4d = np.arange(2 * 3 * 4, dtype=np.float32).reshape(1, 3, 2, 4)
        expected_nhwc_4d = np.transpose(nchw_4d, (0, 2, 3, 1))
        cfg_nchw_to_nhwc = self._write_config(
            {"input_layout": "nchw", "target_input_layout": "NHWC"}
        )
        backend = _MockBackend(cfg_nchw_to_nhwc)
        backend.load()
        out = backend.run(nchw_4d)
        self.assertEqual(out.shape, (1, 2, 4, 3))
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out, expected_nhwc_4d)
        backend.close()

        # 3D NCHW -> NHWC
        nchw_3d = nchw_4d[0]
        expected_nhwc_3d = np.transpose(nchw_3d, (1, 2, 0))
        backend = _MockBackend(cfg_nchw_to_nhwc)
        backend.load()
        out_3d = backend.run(nchw_3d)
        self.assertEqual(out_3d.shape, (2, 4, 3))
        self.assertTrue(out_3d.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out_3d, expected_nhwc_3d)
        backend.close()

        # 4D NHWC -> NCHW
        nhwc_4d = expected_nhwc_4d.copy()
        cfg_nhwc_to_nchw = self._write_config(
            {"input_layout": "NHWC", "target_input_layout": "nchw"}
        )
        backend = _MockBackend(cfg_nhwc_to_nchw)
        backend.load()
        out_back = backend.run(nhwc_4d)
        self.assertEqual(out_back.shape, (1, 3, 2, 4))
        self.assertTrue(out_back.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out_back, nchw_4d)
        backend.close()

        # 3D NHWC -> NCHW
        nhwc_3d = expected_nhwc_3d.copy()
        backend = _MockBackend(cfg_nhwc_to_nchw)
        backend.load()
        out_3d_back = backend.run(nhwc_3d)
        self.assertEqual(out_3d_back.shape, (3, 2, 4))
        self.assertTrue(out_3d_back.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out_3d_back, nchw_3d)
        backend.close()

        # Unsupported rank (e.g. 2D) raises ValueError
        backend = _MockBackend(cfg_nchw_to_nhwc)
        backend.load()
        with self.assertRaises(ValueError):
            backend.run(np.zeros((2, 3), dtype=np.float32))
        backend.close()

    def test_expects_batch_dim_false_squeezes_after_transpose(self) -> None:
        cfg_path = self._write_config({"input_layout": "NCHW"})
        nchw = np.arange(1 * 3 * 2 * 4, dtype=np.float32).reshape(1, 3, 2, 4)
        expected = np.transpose(nchw, (0, 2, 3, 1))[0]

        backend = _NHWCNoBatchBackend(cfg_path)
        backend.load()
        out = backend.run(nchw)
        self.assertEqual(out.shape, (2, 4, 3))
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out, expected)
        backend.close()

    def test_target_input_layout_overrides_backend_default(self) -> None:
        # _NCHWBackend defaults to NCHW, but target_input_layout overrides to NHWC
        cfg_path = self._write_config(
            {"input_layout": "NCHW", "target_input_layout": "NHWC"}
        )
        nchw = np.arange(1 * 3 * 2 * 2, dtype=np.float32).reshape(1, 3, 2, 2)

        backend = _NCHWBackend(cfg_path)
        backend.load()
        out = backend.run(nchw)
        self.assertEqual(out.shape, (1, 2, 2, 3))
        np.testing.assert_array_equal(out, np.transpose(nchw, (0, 2, 3, 1)))
        backend.close()

    def test_output_order_permutes_outputs_and_reorders_output_details(self) -> None:
        cfg_path = self._write_config({"output_order": ["boxes", "scores", "classes"]})
        native_outputs = {
            "scores": (1, 10),
            "classes": (1, 10),
            "boxes": (1, 10, 4),
        }
        raw_outputs = [
            np.array([0.9], dtype=np.float32),
            np.array([1], dtype=np.int64),
            np.array([[0, 1, 2, 3]], dtype=np.float32),
        ]

        backend = _MockBackend(
            cfg_path,
            processing=_RecordingProcessing,
            native_outputs=native_outputs,
            infer_fn=lambda _x: list(raw_outputs),
        )
        backend.load()

        self.assertEqual(
            list(backend.output_details.keys()),
            ["boxes", "scores", "classes"],
        )
        self.assertEqual(
            backend.output_details,
            {"boxes": (1, 10, 4), "scores": (1, 10), "classes": (1, 10)},
        )

        result = backend.run(np.zeros((1, 3, 2, 2), dtype=np.float32))
        self.assertIs(result, backend.processing.postprocess_received)
        self.assertEqual(len(result), 3)
        np.testing.assert_array_equal(result[0], raw_outputs[2])
        np.testing.assert_array_equal(result[1], raw_outputs[0])
        np.testing.assert_array_equal(result[2], raw_outputs[1])

        backend.close()
        self.assertIsNone(backend._output_permutation)

    def test_validation_errors(self) -> None:
        bad_init_configs: list[dict[str, Any]] = [
            {"input_layout": "CHW"},
            {"input_layout": 123},
            {"target_input_layout": "INVALID"},
            {"target_input_layout": True},
            {"output_order": []},
            {"output_order": "out_a"},
            {"output_order": ["out_a", 42]},
            {"output_order": ["out_a", "out_a"]},
        ]
        for cfg in bad_init_configs:
            with self.subTest(init_cfg=cfg):
                cfg_path = self._write_config(cfg)
                with self.assertRaises(ValueError):
                    _MockBackend(cfg_path)

        # Mismatched output_order against output_details
        for bad_order in (
            ["out_a"],  # missing out_b
            ["out_a", "out_b", "out_c"],  # unknown out_c
            ["out_a", "unknown"],  # missing + unknown
        ):
            with self.subTest(mismatch_order=bad_order):
                cfg_path = self._write_config({"output_order": bad_order})
                backend = _MockBackend(cfg_path)
                with self.assertRaises(ValueError):
                    backend.load()

        # Empty output_details with output_order
        cfg_path = self._write_config({"output_order": ["out_a"]})
        backend = _MockBackend(cfg_path, native_outputs={})
        with self.assertRaises(ValueError):
            backend.load()

    def test_backend_class_defaults(self) -> None:
        self.assertIsNone(LoadCore.default_input_layout)
        self.assertTrue(LoadCore.expects_batch_dim)
        self.assertIsNone(LoadQCOM.default_input_layout)
        self.assertTrue(LoadQCOM.expects_batch_dim)

        if "onnxruntime" not in sys.modules:
            sys.modules["onnxruntime"] = types.ModuleType("onnxruntime")
        from loader.backends.onnx import LoadONNX

        self.assertEqual(LoadONNX.default_input_layout, "NCHW")
        self.assertTrue(LoadONNX.expects_batch_dim)


class _ScaleAndSumProcessing(ProcessingCore):
    def preprocess(self, x: Any) -> Any:
        return x * 2

    def postprocess(self, x: Any) -> Any:
        return [arr + 10 for arr in x]


class TestLoadCoreContextAndBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, cfg: dict[str, Any] | None = None) -> str:
        path = self.tmp_path / "config.json"
        path.write_text(json.dumps(cfg or {}), encoding="utf-8")
        return str(path)

    def test_context_manager_normal_lifecycle(self) -> None:
        cfg_path = self._write_config()
        backend = _MockBackend(cfg_path)
        self.assertEqual(backend._state, ModelState.CREATED)

        with backend as active:
            self.assertIs(active, backend)
            self.assertEqual(backend._state, ModelState.LOADED)
            self.assertEqual(backend.release_calls, 0)

        self.assertEqual(backend._state, ModelState.CLOSED)
        self.assertEqual(backend.release_calls, 1)

    def test_context_manager_exception_safety(self) -> None:
        cfg_path = self._write_config()
        backend = _MockBackend(cfg_path)

        with self.assertRaisesRegex(ValueError, "boom"):
            with backend:
                self.assertEqual(backend._state, ModelState.LOADED)
                raise ValueError("boom")

        self.assertEqual(backend._state, ModelState.CLOSED)
        self.assertEqual(backend.release_calls, 1)

    def test_context_manager_edge_cases(self) -> None:
        # Entering an already-loaded model works and closes it on exit
        cfg_path = self._write_config()
        backend = _MockBackend(cfg_path)
        backend.load()
        with backend as active:
            self.assertIs(active, backend)
            self.assertEqual(backend._state, ModelState.LOADED)
        self.assertEqual(backend._state, ModelState.CLOSED)
        self.assertEqual(backend.release_calls, 1)

        # Entering a CLOSED model raises RuntimeError
        with self.assertRaises(RuntimeError):
            with backend:
                pass

        # Manually calling close() inside the with block does not raise on exit
        backend2 = _MockBackend(cfg_path)
        with backend2:
            backend2.close()
            self.assertEqual(backend2._state, ModelState.CLOSED)
        self.assertEqual(backend2._state, ModelState.CLOSED)
        self.assertEqual(backend2.release_calls, 1)

    def test_run_with_details_outputs_and_timings(self) -> None:
        cfg_path = self._write_config({"output_order": ["out_b", "out_a"]})
        native_outputs = {"out_a": (1, 2), "out_b": (1, 2)}

        def _fake_infer(x: np.ndarray) -> list[np.ndarray]:
            return [x + 1, x + 2]

        backend = _MockBackend(
            cfg_path,
            processing=_ScaleAndSumProcessing,
            native_outputs=native_outputs,
            infer_fn=_fake_infer,
        )
        inp = np.array([1.0, 2.0], dtype=np.float32)

        with backend:
            result = backend.run_with_details(inp)
            self.assertIsInstance(result, InferenceResult)

            # Raw outputs reflect output_order ([out_b, out_a] -> [x+2, x+1]) before postprocess
            self.assertEqual(len(result.raw_outputs), 2)
            np.testing.assert_array_equal(result.raw_outputs[0], inp * 2 + 2)
            np.testing.assert_array_equal(result.raw_outputs[1], inp * 2 + 1)

            # Final output reflects postprocess(raw_outputs)
            self.assertEqual(len(result.output), 2)
            np.testing.assert_array_equal(result.output[0], inp * 2 + 12)
            np.testing.assert_array_equal(result.output[1], inp * 2 + 11)

            # Timings keys and invariants
            self.assertEqual(
                set(result.timings.keys()),
                {"preprocess_ms", "infer_ms", "postprocess_ms", "total_ms"},
            )
            for value in result.timings.values():
                self.assertIsInstance(value, float)
                self.assertGreaterEqual(value, 0.0)

            stage_sum = (
                result.timings["preprocess_ms"]
                + result.timings["infer_ms"]
                + result.timings["postprocess_ms"]
            )
            self.assertAlmostEqual(result.timings["total_ms"], stage_sum, places=6)

            # run() remains backward-compatible and returns only postprocessed output
            run_out = backend.run(inp)
            self.assertEqual(len(run_out), 2)
            np.testing.assert_array_equal(run_out[0], result.output[0])
            np.testing.assert_array_equal(run_out[1], result.output[1])

    def test_run_with_details_state_guards(self) -> None:
        cfg_path = self._write_config()
        backend = _MockBackend(cfg_path)
        x = np.zeros((1,), dtype=np.float32)

        with self.assertRaisesRegex(RuntimeError, "CREATED"):
            backend.run_with_details(x)

        backend.load()
        backend.close()

        with self.assertRaisesRegex(RuntimeError, "CLOSED"):
            backend.run_with_details(x)


class _NCHWEmittingProcessing(ProcessingCore):
    output_layout: str | None = "NCHW"

    def preprocess(self, x: Any) -> Any:
        return x

    def postprocess(self, x: Any) -> Any:
        return x


class TestAutoLayoutInference(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_config(self, extra: dict[str, Any] | None = None) -> str:
        cfg: dict[str, Any] = {"model_path": "model.bin"}
        if extra:
            cfg.update(extra)
        p = self.tmp_path / "cfg.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return str(p)

    def test_infer_layout_from_shape_cases(self) -> None:
        self.assertEqual(_infer_layout_from_shape((1, 3, 640, 640)), "NCHW")
        self.assertEqual(_infer_layout_from_shape((None, 3, 224, 224)), "NCHW")
        self.assertEqual(_infer_layout_from_shape((-1, 1, 28, 28)), "NCHW")
        self.assertEqual(_infer_layout_from_shape(("batch", 4, 128, 128)), "NCHW")
        self.assertEqual(_infer_layout_from_shape((3, 640, 640)), "NCHW")

        self.assertEqual(_infer_layout_from_shape((1, 640, 640, 3)), "NHWC")
        self.assertEqual(_infer_layout_from_shape((None, 224, 224, 3)), "NHWC")
        self.assertEqual(_infer_layout_from_shape((-1, 28, 28, 1)), "NHWC")
        self.assertEqual(_infer_layout_from_shape(("batch", 128, 128, 4)), "NHWC")
        self.assertEqual(_infer_layout_from_shape((640, 640, 3)), "NHWC")

        self.assertIsNone(_infer_layout_from_shape((1, 3, 3, 3)))
        self.assertIsNone(_infer_layout_from_shape((1, 16, 16, 16)))
        self.assertIsNone(_infer_layout_from_shape((1, 512)))
        self.assertIsNone(_infer_layout_from_shape((1, 3, -1, 640)))
        self.assertIsNone(_infer_layout_from_shape((1, 2, 3, 4, 5)))

    def test_auto_transposes_without_config_layout_fields(self) -> None:
        cfg_path = self._write_config()

        class _NHWCHailoLike(_MockBackend):
            default_input_layout = None
            expects_batch_dim = False

            def _load_io_details(self) -> None:
                self.input_details = {"input": (640, 640, 3)}
                self.output_details = dict(self._native_outputs)

        backend = _NHWCHailoLike(cfg_path, processing=_NCHWEmittingProcessing)
        with backend:
            x_nchw = np.zeros((1, 3, 640, 640), dtype=np.uint8)
            backend.run(x_nchw)
            self.assertEqual(backend.last_infer_input.shape, (640, 640, 3))

    def test_inferred_layout_overrides_default_input_layout(self) -> None:
        cfg_path = self._write_config()

        # Even if default_input_layout is "NCHW" (like ONNX), an NHWC input_details wins
        class _NHWCOnnxLike(_MockBackend):
            default_input_layout = "NCHW"
            expects_batch_dim = True

            def _load_io_details(self) -> None:
                self.input_details = {"images": (1, 640, 640, 3)}
                self.output_details = dict(self._native_outputs)

        backend = _NHWCOnnxLike(cfg_path, processing=_NCHWEmittingProcessing)
        with backend:
            x_nchw = np.zeros((1, 3, 640, 640), dtype=np.float32)
            backend.run(x_nchw)
            self.assertEqual(backend.last_infer_input.shape, (1, 640, 640, 3))

    def test_empty_processing_never_auto_transposes(self) -> None:
        cfg_path = self._write_config()

        class _NHWCModel(_MockBackend):
            default_input_layout = "NHWC"

            def _load_io_details(self) -> None:
                self.input_details = {"images": (1, 640, 640, 3)}
                self.output_details = dict(self._native_outputs)

        backend = _NHWCModel(cfg_path, processing=None)
        with backend:
            raw = np.zeros((1, 3, 10, 12), dtype=np.float32)
            backend.run(raw)
            self.assertEqual(backend.last_infer_input.shape, (1, 3, 10, 12))

    def test_explicit_config_overrides_processing_and_inferred_layout(self) -> None:
        cfg_path = self._write_config(
            {"input_layout": "NHWC", "target_input_layout": "NCHW"}
        )

        class _NHWCModel(_MockBackend):
            default_input_layout = "NHWC"

            def _load_io_details(self) -> None:
                self.input_details = {"images": (1, 640, 640, 3)}
                self.output_details = dict(self._native_outputs)

        backend = _NHWCModel(cfg_path, processing=_NCHWEmittingProcessing)
        with backend:
            x_nhwc = np.zeros((1, 8, 10, 3), dtype=np.float32)
            backend.run(x_nhwc)
            self.assertEqual(backend.last_infer_input.shape, (1, 3, 8, 10))


if __name__ == "__main__":
    unittest.main()
