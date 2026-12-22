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

from benchmark.config import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkSettings,
    DatasetConfig,
    DelegateConfig,
    ModelConfig,
    OutputConfig,
    ProcessingConfig,
    TelemetryConfig,
    load_benchmark_config,
)
from benchmark.core import BenchmarkCore, BenchmarkState, SyntheticBenchmark  # noqa: E402
from benchmark.report import (  # noqa: E402
    BenchmarkReport,
    LatencyMetrics,
    SoakMetrics,
    format_summary_table,
)
from loader.load_core import LoadCore, ModelState  # noqa: E402
import main as cli_main  # noqa: E402
from processing.processing_core import ProcessingCore  # noqa: E402
from telemetry.base import TelemetryCollector, TelemetrySample  # noqa: E402


class _DummyLoadModel(LoadCore):
    def __init__(
        self,
        config_path: str,
        processing: type[ProcessingCore] | None = None,
        input_details: dict[str, Any] | None = None,
        input_dtype: np.dtype[Any] | type[Any] | None = None,
        fail_on_run: bool = False,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._custom_input_details = input_details or {"images": (None, 3, 8, 8)}
        self.input_dtype = np.dtype(input_dtype) if input_dtype is not None else np.dtype(np.float32)
        self._fail_on_run = fail_on_run
        self.run_inputs: list[Any] = []
        self.released = False

    def _load_model(self) -> None:
        pass

    def _load_io_details(self) -> None:
        self.input_details = dict(self._custom_input_details)
        self.output_details = {"logits": (1, 10)}

    def _infer(self, x: Any) -> list[np.ndarray]:
        if self._fail_on_run:
            raise RuntimeError("inference exploded")
        self.run_inputs.append(x)
        return [np.zeros((1, 10), dtype=np.float32)]

    def _release_resources(self) -> None:
        self.released = True


class _DummyTelemetry(TelemetryCollector):
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self._counter = 0

    def start(self) -> None:
        self.started = True

    def sample(self) -> TelemetrySample | None:
        self._counter += 1
        return TelemetrySample(
            timestamp=float(self._counter),
            power_w=4.0 + self._counter,
            temp_c=40.0 + self._counter,
        )

    def stop(self) -> list[TelemetrySample]:
        self.stopped = True
        return []


class _FakeImageProcessing(ProcessingCore):
    def preprocess(self, x: Any) -> Any:
        # Expects HWC uint8 image; returns NCHW float32
        arr = np.asarray(x, dtype=np.float32)
        return np.transpose(arr, (2, 0, 1))[None, ...]

    def postprocess(self, x: Any) -> Any:
        return x


class _DatasetBackedBenchmark(BenchmarkCore):
    def __init__(self, config: BenchmarkConfig) -> None:
        super().__init__(config)
        self.setup_task_calls = 0

    def _setup_task(self) -> None:
        self.setup_task_calls += 1

    def _evaluate_accuracy(self) -> dict[str, float]:
        return {"mAP50": 0.75, "mAP50_95": 0.52}


class TestBenchmarkCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _make_config(
        self,
        modes: list[str] | None = None,
        processing_name: str = "none",
        processing_params: dict[str, Any] | None = None,
        soak_duration_s: float = 0.05,
    ) -> BenchmarkConfig:
        return BenchmarkConfig(
            run_name="unit_bench",
            model=ModelConfig(path=str(self.tmp_path / "model.onnx")),
            processing=ProcessingConfig(
                name=processing_name,
                params=processing_params or {},
            ),
            dataset=DatasetConfig(format="synthetic"),
            benchmark=BenchmarkSettings(
                modes=modes or ["latency", "soak"],
                warmup_runs=2,
                latency_runs=5,
                soak_duration_s=soak_duration_s,
                seed=123,
            ),
            telemetry=TelemetryConfig(enabled=True, source="auto", interval_ms=1),
            output=OutputConfig(dir=str(self.tmp_path / "results")),
        )

    def test_synthetic_benchmark_end_to_end_and_report_files(self) -> None:
        cfg = self._make_config(modes=["latency", "soak"], soak_duration_s=0.05)
        dummy_model_holder: list[_DummyLoadModel] = []
        dummy_tel = _DummyTelemetry()

        def _fake_load_model(config_path: str, processing: Any = None) -> _DummyLoadModel:
            m = _DummyLoadModel(config_path, processing=processing)
            dummy_model_holder.append(m)
            return m

        with (
            patch("benchmark.core.load_model", side_effect=_fake_load_model),
            patch("benchmark.core.create_telemetry_collector", return_value=dummy_tel),
        ):
            bench = SyntheticBenchmark(cfg)
            report = bench.run()

        self.assertIsInstance(report, BenchmarkReport)
        self.assertEqual(report.run_name, "unit_bench")
        self.assertEqual(report.model["backend"], "_DummyLoadModel")

        # Latency metrics
        self.assertIsNotNone(report.latency)
        assert report.latency is not None
        self.assertIsInstance(report.latency, LatencyMetrics)
        self.assertEqual(report.latency.runs, 5)
        self.assertGreater(report.latency.fps, 0.0)
        self.assertLessEqual(report.latency.min_ms, report.latency.p50_ms)
        self.assertLessEqual(report.latency.p50_ms, report.latency.p95_ms)
        self.assertLessEqual(report.latency.p95_ms, report.latency.p99_ms)
        self.assertLessEqual(report.latency.p99_ms, report.latency.max_ms)

        # Soak metrics + telemetry
        self.assertIsNotNone(report.soak)
        assert report.soak is not None
        self.assertIsInstance(report.soak, SoakMetrics)
        self.assertGreater(report.soak.total_frames, 0)
        self.assertGreater(report.soak.fps, 0.0)
        self.assertTrue(dummy_tel.started)
        self.assertTrue(dummy_tel.stopped)
        self.assertIsNotNone(report.soak.avg_temp_c)
        self.assertIsNotNone(report.soak.avg_power_w)
        self.assertIsNotNone(report.soak.fps_per_watt)
        self.assertAlmostEqual(
            report.soak.fps_per_watt,  # type: ignore[arg-type]
            report.soak.fps / report.soak.avg_power_w,  # type: ignore[operator]
            places=6,
        )

        # Report files written and summary formatted
        report_json = Path(cfg.output.dir) / report.run_id / "report.json"
        resolved_yaml = Path(cfg.output.dir) / report.run_id / "resolved_config.yaml"
        self.assertTrue(report_json.is_file())
        self.assertTrue(resolved_yaml.is_file())
        loaded_json = json.loads(report_json.read_text(encoding="utf-8"))
        self.assertEqual(loaded_json["run_id"], report.run_id)

        summary = format_summary_table(report)
        self.assertIn("Latency (5 runs):", summary)
        self.assertIn("Soak (", summary)

        # Teardown ran
        self.assertEqual(bench._state, BenchmarkState.CLOSED)
        self.assertTrue(dummy_model_holder[0].released)
        self.assertEqual(dummy_model_holder[0]._state, ModelState.CLOSED)

    def test_synthetic_input_generation_none_vs_processing(self) -> None:
        # 1. processing.name == "none" -> raw tensor with dynamic dim replaced by 1
        cfg_none = self._make_config(modes=["latency"])
        models_none: list[_DummyLoadModel] = []

        def _load_uint8(config_path: str, processing: Any = None) -> _DummyLoadModel:
            m = _DummyLoadModel(
                config_path,
                processing=processing,
                input_details={"images": ("batch", 16, 16, 3)},
                input_dtype=np.uint8,
            )
            models_none.append(m)
            return m

        with patch("benchmark.core.load_model", side_effect=_load_uint8):
            SyntheticBenchmark(cfg_none).run()

        sample_none = models_none[0].run_inputs[0]
        self.assertEqual(sample_none.shape, (1, 16, 16, 3))
        self.assertEqual(sample_none.dtype, np.uint8)

        # 2. Active ProcessingCore -> RGB uint8 image (H, W, 3) from image_size
        cfg_proc = self._make_config(
            modes=["latency"],
            processing_name="fake_proc",
            processing_params={"image_size": [3, 12, 16]},
        )
        models_proc: list[_DummyLoadModel] = []

        def _load_proc(config_path: str, processing: Any = None) -> _DummyLoadModel:
            m = _DummyLoadModel(config_path, processing=processing)
            models_proc.append(m)
            return m

        with (
            patch("benchmark.core.load_model", side_effect=_load_proc),
            patch("benchmark.core.get_processing", return_value=_FakeImageProcessing),
        ):
            SyntheticBenchmark(cfg_proc).run()

        # _FakeImageProcessing converts (12, 16, 3) HWC -> (1, 3, 12, 16) NCHW float32
        sample_proc = models_proc[0].run_inputs[0]
        self.assertEqual(sample_proc.shape, (1, 3, 12, 16))
        self.assertEqual(sample_proc.dtype, np.float32)

    def test_synthetic_accuracy_raises_and_tears_down_cleanly(self) -> None:
        cfg = self._make_config(modes=["accuracy"])
        holder: list[_DummyLoadModel] = []

        def _fake_load(config_path: str, processing: Any = None) -> _DummyLoadModel:
            m = _DummyLoadModel(config_path, processing=processing)
            holder.append(m)
            return m

        with patch("benchmark.core.load_model", side_effect=_fake_load):
            bench = SyntheticBenchmark(cfg)
            with self.assertRaises(ValueError):
                bench.run()

        self.assertEqual(bench._state, BenchmarkState.CLOSED)
        self.assertTrue(holder[0].released)

    def test_custom_benchmark_runs_all_modes_and_skips_setup_task_when_no_accuracy(self) -> None:
        # With accuracy -> _setup_task() called once and accuracy reported
        cfg_all = self._make_config(modes=["latency", "soak", "accuracy"], soak_duration_s=0.02)
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _DummyLoadModel(p, processing=processing),
        ):
            bench_all = _DatasetBackedBenchmark(cfg_all)
            report = bench_all.run()

        self.assertEqual(bench_all.setup_task_calls, 1)
        self.assertEqual(report.accuracy, {"mAP50": 0.75, "mAP50_95": 0.52})

        # Without accuracy -> _setup_task() skipped
        cfg_no_acc = self._make_config(modes=["latency"])
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _DummyLoadModel(p, processing=processing),
        ):
            bench_no_acc = _DatasetBackedBenchmark(cfg_no_acc)
            report2 = bench_no_acc.run()

        self.assertEqual(bench_no_acc.setup_task_calls, 0)
        self.assertIsNone(report2.accuracy)

    def test_exception_during_inference_still_calls_teardown(self) -> None:
        cfg = self._make_config(modes=["soak"], soak_duration_s=1.0)
        cfg = BenchmarkConfig(
            run_name=cfg.run_name,
            model=cfg.model,
            processing=cfg.processing,
            dataset=cfg.dataset,
            benchmark=BenchmarkSettings(
                modes=["soak"],
                warmup_runs=0,
                latency_runs=0,
                soak_duration_s=1.0,
            ),
            telemetry=cfg.telemetry,
            output=cfg.output,
        )
        holder: list[_DummyLoadModel] = []
        dummy_tel = _DummyTelemetry()

        def _failing_load(config_path: str, processing: Any = None) -> _DummyLoadModel:
            m = _DummyLoadModel(config_path, processing=processing, fail_on_run=True)
            holder.append(m)
            return m

        with (
            patch("benchmark.core.load_model", side_effect=_failing_load),
            patch("benchmark.core.create_telemetry_collector", return_value=dummy_tel),
        ):
            bench = SyntheticBenchmark(cfg)
            with self.assertRaisesRegex(RuntimeError, "inference exploded"):
                bench.run()

        self.assertEqual(bench._state, BenchmarkState.CLOSED)
        self.assertTrue(holder[0].released)
        self.assertTrue(dummy_tel.stopped)

    def test_cli_main_end_to_end(self) -> None:
        yaml_path = self.tmp_path / "cli_bench.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "run_name: cli_smoke",
                    f"model:\n  path: {self.tmp_path / 'dummy.onnx'}",
                    "benchmark:",
                    "  modes: [latency]",
                    "  warmup_runs: 1",
                    "  latency_runs: 3",
                    f"output:\n  dir: {self.tmp_path / 'cli_results'}",
                ]
            ),
            encoding="utf-8",
        )

        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _DummyLoadModel(p, processing=processing),
        ):
            exit_code = cli_main.main(["--config", str(yaml_path), "--modes", "latency"])

        self.assertEqual(exit_code, 0)
        reports = list((self.tmp_path / "cli_results").glob("*/report.json"))
        self.assertEqual(len(reports), 1)

    def test_no_progress_cli_flag_and_progress_toggle(self) -> None:
        recorded_calls: list[dict[str, Any]] = []

        class _FakeTqdm:
            def __init__(self, iterable: Any = None, **kwargs: Any) -> None:
                self._iterable = iterable
                recorded_calls.append(kwargs)

            def __iter__(self) -> Any:
                return iter(self._iterable or ())

            def update(self, n: float = 1) -> None:
                pass

            def close(self) -> None:
                pass

        fake_tqdm_mod = types.ModuleType("tqdm")
        fake_tqdm_mod.tqdm = _FakeTqdm  # type: ignore[attr-defined]

        yaml_path = self.tmp_path / "prog_bench.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "run_name: prog_smoke",
                    f"model:\n  path: {self.tmp_path / 'dummy.onnx'}",
                    "benchmark:",
                    "  modes: [latency, soak]",
                    "  warmup_runs: 1",
                    "  latency_runs: 2",
                    "  soak_duration_s: 0.02",
                    f"output:\n  dir: {self.tmp_path / 'prog_results'}",
                ]
            ),
            encoding="utf-8",
        )

        with (
            patch.dict(sys.modules, {"tqdm": fake_tqdm_mod}),
            patch(
                "benchmark.core.load_model",
                side_effect=lambda p, processing=None: _DummyLoadModel(p, processing=processing),
            ),
        ):
            # Default show_progress=True -> disable=False
            cli_main.main(["--config", str(yaml_path)])
            self.assertEqual(
                [(c["desc"], c["disable"]) for c in recorded_calls],
                [("Warmup", False), ("Latency", False), ("Soak", False)],
            )

            recorded_calls.clear()
            # --no-progress -> disable=True
            cli_main.main(["--config", str(yaml_path), "--no-progress"])
            self.assertEqual(
                [(c["desc"], c["disable"]) for c in recorded_calls],
                [("Warmup", True), ("Latency", True), ("Soak", True)],
            )

    def test_nested_delegate_yaml_wires_to_load_tflite_and_surfaces_errors(self) -> None:
        from unittest.mock import MagicMock

        tflite_file = self.tmp_path / "yolov7_tiny_bsp.tflite"
        tflite_file.write_bytes(b"fake-tflite")
        delegate_so = self.tmp_path / "libneutron_delegate.so"
        delegate_so.write_bytes(b"fake-so")

        yaml_path = self.tmp_path / "neutron_bench.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "run_name: neutron_test",
                    "model:",
                    f"  path: {tflite_file}",
                    "delegate:",
                    f"  path: {delegate_so}",
                    "  num_threads: 4",
                    "  options:",
                    "    cache: /tmp/ncache",
                    "benchmark:",
                    "  modes: [latency]",
                    "  warmup_runs: 1",
                    "  latency_runs: 2",
                    "telemetry:",
                    "  enabled: false",
                    "output:",
                    f"  dir: {self.tmp_path / 'out'}",
                ]
            ),
            encoding="utf-8",
        )

        cfg = load_benchmark_config(yaml_path)
        bench = SyntheticBenchmark(cfg)
        loader_dict = bench._build_loader_config_dict()
        self.assertEqual(loader_dict["model_path"], str(tflite_file))
        self.assertEqual(loader_dict["delegate_path"], str(delegate_so))
        self.assertEqual(loader_dict["num_threads"], 4)
        self.assertEqual(loader_dict["delegate_options"], {"cache": "/tmp/ncache"})

        # Explicit backend_options still take precedence if provided
        cfg_override = BenchmarkConfig(
            run_name="override",
            model=ModelConfig(
                path=str(tflite_file),
                backend_options={"delegate_path": "/custom/override.so", "num_threads": 2},
            ),
            delegate=DelegateConfig(path=str(delegate_so), num_threads=4),
        )
        override_dict = SyntheticBenchmark(cfg_override)._build_loader_config_dict()
        self.assertEqual(override_dict["delegate_path"], "/custom/override.so")
        self.assertEqual(override_dict["num_threads"], 2)

        # End-to-end LoadTflite wiring with mocked tflite_runtime
        created_interps: list[Any] = []
        allocate_error: list[Exception | None] = [None]

        class _FakeInterp:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                created_interps.append(self)

            def allocate_tensors(self) -> None:
                if allocate_error[0] is not None:
                    raise allocate_error[0]

            def get_input_details(self) -> list[dict[str, Any]]:
                return [{"name": "images", "index": 0, "shape": [1, 8, 8, 3], "dtype": np.uint8}]

            def get_output_details(self) -> list[dict[str, Any]]:
                return [{"name": "out", "index": 1, "shape": [1, 4], "dtype": np.float32}]

            def set_tensor(self, index: int, value: Any) -> None:
                pass

            def invoke(self) -> None:
                pass

            def get_tensor(self, index: int) -> np.ndarray:
                return np.zeros((1, 4), dtype=np.float32)

        pkg = types.ModuleType("tflite_runtime")
        interp_mod = types.ModuleType("tflite_runtime.interpreter")
        interp_mod.Interpreter = _FakeInterp  # type: ignore[attr-defined]
        interp_mod.load_delegate = MagicMock(return_value="neutron_delegate_obj")  # type: ignore[attr-defined]
        pkg.interpreter = interp_mod  # type: ignore[attr-defined]
        fake_mods = {"tflite_runtime": pkg, "tflite_runtime.interpreter": interp_mod}

        with patch.dict(sys.modules, fake_mods):
            with self.assertLogs(level="INFO") as cm:
                report = SyntheticBenchmark(cfg).run()

        self.assertIsNotNone(report.latency)
        interp_mod.load_delegate.assert_called_once_with(
            str(delegate_so), options={"cache": "/tmp/ncache"}
        )
        self.assertEqual(created_interps[0].kwargs["experimental_delegates"], ["neutron_delegate_obj"])
        self.assertEqual(created_interps[0].kwargs["num_threads"], 4)
        log_output = "\n".join(cm.output)
        self.assertIn(f"delegate_path={delegate_so}", log_output)
        self.assertIn("num_threads=4", log_output)
        self.assertIn(f"Delegate found: {delegate_so}", log_output)
        self.assertIn("Model successfully loaded", log_output)

        # NeutronGraph preparation failure surfaces cleanly in logs and --stream-json error event
        allocate_error[0] = RuntimeError("NeutronGraph preparation failed")
        events: list[dict[str, Any]] = []
        with patch.dict(sys.modules, fake_mods):
            with self.assertLogs(level="ERROR") as err_cm:
                with self.assertRaises(RuntimeError) as err_ctx:
                    SyntheticBenchmark(cfg, on_event=events.append).run()
        self.assertIn("NeutronGraph preparation failed", str(err_ctx.exception))
        self.assertIn("NeutronGraph preparation failed", "\n".join(err_cm.output))
        err_events = [e for e in events if e.get("type") == "error"]
        self.assertEqual(len(err_events), 1)
        self.assertIn("NeutronGraph preparation failed", err_events[0]["message"])

    def test_three_stage_fps_active_and_noop_postprocessing(self) -> None:
        from loader.load_core import InferenceResult

        # 1) Active postprocessing with deterministic timings: pre=5ms, infer=20ms, post=5ms
        cfg_active = BenchmarkConfig(
            run_name="stage_fps_active",
            model=ModelConfig(path=str(self.tmp_path / "m.onnx")),
            processing=ProcessingConfig(name="fake_active"),
            benchmark=BenchmarkSettings(
                modes=["latency"],
                warmup_runs=0,
                latency_runs=3,
                show_progress=False,
            ),
            telemetry=TelemetryConfig(enabled=False),
            output=OutputConfig(dir=str(self.tmp_path / "stage_out")),
        )

        class _TimedMockModel(_DummyLoadModel):
            def __init__(self, config_path: str, processing: Any = None, *, post_ms: float = 5.0) -> None:
                super().__init__(config_path, processing=processing)
                self._post_ms = post_ms

            def _execute_pipeline(self, x: Any) -> InferenceResult:
                return InferenceResult(
                    output=[np.zeros((1, 10), dtype=np.float32)],
                    raw_outputs=[np.zeros((1, 10), dtype=np.float32)],
                    timings={
                        "preprocess_ms": 5.0,
                        "infer_ms": 20.0,
                        "postprocess_ms": self._post_ms,
                        "total_ms": 25.0 + self._post_ms,
                    },
                )

        with (
            patch("benchmark.core.get_processing", return_value=_FakeImageProcessing),
            patch(
                "benchmark.core.load_model",
                side_effect=lambda p, proc=None: _TimedMockModel(p, proc, post_ms=5.0),
            ),
            self.assertLogs("benchmark.core", level="INFO") as cm,
        ):
            report = SyntheticBenchmark(cfg_active).run()

        lat = report.latency
        assert lat is not None
        self.assertAlmostEqual(lat.model_fps, 50.0, places=5)        # 1000 / 20
        self.assertAlmostEqual(lat.postprocess_fps, 200.0, places=5) # 1000 / 5
        self.assertAlmostEqual(lat.combined_fps, 40.0, places=5)     # 1000 / (20 + 5)
        self.assertAlmostEqual(lat.fps, 1000.0 / 30.0, places=5)     # 1000 / 30

        log_text = "\n".join(cm.output)
        self.assertIn(
            "Stage FPS — Model: 50.00 | Postprocess: 200.00 | Combined (Model+Post): 40.00",
            log_text,
        )
        summary_str = format_summary_table(report)
        self.assertIn("Stage FPS (model/post/combined): 50.00 / 200.00 / 40.00", summary_str)

        report_json = json.loads(
            (Path(cfg_active.output.dir) / report.run_id / "report.json").read_text(encoding="utf-8")
        )
        self.assertAlmostEqual(report_json["latency"]["model_fps"], 50.0, places=5)
        self.assertAlmostEqual(report_json["latency"]["postprocess_fps"], 200.0, places=5)
        self.assertAlmostEqual(report_json["latency"]["combined_fps"], 40.0, places=5)

        # 2) No-op postprocessing (EmptyProcessing / postprocess_ms == 0.0)
        cfg_noop = BenchmarkConfig(
            run_name="stage_fps_noop",
            model=ModelConfig(path=str(self.tmp_path / "m.onnx")),
            processing=ProcessingConfig(name="none"),
            benchmark=BenchmarkSettings(
                modes=["latency"],
                warmup_runs=0,
                latency_runs=3,
                show_progress=False,
            ),
            telemetry=TelemetryConfig(enabled=False),
            output=OutputConfig(dir=str(self.tmp_path / "stage_out_noop")),
        )
        with (
            patch(
                "benchmark.core.load_model",
                side_effect=lambda p, proc=None: _TimedMockModel(p, proc, post_ms=0.0),
            ),
            self.assertLogs("benchmark.core", level="INFO") as cm_noop,
        ):
            rep_noop = SyntheticBenchmark(cfg_noop).run()

        lat_noop = rep_noop.latency
        assert lat_noop is not None
        self.assertAlmostEqual(lat_noop.model_fps, 50.0, places=5)
        self.assertIsNone(lat_noop.postprocess_fps)
        self.assertAlmostEqual(lat_noop.combined_fps, 50.0, places=5)
        self.assertIn(
            "Stage FPS — Model: 50.00 | Postprocess: N/A | Combined (Model+Post): 50.00",
            "\n".join(cm_noop.output),
        )
        self.assertIn(
            "Stage FPS (model/post/combined): 50.00 / N/A / 50.00",
            format_summary_table(rep_noop),
        )


if __name__ == "__main__":
    unittest.main()
