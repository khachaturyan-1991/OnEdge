from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

from benchmark.config import (  # noqa: E402
    BenchmarkConfig,
    DatasetConfig,
    DelegateConfig,
    ModelConfig,
    load_benchmark_config,
)


class TestBenchmarkConfig(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_yaml_loading_and_relative_model_path_resolution(self) -> None:
        cfg_dir = self.tmp_path / "configs"
        cfg_dir.mkdir()
        model_file = cfg_dir / "models" / "yolov8n.onnx"
        model_file.parent.mkdir()
        model_file.write_bytes(b"onnx")

        yaml_path = cfg_dir / "bench.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "run_name: yolo_test",
                    "model:",
                    "  path: models/yolov8n.onnx",
                    "  input_layout: NCHW",
                    "  output_order: [boxes, scores]",
                    "processing:",
                    "  name: yolov8",
                    "  params:",
                    "    image_size: [3, 640, 640]",
                    "benchmark:",
                    "  warmup_runs: 5",
                    "  latency_runs: 10",
                    "  soak_duration_s: 1.5",
                    "  seed: 7",
                    "telemetry:",
                    "  enabled: true",
                    "  source: auto",
                    "  interval_ms: 250",
                    "output:",
                    "  dir: ./out_results",
                ]
            ),
            encoding="utf-8",
        )

        cfg = load_benchmark_config(yaml_path)
        self.assertIsInstance(cfg, BenchmarkConfig)
        self.assertEqual(cfg.run_name, "yolo_test")
        self.assertEqual(cfg.model.path, str(model_file.resolve()))
        self.assertEqual(cfg.model.input_layout, "NCHW")
        self.assertEqual(cfg.model.output_order, ["boxes", "scores"])
        self.assertEqual(cfg.processing.name, "yolov8")
        self.assertEqual(cfg.processing.params["image_size"], [3, 640, 640])
        self.assertEqual(cfg.benchmark.modes, ["latency", "soak"])
        self.assertEqual(cfg.benchmark.warmup_runs, 5)
        self.assertEqual(cfg.benchmark.latency_runs, 10)
        self.assertEqual(cfg.benchmark.soak_duration_s, 1.5)
        self.assertEqual(cfg.benchmark.seed, 7)
        self.assertTrue(cfg.benchmark.show_progress)
        self.assertEqual(cfg.telemetry.interval_ms, 250)
        self.assertEqual(cfg.output.dir, "./out_results")

    def test_default_modes_depend_on_dataset(self) -> None:
        # No dataset -> latency + soak
        cfg_no_ds = load_benchmark_config({"model": {"path": "m.onnx"}})
        self.assertEqual(cfg_no_ds.benchmark.modes, ["latency", "soak"])

        # Synthetic dataset -> latency + soak
        cfg_synth = load_benchmark_config(
            {"model": {"path": "m.onnx"}, "dataset": {"format": "synthetic"}}
        )
        self.assertEqual(cfg_synth.benchmark.modes, ["latency", "soak"])

        # Real dataset -> latency + soak + accuracy
        cfg_real = load_benchmark_config(
            {
                "model": {"path": "m.onnx"},
                "dataset": {"format": "coco_detection", "images_dir": "/tmp/imgs"},
            }
        )
        self.assertEqual(cfg_real.benchmark.modes, ["latency", "soak", "accuracy"])
        self.assertIsInstance(cfg_real.dataset, DatasetConfig)
        self.assertEqual(cfg_real.dataset.params["images_dir"], "/tmp/imgs")  # type: ignore[union-attr]

    def test_json_loading_and_cli_overrides(self) -> None:
        json_path = self.tmp_path / "bench.json"
        json_path.write_text(
            json.dumps(
                {
                    "run_name": "json_run",
                    "model": {"path": "orig.onnx"},
                    "benchmark": {"modes": ["latency"], "latency_runs": 10},
                }
            ),
            encoding="utf-8",
        )
        override_model = str(self.tmp_path / "override.hef")
        cfg = load_benchmark_config(
            json_path,
            overrides={
                "model_path": override_model,
                "modes": ["latency", "soak"],
                "output_dir": str(self.tmp_path / "custom_out"),
            },
        )
        self.assertEqual(cfg.model.path, override_model)
        self.assertEqual(cfg.benchmark.modes, ["latency", "soak"])
        self.assertEqual(cfg.output.dir, str(self.tmp_path / "custom_out"))

        cfg_no_prog = load_benchmark_config(
            json_path,
            overrides={"show_progress": False},
        )
        self.assertFalse(cfg_no_prog.benchmark.show_progress)

    def test_validation_errors(self) -> None:
        invalid_payloads = [
            {},  # missing model.path
            {"model": {"path": ""}},
            {"model": {"path": "m.onnx"}, "benchmark": {"modes": []}},
            {"model": {"path": "m.onnx"}, "benchmark": {"modes": ["invalid_mode"]}},
            {"model": {"path": "m.onnx"}, "benchmark": {"warmup_runs": -1}},
            {"model": {"path": "m.onnx"}, "benchmark": {"modes": ["latency"], "latency_runs": 0}},
            {"model": {"path": "m.onnx"}, "benchmark": {"modes": ["soak"], "soak_duration_s": 0}},
            {"model": {"path": "m.onnx"}, "telemetry": {"interval_ms": 0}},
            {"model": {"path": "m.onnx"}, "telemetry": {"enabled": "yes"}},
            {"model": {"path": "m.onnx"}, "benchmark": {"show_progress": "no"}},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    load_benchmark_config(payload)

    def test_nested_delegate_yaml_and_validation(self) -> None:
        yaml_path = self.tmp_path / "delegate_bench.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "model:",
                    "  path: /root/ws/Benchmark/weights/yolov7_tiny_bsp.tflite",
                    "delegate:",
                    "  path: /usr/lib/libneutron_delegate.so",
                    "  num_threads: 4",
                    "  options:",
                    "    cache_dir: /tmp/neutron_cache",
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_benchmark_config(yaml_path)
        self.assertIsInstance(cfg.delegate, DelegateConfig)
        assert cfg.delegate is not None
        self.assertEqual(cfg.delegate.path, "/usr/lib/libneutron_delegate.so")
        self.assertEqual(cfg.delegate.num_threads, 4)
        self.assertEqual(cfg.delegate.options, {"cache_dir": "/tmp/neutron_cache"})

        # Omitted delegate keeps backward-compatible None
        cfg_plain = load_benchmark_config({"model": {"path": "m.tflite"}})
        self.assertIsNone(cfg_plain.delegate)

        # Invalid delegate payloads
        for bad_delegate in (
            "not-a-dict",
            {"path": ""},
            {"path": []},
            {"path": [123]},
            {"num_threads": 0},
            {"num_threads": -2},
            {"num_threads": True},
            {"options": ["bad"]},
        ):
            with self.subTest(bad_delegate=bad_delegate):
                with self.assertRaises(ValueError):
                    load_benchmark_config(
                        {"model": {"path": "m.tflite"}, "delegate": bad_delegate}
                    )


if __name__ == "__main__":
    unittest.main()
