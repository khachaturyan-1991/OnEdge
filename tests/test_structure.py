from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

import loader  # noqa: E402
from benchmark import BackendTargetConfig, BenchmarkConfig, BenchmarkRunner  # noqa: E402
from benchmark.datasets import SyntheticDataset  # noqa: E402
from benchmark.drift import compute_tensor_drift  # noqa: E402
from processing import EmptyProcessing, get_processing, list_processing  # noqa: E402
from telemetry import NoopTelemetryCollector, get_telemetry_collector  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestOnEdgeStructure(unittest.TestCase):
    def test_loader_public_exports_and_registry(self) -> None:
        self.assertTrue(hasattr(loader, "load_model"))
        self.assertTrue(hasattr(loader, "LoadCore"))
        self.assertTrue(hasattr(loader, "InferenceResult"))

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg_path.write_text(
                json.dumps({"name": "m", "model_path": "model.bin"}),
                encoding="utf-8",
            )
            instance = loader.load_model(str(cfg_path))
            self.assertIsInstance(instance, loader.LoadCore)

            bad_cfg = Path(tmp) / "bad.json"
            bad_cfg.write_text(
                json.dumps({"model_path": "model.tflite"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                loader.load_model(str(bad_cfg))

    def test_processing_registry(self) -> None:
        self.assertIs(get_processing("empty"), EmptyProcessing)
        self.assertIs(get_processing("NONE"), EmptyProcessing)
        self.assertIn("yolov8", list_processing())
        self.assertIn("mobilenetv2", list_processing())
        with self.assertRaises(ValueError):
            get_processing("unknown_pipeline")

    def test_telemetry_and_benchmark_stubs(self) -> None:
        collector = get_telemetry_collector("auto")
        self.assertIsInstance(collector, NoopTelemetryCollector)
        with collector:
            self.assertIsNone(collector.sample())
        self.assertEqual(collector.stop(), [])

        with self.assertRaises(ValueError):
            get_telemetry_collector("invalid_source")

        ds = SyntheticDataset(num_samples=2, shape=(4, 4, 3))
        self.assertEqual(len(ds), 2)
        samples = list(ds)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0][0].shape, (4, 4, 3))

        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        drift = compute_tensor_drift(a, a)
        self.assertEqual(drift["mse"], 0.0)
        self.assertEqual(drift["max_abs_diff"], 0.0)
        self.assertAlmostEqual(drift["cosine_similarity"], 1.0, places=6)

        cfg = BenchmarkConfig(
            name="smoke",
            task="detection",
            targets=(BackendTargetConfig(name="onnx", config_path="c.json"),),
        )
        runner = BenchmarkRunner(config=cfg)
        with self.assertRaises(NotImplementedError):
            runner.run()

    def test_loader_and_processing_have_zero_benchmark_or_telemetry_imports(self) -> None:
        forbidden = {"benchmark", "telemetry"}
        for pkg in ("loader", "processing"):
            for py_file in (REPO_ROOT / pkg).rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(
                                top,
                                forbidden,
                                f"Forbidden import {alias.name!r} in {py_file}",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(
                            top,
                            forbidden,
                            f"Forbidden import from {node.module!r} in {py_file}",
                        )


if __name__ == "__main__":
    unittest.main()
