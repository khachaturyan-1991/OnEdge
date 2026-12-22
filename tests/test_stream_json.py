from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]

from benchmark.config import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkSettings,
    ModelConfig,
    OutputConfig,
    ProcessingConfig,
    TelemetryConfig,
)
from benchmark.core import EVENT_PREFIX, SyntheticBenchmark  # noqa: E402
from loader.load_core import LoadCore  # noqa: E402
import main as onedge_main  # noqa: E402


class _DummyLoadModel(LoadCore):
    default_input_layout = "NCHW"
    expects_batch_dim = True

    def __init__(self, config_path: str, processing: object = None) -> None:
        super().__init__(config_path=config_path, processing=processing)

    def _load_model(self) -> None:
        self.model = object()

    def _load_io_details(self) -> None:
        self.input_details = {"input": [1, 3, 8, 8]}
        self.output_details = {"output": [1, 10]}

    def _infer(self, x: object) -> list[np.ndarray]:
        return [np.zeros((1, 10), dtype=np.float32)]

    def _release_resources(self) -> None:
        self.model = None


def _parse_stream_events(stdout_text: str) -> list[dict]:
    events: list[dict] = []
    for line in stdout_text.splitlines():
        if line.startswith(EVENT_PREFIX):
            events.append(json.loads(line[len(EVENT_PREFIX) :]))
    return events


class TestStreamJson(unittest.TestCase):
    def test_synthetic_benchmark_emits_structured_events_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_file = tmp_path / "dummy.onnx"
            model_file.write_bytes(b"dummy")
            out_dir = tmp_path / "results"

            cfg = BenchmarkConfig(
                run_name="stream_smoke",
                model=ModelConfig(path=str(model_file)),
                processing=ProcessingConfig(name="empty"),
                benchmark=BenchmarkSettings(
                    modes=["latency", "soak"],
                    warmup_runs=2,
                    latency_runs=5,
                    soak_duration_s=0.05,
                    show_progress=False,
                ),
                telemetry=TelemetryConfig(enabled=False),
                output=OutputConfig(dir=str(out_dir)),
            )

            buf = io.StringIO()
            with mock.patch(
                "benchmark.core.load_model",
                side_effect=lambda cfg_p, proc: _DummyLoadModel(cfg_p, proc),
            ):
                runner = SyntheticBenchmark(cfg, stream_json=True)
                with redirect_stdout(buf):
                    report = runner.run()

            events = _parse_stream_events(buf.getvalue())
            event_types = [e["type"] for e in events]
            self.assertIn("start", event_types)
            self.assertIn("stage", event_types)
            self.assertIn("progress", event_types)
            self.assertEqual(event_types[-1], "complete")

            start_evt = events[0]
            self.assertEqual(start_evt["run_name"], "stream_smoke")
            self.assertEqual(start_evt["modes"], ["latency", "soak"])

            stage_pairs = [(e["stage"], e["status"]) for e in events if e["type"] == "stage"]
            self.assertIn(("warmup", "started"), stage_pairs)
            self.assertIn(("warmup", "done"), stage_pairs)
            self.assertIn(("latency", "started"), stage_pairs)
            self.assertIn(("latency", "done"), stage_pairs)
            self.assertIn(("soak", "started"), stage_pairs)
            self.assertIn(("soak", "done"), stage_pairs)

            lat_done = next(
                e for e in events if e.get("type") == "stage" and e.get("stage") == "latency" and e.get("status") == "done"
            )
            self.assertIn("model_fps", lat_done)
            self.assertIn("postprocess_fps", lat_done)
            self.assertIn("combined_fps", lat_done)

            complete_evt = events[-1]
            self.assertEqual(complete_evt["run_id"], report.run_id)
            report_path = Path(complete_evt["report_path"])
            self.assertTrue(report_path.is_file())
            self.assertIsNotNone(complete_evt["summary"]["latency_p50_ms"])
            self.assertIn("model_fps", complete_evt["summary"])
            self.assertIn("postprocess_fps", complete_evt["summary"])
            self.assertIn("combined_fps", complete_evt["summary"])
            self.assertIsNotNone(complete_evt["summary"]["soak_fps"])

    def test_main_cli_stream_json_flag_emits_events_and_error_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_file = tmp_path / "dummy.onnx"
            model_file.write_bytes(b"dummy")
            cfg_file = tmp_path / "bench.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "run_name": "cli_stream",
                        "model": {"path": str(model_file)},
                        "processing": {"name": "empty"},
                        "benchmark": {
                            "modes": ["latency"],
                            "warmup_runs": 1,
                            "latency_runs": 3,
                            "show_progress": True,
                        },
                        "telemetry": {"enabled": False},
                        "output": {"dir": str(tmp_path / "out")},
                    }
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with mock.patch(
                "benchmark.core.load_model",
                side_effect=lambda cfg_p, proc: _DummyLoadModel(cfg_p, proc),
            ):
                with redirect_stdout(buf):
                    rc = onedge_main.main(["--config", str(cfg_file), "--stream-json"])
            self.assertEqual(rc, 0)
            events = _parse_stream_events(buf.getvalue())
            self.assertTrue(any(e["type"] == "complete" for e in events))

            err_buf = io.StringIO()
            with redirect_stdout(err_buf):
                rc_err = onedge_main.main(
                    ["--config", str(tmp_path / "missing.yaml"), "--stream-json"]
                )
            self.assertEqual(rc_err, 1)
            err_events = _parse_stream_events(err_buf.getvalue())
            self.assertEqual(err_events[-1]["type"], "error")


if __name__ == "__main__":
    unittest.main()
