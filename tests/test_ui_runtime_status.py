from __future__ import annotations

import ast
from pathlib import Path
import unittest

from ui import RuntimeStatusState, STAGE_ORDER, TerminalStreamBuffer, detect_fallback_warning


class TestRuntimeStatusState(unittest.TestCase):
    def test_full_benchmark_event_lifecycle_and_reset(self) -> None:
        state = RuntimeStatusState()
        self.assertEqual(state.status_text, "● Idle")
        self.assertEqual(state.exit_text, "exit: —")
        self.assertEqual(state.model_text, "Model: —")
        self.assertEqual(tuple(state.stages.keys()), STAGE_ORDER)

        state.reset_for_run()
        self.assertEqual(state.status_text, "● Starting…")
        self.assertEqual(state.model_text, "Model: Loading…")
        self.assertTrue(all(v == "pending" for v in state.stages.values()))

        state.apply_event(
            {
                "type": "start",
                "run_name": "yolov7_coco",
                "modes": ["latency", "accuracy"],
                "model": "/home/ruben/models/yolov7_tiny.hef",
            }
        )
        self.assertEqual(state.model_name, "yolov7_tiny.hef")
        self.assertEqual(state.model_text, "Model: Loaded (yolov7_tiny.hef)")
        self.assertEqual(state.model_cls, "save-indicator saved")
        self.assertEqual(state.stages["soak"], "skipped")
        self.assertEqual(state.stages["latency"], "pending")

        state.apply_event({"type": "stage", "stage": "warmup", "status": "started"})
        self.assertEqual(state.stages["warmup"], "active")
        self.assertEqual(state.status_text, "● Warmup")

        state.apply_event({"type": "stage", "stage": "warmup", "status": "done"})
        self.assertEqual(state.stages["warmup"], "done")

        state.apply_event(
            {"type": "progress", "stage": "latency", "pct": 42.0, "fps": 57.5}
        )
        self.assertEqual(state.stages["latency"], "active")
        self.assertEqual(state.status_text, "● Latency (42%)")

        state.apply_event(
            {
                "type": "complete",
                "run_id": "run_1",
                "report_path": "results/run_1/report.json",
                "summary": {
                    "latency_p50_ms": 17.35,
                    "accuracy": {"mAP_50_95": 0.402, "num_images": 100},
                },
            }
        )
        self.assertEqual(state.stages["latency"], "done")
        self.assertEqual(state.status_text, "● Complete")
        self.assertEqual(state.status_cls, "save-indicator saved")
        self.assertIn("results/run_1/report.json", state.result_text)
        self.assertIn("p50=17.35 ms", state.result_text)
        self.assertIn("mAP_50_95=0.402", state.result_text)

        state.finish_process(0)
        self.assertEqual(state.exit_text, "exit: 0")
        self.assertEqual(state.exit_cls, "save-indicator saved")

        # Starting a new run resets status, milestones, exit code, and result cleanly
        state.reset_for_run()
        self.assertEqual(state.exit_code, None)
        self.assertEqual(state.exit_text, "exit: —")
        self.assertEqual(state.result_text, "")
        self.assertIsNone(state.fallback_warning)
        self.assertTrue(all(v == "pending" for v in state.stages.values()))

    def test_error_before_start_marks_model_load_failed_and_nonzero_exit(self) -> None:
        state = RuntimeStatusState()
        state.reset_for_run()
        state.apply_event({"type": "error", "message": "Failed to open HEF"})
        state.finish_process(1)

        self.assertEqual(state.model_text, "Model: Load failed")
        self.assertEqual(state.model_cls, "save-indicator missing")
        self.assertEqual(state.status_text, "▲ Failed")
        self.assertEqual(state.status_cls, "save-indicator missing")
        self.assertEqual(state.exit_text, "exit: 1")
        self.assertEqual(state.exit_cls, "save-indicator missing")
        self.assertIn("Failed to open HEF", state.result_text)
        self.assertIn("exit 1", state.result_text)

    def test_cancelled_run_marks_active_stage_and_warning_exit(self) -> None:
        state = RuntimeStatusState()
        state.reset_for_run()
        state.apply_event({"type": "start", "modes": ["soak"], "model": "net.onnx"})
        state.apply_event({"type": "stage", "stage": "soak", "status": "started"})
        state.finish_process(None, cancelled=True)

        self.assertEqual(state.status_text, "▲ Cancelled")
        self.assertEqual(state.status_cls, "save-indicator warning")
        self.assertEqual(state.exit_text, "exit: cancelled")
        self.assertEqual(state.stages["soak"], "error")
        self.assertEqual(state.result_text, "Run cancelled by user.")

    def test_fallback_warning_detection_and_log_clearing(self) -> None:
        self.assertIsNone(detect_fallback_warning("[HailoRT] [info] Device initialized"))
        self.assertIn(
            "XNNPACK",
            detect_fallback_warning("INFO: Created TensorFlow Lite XNNPACK delegate for CPU.") or "",
        )
        self.assertIn(
            "falling back",
            (detect_fallback_warning("WARNING: NPU delegate failed, falling back to CPU.") or "").lower(),
        )

        state = RuntimeStatusState()
        buf = TerminalStreamBuffer()
        line = "INFO: Created TensorFlow Lite XNNPACK delegate for CPU."
        state.inspect_log_line(line)
        buf.append_line(line)
        self.assertEqual(state.fallback_warning, line)
        self.assertIn(line, buf.getvalue())

        buf.clear()
        state.fallback_warning = None
        self.assertEqual(buf.getvalue(), "")
        self.assertIsNone(state.fallback_warning)

    def test_ui_app_removed_manual_command_runner_and_module_is_stdlib_only(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        app_text = (repo_root / "ui" / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("remote-command-input", app_text)
        self.assertNotIn("handle_run_command", app_text)
        self.assertIn("Runtime Status &amp; Log", app_text)
        self.assertIn("Clear Log", app_text)

        tree = ast.parse((repo_root / "ui" / "runtime_status.py").read_text(encoding="utf-8"))
        forbidden = {"nicegui", "fastapi", "paramiko", "yaml", "numpy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
