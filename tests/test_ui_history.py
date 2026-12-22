from __future__ import annotations

import ast
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from ui import (
    build_latency_breakdown_chart,
    build_pareto_chart,
    build_soak_timeseries_chart,
    export_rows_csv,
    export_rows_markdown,
    extract_run_row,
    load_local_reports,
)


def _make_sample_report(
    run_id: str,
    run_name: str,
    timestamp_utc: str,
    *,
    hostname: str = "raspberrypi",
    arch: str = "aarch64",
    backend: str = "LoadHailo",
    model_path: str = "/home/ruben/models/yolov7_tiny.hef",
    dataset_format: str | None = "coco_detection",
    with_latency: bool = True,
    with_soak: bool = True,
    telemetry_samples: list[dict] | None = None,
    accuracy: dict[str, float] | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "run_name": run_name,
        "timestamp_utc": timestamp_utc,
        "device": {"hostname": hostname, "os": "Linux", "arch": arch, "cpu_count": 4},
        "model": {"path": model_path, "backend": backend},
        "config": {
            "run_name": run_name,
            "model": {"path": model_path, "backend": None},
            "dataset": {"format": dataset_format, "params": {}} if dataset_format else None,
        },
        "latency": (
            {
                "runs": 100,
                "mean_ms": 17.38,
                "std_ms": 0.17,
                "min_ms": 16.95,
                "max_ms": 17.77,
                "p50_ms": 17.35,
                "p95_ms": 17.67,
                "p99_ms": 17.72,
                "mean_preprocess_ms": 4.39,
                "mean_infer_ms": 12.48,
                "mean_postprocess_ms": 0.52,
                "fps": 57.52,
            }
            if with_latency
            else None
        ),
        "soak": (
            {
                "duration_s": 30.0,
                "total_frames": 1612,
                "fps": 53.71,
                "initial_fps": 55.0,
                "final_fps": 53.5,
                "thermal_throttle_pct": 2.73,
                "avg_temp_c": 61.2,
                "peak_temp_c": 66.8,
                "avg_power_w": 5.4,
                "peak_power_w": 6.1,
                "fps_per_watt": 9.95,
                "telemetry_scope": "auto",
                "telemetry_samples": telemetry_samples if telemetry_samples is not None else [],
            }
            if with_soak
            else None
        ),
        "accuracy": accuracy,
    }


class TestLoadLocalReportsAndExtraction(unittest.TestCase):
    def test_load_local_reports_sorts_newest_first_and_skips_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            root.mkdir()

            # Non-directory file (like .onedge_devices.json) must be ignored
            (root / ".onedge_devices.json").write_text('{"devices": []}', encoding="utf-8")

            # Older run without failures.json
            r_old = root / "run_old"
            r_old.mkdir()
            (r_old / "report.json").write_text(
                json.dumps(
                    _make_sample_report(
                        "run_old",
                        "yolov7_old",
                        "2026-12-04T10:00:00+00:00",
                    )
                ),
                encoding="utf-8",
            )

            # Newer run with failures.json
            r_new = root / "run_new"
            r_new.mkdir()
            (r_new / "report.json").write_text(
                json.dumps(
                    _make_sample_report(
                        "run_new",
                        "osnet_new",
                        "2026-12-06T21:00:00+00:00",
                    )
                ),
                encoding="utf-8",
            )
            (r_new / "failures.json").write_text('{"task": "market_reid"}', encoding="utf-8")

            # Corrupt JSON run + empty JSON run
            r_bad = root / "run_corrupt"
            r_bad.mkdir()
            (r_bad / "report.json").write_text("{broken json", encoding="utf-8")

            r_empty = root / "run_empty"
            r_empty.mkdir()
            (r_empty / "report.json").write_text("   ", encoding="utf-8")

            reports = load_local_reports(root)
            self.assertEqual([r["run_id"] for r in reports], ["run_new", "run_old"])
            self.assertTrue(reports[0]["has_failures"])
            self.assertFalse(reports[1]["has_failures"])

            # Missing root directory returns [] cleanly
            self.assertEqual(load_local_reports(Path(tmp) / "does_not_exist"), [])

    def test_extract_run_row_coco_reid_and_synthetic(self) -> None:
        coco_rep = _make_sample_report(
            "coco_1",
            "hailo_yolov7_coco",
            "2026-12-05T07:21:33+00:00",
            accuracy={"mAP_50_95": 0.4019, "mAP_50": 0.5366, "num_images": 100.0},
        )
        coco_row = extract_run_row(coco_rep, "coco_1", has_failures=True)
        self.assertEqual(coco_row["board"], "raspberrypi (aarch64)")
        self.assertEqual(coco_row["backend"], "LoadHailo")
        self.assertEqual(coco_row["model"], "yolov7_tiny.hef")
        self.assertEqual(coco_row["task"], "coco_detection")
        self.assertAlmostEqual(coco_row["latency_p50_ms"], 17.35)
        self.assertAlmostEqual(coco_row["mean_infer_ms"], 12.48)
        self.assertAlmostEqual(coco_row["soak_fps"], 53.71)
        self.assertAlmostEqual(coco_row["peak_temp_c"], 66.8)
        self.assertAlmostEqual(coco_row["avg_power_w"], 5.4)
        self.assertAlmostEqual(coco_row["fps_per_watt"], 9.95)
        self.assertEqual(coco_row["primary_accuracy_label"], "mAP_50_95")
        self.assertAlmostEqual(coco_row["primary_accuracy_value"], 0.4019)
        self.assertEqual(coco_row["accuracy_summary"], "mAP=0.402, mAP50=0.537")
        self.assertTrue(coco_row["has_failures"])

        reid_rep = _make_sample_report(
            "reid_1",
            "hailo_osnet_reid",
            "2026-12-06T21:06:44+00:00",
            model_path="/home/ruben/MODELS/osnet_x1_0.hef",
            dataset_format="market_reid",
            accuracy={"rank1": 0.815, "rank5": 0.925, "mAP": 0.6899, "num_queries": 200.0},
        )
        reid_row = extract_run_row(reid_rep, "reid_1")
        self.assertEqual(reid_row["model"], "osnet_x1_0.hef")
        self.assertEqual(reid_row["task"], "market_reid")
        self.assertEqual(reid_row["primary_accuracy_label"], "rank1")
        self.assertAlmostEqual(reid_row["primary_accuracy_value"], 0.815)
        self.assertEqual(reid_row["accuracy_summary"], "R1=0.815, mAP=0.690")

        syn_rep = _make_sample_report(
            "syn_1",
            "sanity_run",
            "2026-12-04T21:46:13+00:00",
            dataset_format=None,
            with_soak=False,
            accuracy=None,
        )
        syn_row = extract_run_row(syn_rep, "syn_1")
        self.assertEqual(syn_row["task"], "synthetic")
        self.assertIsNone(syn_row["soak_fps"])
        self.assertIsNone(syn_row["model_fps"])
        self.assertIsNone(syn_row["postprocess_fps"])
        self.assertIsNone(syn_row["combined_fps"])
        self.assertIsNone(syn_row["primary_accuracy_label"])
        self.assertIsNone(syn_row["primary_accuracy_value"])
        self.assertEqual(syn_row["accuracy_summary"], "—")

        # Legacy report without stage FPS fields loads cleanly and exports blank in CSV
        csv_legacy = export_rows_csv([syn_row])
        parsed_legacy = list(csv.reader(io.StringIO(csv_legacy)))
        hdr, vals = parsed_legacy
        self.assertEqual(vals[hdr.index("model_fps")], "")
        self.assertEqual(vals[hdr.index("postprocess_fps")], "")
        self.assertEqual(vals[hdr.index("combined_fps")], "")

        # New report with stage FPS fields populates row + Pareto chart cleanly
        rep_with_stage_fps = _make_sample_report(
            "coco_fps",
            "hailo_stage_fps",
            "2026-12-22T12:00:00+00:00",
            accuracy={"mAP_50_95": 0.41},
        )
        rep_with_stage_fps["latency"]["model_fps"] = 80.13
        rep_with_stage_fps["latency"]["postprocess_fps"] = 1923.08
        rep_with_stage_fps["latency"]["combined_fps"] = 76.92
        row_fps = extract_run_row(rep_with_stage_fps, "coco_fps")
        self.assertAlmostEqual(row_fps["model_fps"], 80.13)
        self.assertAlmostEqual(row_fps["postprocess_fps"], 1923.08)
        self.assertAlmostEqual(row_fps["combined_fps"], 76.92)
        pareto_model_fps = build_pareto_chart([row_fps], x_metric="model_fps")
        self.assertEqual(len(pareto_model_fps["series"]), 1)


class TestChartBuildersAndExporters(unittest.TestCase):
    def test_chart_builders_handle_complete_and_missing_sections(self) -> None:
        rep_full = _make_sample_report(
            "r1",
            "yolov7_pi5",
            "2026-12-05T08:00:00+00:00",
            telemetry_samples=[
                {"timestamp": 100.0, "temp_c": 55.0, "power_w": 4.8},
                {"timestamp": 105.0, "temp_c": 62.5, "power_w": 5.3},
                {"timestamp": 110.0, "temp_c": 66.8, "power_w": 5.6},
            ],
            accuracy={"mAP_50_95": 0.402},
        )
        rep_no_samples = _make_sample_report(
            "r2",
            "osnet_rk3588",
            "2026-12-06T09:00:00+00:00",
            hostname="rk3588",
            backend="LoadRknn",
            dataset_format="market_reid",
            telemetry_samples=[],
            accuracy={"rank1": 0.815, "mAP": 0.690},
        )
        rep_minimal = _make_sample_report(
            "r3",
            "synthetic_only",
            "2026-12-06T10:00:00+00:00",
            dataset_format=None,
            with_latency=False,
            with_soak=False,
            accuracy=None,
        )

        lat_opts = build_latency_breakdown_chart([rep_full, rep_no_samples, rep_minimal])
        self.assertEqual(len(lat_opts["yAxis"]["data"]), 2)
        self.assertEqual(len(lat_opts["series"]), 6)
        json.dumps(lat_opts)  # Must be 100% JSON serializable

        soak_opts = build_soak_timeseries_chart([rep_full, rep_no_samples, rep_minimal])
        self.assertGreaterEqual(len(soak_opts["series"]), 4)  # r1 FPS+Temp+Power + r2 fallback FPS
        json.dumps(soak_opts)

        rows = [
            extract_run_row(rep_full, "r1"),
            extract_run_row(rep_no_samples, "r2"),
            extract_run_row(rep_minimal, "r3"),
        ]
        pareto_opts = build_pareto_chart(rows, x_metric="latency_p50_ms")
        self.assertEqual(len(pareto_opts["series"]), 2)  # grouped by 2 distinct boards
        json.dumps(pareto_opts)

        # Empty / missing data fallbacks return valid ECharts dicts with graphic placeholder
        for empty_opt in (
            build_latency_breakdown_chart([rep_minimal]),
            build_soak_timeseries_chart([rep_minimal]),
            build_pareto_chart([extract_run_row(rep_minimal, "r3")]),
        ):
            self.assertEqual(empty_opt["series"], [])
            self.assertIn("graphic", empty_opt)
            json.dumps(empty_opt)

    def test_csv_and_markdown_exporters_escape_special_characters(self) -> None:
        rep = _make_sample_report(
            "r_special",
            'run,with "quotes" | pipe',
            "2026-12-06T12:00:00+00:00",
            hostname="board|1",
            accuracy={"mAP_50_95": 0.412, "mAP_50": 0.589},
        )
        row = extract_run_row(rep, "r_special", has_failures=True)

        csv_text = export_rows_csv([row])
        parsed_csv = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(len(parsed_csv), 2)
        header, values = parsed_csv
        self.assertIn("run_name", header)
        self.assertEqual(values[header.index("run_name")], 'run,with "quotes" | pipe')
        self.assertEqual(values[header.index("primary_accuracy_value")], "0.4120")

        md_text = export_rows_markdown([row])
        md_lines = md_text.strip().splitlines()
        self.assertEqual(len(md_lines), 3)
        self.assertTrue(md_lines[0].startswith("| Run | Board |"))
        self.assertIn(r'run,with "quotes" \| pipe', md_lines[2])
        self.assertIn(r"board\|1 (aarch64)", md_lines[2])
        self.assertIn("mAP=0.412, mAP50=0.589", md_lines[2])

    def test_history_module_is_stdlib_only(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tree = ast.parse((repo_root / "ui" / "history.py").read_text(encoding="utf-8"))
        forbidden = {"nicegui", "fastapi", "paramiko", "yaml", "numpy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
