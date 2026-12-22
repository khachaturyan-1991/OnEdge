"""Local benchmark run history loader, ECharts option builders, and CSV/Markdown exporters.

Stdlib-only module so unit tests and CLI/UI helpers can inspect `results/*/report.json`
without requiring NiceGUI or third-party plotting libraries.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path, PurePosixPath
from typing import Any

CSV_EXPORT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "run_name",
    "timestamp",
    "board",
    "backend",
    "model",
    "task",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_fps",
    "model_fps",
    "postprocess_fps",
    "combined_fps",
    "mean_preprocess_ms",
    "mean_infer_ms",
    "mean_postprocess_ms",
    "soak_fps",
    "peak_temp_c",
    "avg_power_w",
    "fps_per_watt",
    "primary_accuracy_label",
    "primary_accuracy_value",
    "accuracy_summary",
    "has_failures",
)

PARETO_AXIS_LABELS: dict[str, str] = {
    "latency_p50_ms": "Latency p50 (ms)",
    "latency_p95_ms": "Latency p95 (ms)",
    "latency_fps": "Latency FPS",
    "model_fps": "Model FPS",
    "postprocess_fps": "Postprocess FPS",
    "combined_fps": "Combined FPS",
    "soak_fps": "Soak FPS",
    "fps_per_watt": "FPS / Watt",
    "primary_accuracy_value": "Primary Accuracy",
}

_PALETTE: tuple[str, ...] = (
    "#6b8aff",
    "#34d399",
    "#fbbf24",
    "#e879f9",
    "#38bdf8",
    "#f87171",
    "#a78bfa",
    "#2dd4bf",
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN check
        return None
    return num


def _parse_sort_timestamp(raw_ts: Any, fallback_mtime: float) -> float:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        return float(raw_ts)
    if isinstance(raw_ts, str) and raw_ts.strip():
        text = raw_ts.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return fallback_mtime


def load_local_reports(results_root: Path | str) -> list[dict[str, Any]]:
    """Scan `results_root/*/report.json`, skip corrupt files, and sort newest-first."""
    root = Path(results_root)
    if not root.is_dir():
        return []

    loaded: list[tuple[float, str, dict[str, Any]]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        report_file = entry / "report.json"
        if not report_file.is_file():
            continue
        try:
            raw_text = report_file.read_text(encoding="utf-8").strip()
            if not raw_text:
                continue
            parsed = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue

        report = dict(parsed)
        run_id = str(report.get("run_id") or entry.name).strip() or entry.name
        report["run_id"] = run_id
        if "has_failures" not in report:
            report["has_failures"] = (entry / "failures.json").is_file()

        try:
            mtime = report_file.stat().st_mtime
        except OSError:
            mtime = 0.0
        raw_ts = report.get("timestamp_utc") if report.get("timestamp_utc") is not None else report.get("timestamp")
        sort_ts = _parse_sort_timestamp(raw_ts, mtime)
        loaded.append((sort_ts, run_id, report))

    loaded.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in loaded]


def _extract_accuracy_fields(
    accuracy: Any,
) -> tuple[str | None, float | None, str]:
    if not isinstance(accuracy, dict) or not accuracy:
        return None, None, "—"

    numeric_items: list[tuple[str, float]] = []
    for key, raw_val in accuracy.items():
        val = _opt_float(raw_val)
        if val is not None:
            numeric_items.append((str(key), val))

    if not numeric_items:
        return None, None, "—"

    num_map = dict(numeric_items)
    primary_label: str | None = None
    primary_val: float | None = None

    for preferred in ("mAP_50_95", "rank1", "mAP", "top1", "accuracy"):
        if preferred in num_map:
            primary_label = preferred
            primary_val = num_map[preferred]
            break

    if primary_label is None:
        non_count = [(k, v) for k, v in numeric_items if not k.startswith("num_")]
        chosen = non_count[0] if non_count else numeric_items[0]
        primary_label, primary_val = chosen

    if "mAP_50_95" in num_map:
        parts = [f"mAP={num_map['mAP_50_95']:.3f}"]
        if "mAP_50" in num_map:
            parts.append(f"mAP50={num_map['mAP_50']:.3f}")
        summary = ", ".join(parts)
    elif "rank1" in num_map:
        parts = [f"R1={num_map['rank1']:.3f}"]
        if "mAP" in num_map:
            parts.append(f"mAP={num_map['mAP']:.3f}")
        elif "rank5" in num_map:
            parts.append(f"R5={num_map['rank5']:.3f}")
        summary = ", ".join(parts)
    else:
        non_count = [(k, v) for k, v in numeric_items if not k.startswith("num_")] or numeric_items
        summary = ", ".join(f"{k}={v:.3f}" for k, v in non_count[:2])

    return primary_label, primary_val, summary


def extract_run_row(
    report: dict[str, Any],
    run_id: str,
    *,
    has_failures: bool | None = None,
) -> dict[str, Any]:
    """Flatten a `BenchmarkReport` JSON dict into a normalized leaderboard row."""
    resolved_id = str(run_id or report.get("run_id") or "").strip()
    run_name = str(report.get("run_name") or resolved_id or "unnamed").strip()
    timestamp = str(report.get("timestamp_utc") or report.get("timestamp") or "").strip()

    device = report.get("device") if isinstance(report.get("device"), dict) else {}
    hostname = str(device.get("hostname") or "").strip()
    arch = str(device.get("arch") or "").strip()
    if hostname and arch:
        board = f"{hostname} ({arch})"
    elif hostname:
        board = hostname
    elif arch:
        board = arch
    else:
        board = "unknown"

    cfg = report.get("config") if isinstance(report.get("config"), dict) else {}
    cfg_model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    model_sec = report.get("model") if isinstance(report.get("model"), dict) else {}

    backend = str(model_sec.get("backend") or cfg_model.get("backend") or "unknown").strip() or "unknown"
    raw_model_path = str(model_sec.get("path") or cfg_model.get("path") or "").strip()
    model_name = (
        PurePosixPath(raw_model_path.replace("\\", "/")).name
        if raw_model_path
        else "unknown"
    ) or "unknown"

    cfg_dataset = cfg.get("dataset") if isinstance(cfg.get("dataset"), dict) else {}
    task = str(cfg_dataset.get("format") or report.get("task") or "synthetic").strip() or "synthetic"

    lat = report.get("latency") if isinstance(report.get("latency"), dict) else {}
    soak = report.get("soak") if isinstance(report.get("soak"), dict) else {}
    tel = report.get("telemetry") if isinstance(report.get("telemetry"), dict) else {}

    primary_acc_label, primary_acc_val, acc_summary = _extract_accuracy_fields(
        report.get("accuracy")
    )

    resolved_failures = (
        bool(has_failures)
        if has_failures is not None
        else bool(report.get("has_failures") or report.get("_has_failures"))
    )

    return {
        "run_id": resolved_id,
        "run_name": run_name,
        "timestamp": timestamp,
        "board": board,
        "hostname": hostname or "unknown",
        "backend": backend,
        "model": model_name,
        "task": task,
        "latency_p50_ms": _opt_float(lat.get("p50_ms")),
        "latency_p95_ms": _opt_float(lat.get("p95_ms")),
        "latency_p99_ms": _opt_float(lat.get("p99_ms")),
        "latency_fps": _opt_float(lat.get("fps")),
        "model_fps": _opt_float(lat.get("model_fps")),
        "postprocess_fps": _opt_float(lat.get("postprocess_fps")),
        "combined_fps": _opt_float(lat.get("combined_fps")),
        "mean_preprocess_ms": _opt_float(lat.get("mean_preprocess_ms")),
        "mean_infer_ms": _opt_float(lat.get("mean_infer_ms")),
        "mean_postprocess_ms": _opt_float(lat.get("mean_postprocess_ms")),
        "soak_fps": _opt_float(soak.get("fps")),
        "peak_temp_c": _opt_float(
            soak.get("peak_temp_c") if soak.get("peak_temp_c") is not None else tel.get("peak_temp_c")
        ),
        "avg_power_w": _opt_float(
            soak.get("avg_power_w") if soak.get("avg_power_w") is not None else tel.get("avg_power_w")
        ),
        "fps_per_watt": _opt_float(
            soak.get("fps_per_watt") if soak.get("fps_per_watt") is not None else tel.get("fps_per_watt")
        ),
        "primary_accuracy_label": primary_acc_label,
        "primary_accuracy_value": primary_acc_val,
        "accuracy_summary": acc_summary,
        "has_failures": resolved_failures,
    }


def _base_echart_chrome() -> dict[str, Any]:
    return {
        "backgroundColor": "transparent",
        "textStyle": {
            "color": "#a6aab8",
            "fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        },
        "tooltip": {
            "backgroundColor": "rgba(20, 21, 25, 0.94)",
            "borderColor": "#3d3d3d",
            "textStyle": {"color": "#f0f2f8", "fontSize": 12},
        },
    }


def _empty_chart_option(message: str) -> dict[str, Any]:
    opt = _base_echart_chrome()
    opt.update(
        {
            "xAxis": {"type": "value", "show": False},
            "yAxis": {"type": "value", "show": False},
            "series": [],
            "graphic": [
                {
                    "type": "text",
                    "left": "center",
                    "top": "middle",
                    "style": {
                        "text": message,
                        "fill": "#8c93a8",
                        "fontSize": 13,
                    },
                }
            ],
        }
    )
    return opt


def _short_run_label(report: dict[str, Any], index: int) -> str:
    run_id = str(report.get("run_id") or f"run_{index + 1}")
    row = extract_run_row(report, run_id)
    host = row["hostname"] if row["hostname"] != "unknown" else row["board"]
    return f"{row['run_name']} ({host})"


def build_latency_breakdown_chart(
    selected_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a horizontal stacked stage + percentile bar chart for `ui.echart`."""
    valid_entries: list[tuple[str, dict[str, Any]]] = []
    seen_labels: dict[str, int] = {}
    for idx, rep in enumerate(selected_reports):
        if not isinstance(rep, dict):
            continue
        lat = rep.get("latency")
        if not isinstance(lat, dict) or not lat:
            continue
        base_lbl = _short_run_label(rep, idx)
        count = seen_labels.get(base_lbl, 0) + 1
        seen_labels[base_lbl] = count
        lbl = base_lbl if count == 1 else f"{base_lbl} #{count}"
        valid_entries.append((lbl, lat))

    if not valid_entries:
        return _empty_chart_option("No latency metrics available in the selected runs.")

    categories = [lbl for lbl, _ in valid_entries]

    def _vals(key: str) -> list[float | None]:
        out: list[float | None] = []
        for _, lat in valid_entries:
            v = _opt_float(lat.get(key))
            out.append(round(v, 3) if v is not None else None)
        return out

    opt = _base_echart_chrome()
    opt["tooltip"] = {
        **opt["tooltip"],
        "trigger": "axis",
        "axisPointer": {"type": "shadow"},
    }
    opt["legend"] = {
        "top": 0,
        "textStyle": {"color": "#a6aab8", "fontSize": 12},
        "data": [
            "Preprocess (ms)",
            "Infer (ms)",
            "Postprocess (ms)",
            "p50 (ms)",
            "p95 (ms)",
            "p99 (ms)",
        ],
    }
    opt["grid"] = {
        "left": 16,
        "right": 24,
        "top": 40,
        "bottom": 16,
        "containLabel": True,
    }
    opt["xAxis"] = {
        "type": "value",
        "name": "Time (ms)",
        "nameLocation": "middle",
        "nameGap": 26,
        "axisLabel": {"color": "#8c93a8"},
        "splitLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.16)"}},
    }
    opt["yAxis"] = {
        "type": "category",
        "inverse": True,
        "data": categories,
        "axisLabel": {"color": "#a6aab8", "width": 180, "overflow": "truncate"},
        "axisLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.28)"}},
    }
    opt["series"] = [
        {
            "name": "Preprocess (ms)",
            "type": "bar",
            "stack": "stages",
            "itemStyle": {"color": "#38bdf8"},
            "data": _vals("mean_preprocess_ms"),
        },
        {
            "name": "Infer (ms)",
            "type": "bar",
            "stack": "stages",
            "itemStyle": {"color": "#6b8aff"},
            "data": _vals("mean_infer_ms"),
        },
        {
            "name": "Postprocess (ms)",
            "type": "bar",
            "stack": "stages",
            "itemStyle": {"color": "#a78bfa"},
            "data": _vals("mean_postprocess_ms"),
        },
        {
            "name": "p50 (ms)",
            "type": "bar",
            "itemStyle": {"color": "#34d399"},
            "data": _vals("p50_ms"),
        },
        {
            "name": "p95 (ms)",
            "type": "bar",
            "itemStyle": {"color": "#fbbf24"},
            "data": _vals("p95_ms"),
        },
        {
            "name": "p99 (ms)",
            "type": "bar",
            "itemStyle": {"color": "#f87171"},
            "data": _vals("p99_ms"),
        },
    ]
    return opt


def build_soak_timeseries_chart(
    selected_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a dual-axis soak line chart (`FPS` left axis, `Temp °C / Power W` right axis)."""
    series: list[dict[str, Any]] = []
    seen_labels: dict[str, int] = {}

    for idx, rep in enumerate(selected_reports):
        if not isinstance(rep, dict):
            continue
        soak = rep.get("soak")
        if not isinstance(soak, dict) or not soak:
            continue

        base_lbl = _short_run_label(rep, idx)
        count = seen_labels.get(base_lbl, 0) + 1
        seen_labels[base_lbl] = count
        lbl = base_lbl if count == 1 else f"{base_lbl} #{count}"
        color = _PALETTE[idx % len(_PALETTE)]

        samples = soak.get("telemetry_samples")
        sample_list = [s for s in samples if isinstance(s, dict)] if isinstance(samples, list) else []

        fps_points: list[list[float]] = []
        temp_points: list[list[float]] = []
        power_points: list[list[float]] = []

        if sample_list:
            raw_t0 = _opt_float(sample_list[0].get("timestamp"))
            t0 = raw_t0 if raw_t0 is not None else 0.0
            for s_idx, sample in enumerate(sample_list):
                raw_t = _opt_float(sample.get("timestamp"))
                elapsed = round(max(0.0, raw_t - t0), 2) if raw_t is not None else float(s_idx)

                meta = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
                s_fps = _opt_float(sample.get("fps") if sample.get("fps") is not None else meta.get("fps"))
                if s_fps is not None:
                    fps_points.append([elapsed, round(s_fps, 2)])

                s_temp = _opt_float(sample.get("temp_c"))
                if s_temp is not None:
                    temp_points.append([elapsed, round(s_temp, 2)])

                s_pow = _opt_float(sample.get("power_w"))
                if s_pow is not None:
                    power_points.append([elapsed, round(s_pow, 2)])

        duration_s = _opt_float(soak.get("duration_s")) or 0.0
        avg_fps = _opt_float(soak.get("fps"))
        init_fps = _opt_float(soak.get("initial_fps"))
        final_fps = _opt_float(soak.get("final_fps"))

        if not fps_points and avg_fps is not None:
            start_fps = init_fps if init_fps is not None else avg_fps
            end_fps = final_fps if final_fps is not None else avg_fps
            if duration_s > 0.0:
                fps_points = [
                    [0.0, round(start_fps, 2)],
                    [round(duration_s * 0.5, 2), round(avg_fps, 2)],
                    [round(duration_s, 2), round(end_fps, 2)],
                ]
            else:
                fps_points = [[0.0, round(avg_fps, 2)]]

        if fps_points:
            series.append(
                {
                    "name": f"{lbl} — FPS",
                    "type": "line",
                    "yAxisIndex": 0,
                    "smooth": True,
                    "showSymbol": len(fps_points) <= 8,
                    "lineStyle": {"width": 2.5, "color": color},
                    "itemStyle": {"color": color},
                    "data": fps_points,
                }
            )

        if temp_points:
            series.append(
                {
                    "name": f"{lbl} — Temp (°C)",
                    "type": "line",
                    "yAxisIndex": 1,
                    "smooth": True,
                    "showSymbol": False,
                    "lineStyle": {"width": 2, "type": "dashed", "color": color},
                    "itemStyle": {"color": color},
                    "data": temp_points,
                }
            )

        if power_points:
            series.append(
                {
                    "name": f"{lbl} — Power (W)",
                    "type": "line",
                    "yAxisIndex": 1,
                    "smooth": True,
                    "showSymbol": False,
                    "lineStyle": {"width": 2, "type": "dotted", "color": color},
                    "itemStyle": {"color": color},
                    "data": power_points,
                }
            )

    if not series:
        return _empty_chart_option("No soak or thermal telemetry data in the selected runs.")

    opt = _base_echart_chrome()
    opt["tooltip"] = {
        **opt["tooltip"],
        "trigger": "axis",
    }
    opt["legend"] = {
        "top": 0,
        "type": "scroll",
        "textStyle": {"color": "#a6aab8", "fontSize": 12},
    }
    opt["grid"] = {
        "left": 16,
        "right": 24,
        "top": 42,
        "bottom": 24,
        "containLabel": True,
    }
    opt["xAxis"] = {
        "type": "value",
        "name": "Elapsed Soak Time (s)",
        "nameLocation": "middle",
        "nameGap": 26,
        "min": 0,
        "axisLabel": {"color": "#8c93a8"},
        "splitLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.16)"}},
    }
    opt["yAxis"] = [
        {
            "type": "value",
            "name": "Throughput (FPS)",
            "axisLabel": {"color": "#8c93a8"},
            "splitLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.16)"}},
        },
        {
            "type": "value",
            "name": "Temp (°C) / Power (W)",
            "axisLabel": {"color": "#8c93a8"},
            "splitLine": {"show": False},
        },
    ]
    opt["series"] = series
    return opt


def build_pareto_chart(
    rows: list[dict[str, Any]],
    x_metric: str = "latency_p50_ms",
    y_metric: str = "primary_accuracy_value",
) -> dict[str, Any]:
    """Build an Accuracy vs. Performance scatter chart grouped by board."""
    x_title = PARETO_AXIS_LABELS.get(x_metric, x_metric)
    y_title = PARETO_AXIS_LABELS.get(y_metric, y_metric)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        x_val = _opt_float(row.get(x_metric))
        y_val = _opt_float(row.get(y_metric))
        if x_val is None or y_val is None:
            continue

        board = str(row.get("board") or "unknown")
        run_name = str(row.get("run_name") or row.get("run_id") or "run")
        model = str(row.get("model") or "unknown")
        acc_label = str(row.get("primary_accuracy_label") or y_metric)

        grouped.setdefault(board, []).append(
            {
                "name": f"{run_name} ({model})",
                "value": [
                    round(x_val, 3),
                    round(y_val, 4),
                    model,
                    board,
                    acc_label,
                ],
            }
        )

    if not grouped:
        return _empty_chart_option(
            f"No runs have both {x_title} and {y_title} metrics to plot."
        )

    series: list[dict[str, Any]] = []
    for idx, (board, points) in enumerate(sorted(grouped.items())):
        color = _PALETTE[idx % len(_PALETTE)]
        series.append(
            {
                "name": board,
                "type": "scatter",
                "symbolSize": 14,
                "itemStyle": {"color": color},
                "dimensions": [x_title, y_title, "Model", "Board", "Metric"],
                "encode": {
                    "x": 0,
                    "y": 1,
                    "tooltip": [0, 1, 4, 2, 3],
                },
                "label": {
                    "show": True,
                    "position": "top",
                    "formatter": "{b}",
                    "color": "#a6aab8",
                    "fontSize": 11,
                },
                "data": points,
            }
        )

    opt = _base_echart_chrome()
    opt["tooltip"] = {
        **opt["tooltip"],
        "trigger": "item",
    }
    opt["legend"] = {
        "top": 0,
        "textStyle": {"color": "#a6aab8", "fontSize": 12},
    }
    opt["grid"] = {
        "left": 16,
        "right": 32,
        "top": 42,
        "bottom": 26,
        "containLabel": True,
    }
    opt["xAxis"] = {
        "type": "value",
        "name": x_title,
        "nameLocation": "middle",
        "nameGap": 26,
        "scale": True,
        "axisLabel": {"color": "#8c93a8"},
        "splitLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.16)"}},
    }
    opt["yAxis"] = {
        "type": "value",
        "name": y_title,
        "scale": True,
        "axisLabel": {"color": "#8c93a8"},
        "splitLine": {"lineStyle": {"color": "rgba(140, 147, 168, 0.16)"}},
    }
    opt["series"] = series
    return opt


def export_rows_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize normalized run rows to a UTF-8 CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_EXPORT_COLUMNS)
    for row in rows:
        out_row: list[Any] = []
        for col in CSV_EXPORT_COLUMNS:
            val = row.get(col)
            if val is None:
                out_row.append("")
            elif isinstance(val, float):
                out_row.append(f"{val:.4f}" if "accuracy" in col else f"{val:.3f}")
            else:
                out_row.append(val)
        writer.writerow(out_row)
    return buf.getvalue()


def _escape_md_cell(value: Any) -> str:
    text = str(value if value is not None else "—")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|").strip() or "—"


def _fmt_md_num(val: Any, decimals: int = 2) -> str:
    num = _opt_float(val)
    if num is None:
        return "—"
    return f"{num:.{decimals}f}"


def export_rows_markdown(rows: list[dict[str, Any]]) -> str:
    """Serialize normalized run rows into a GitHub-Flavored Markdown comparison table."""
    headers = (
        "Run",
        "Board",
        "Model",
        "Backend",
        "Task",
        "p50 (ms)",
        "p95 (ms)",
        "Soak FPS",
        "Peak Temp (°C)",
        "Avg Power (W)",
        "FPS/W",
        "Accuracy",
    )
    aligns = (
        ":---",
        ":---",
        ":---",
        ":---",
        ":---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        ":---",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        cells = (
            _escape_md_cell(row.get("run_name") or row.get("run_id")),
            _escape_md_cell(row.get("board")),
            _escape_md_cell(row.get("model")),
            _escape_md_cell(row.get("backend")),
            _escape_md_cell(row.get("task")),
            _fmt_md_num(row.get("latency_p50_ms"), 2),
            _fmt_md_num(row.get("latency_p95_ms"), 2),
            _fmt_md_num(row.get("soak_fps"), 2),
            _fmt_md_num(row.get("peak_temp_c"), 1),
            _fmt_md_num(row.get("avg_power_w"), 2),
            _fmt_md_num(row.get("fps_per_watt"), 2),
            _escape_md_cell(row.get("accuracy_summary") or "—"),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


__all__ = [
    "CSV_EXPORT_COLUMNS",
    "PARETO_AXIS_LABELS",
    "build_latency_breakdown_chart",
    "build_pareto_chart",
    "build_soak_timeseries_chart",
    "export_rows_csv",
    "export_rows_markdown",
    "extract_run_row",
    "load_local_reports",
]
