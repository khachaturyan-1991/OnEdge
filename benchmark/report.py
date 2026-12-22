from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LatencyMetrics:
    """Latency distribution and per-stage timing breakdown."""

    runs: int
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_preprocess_ms: float
    mean_infer_ms: float
    mean_postprocess_ms: float
    fps: float
    model_fps: float | None = None
    postprocess_fps: float | None = None
    combined_fps: float | None = None
    mean_infer_postprocess_ms: float | None = None


@dataclass(frozen=True)
class SoakMetrics:
    """Sustained-load throughput, thermal throttling, and power metrics."""

    duration_s: float
    total_frames: int
    fps: float
    initial_fps: float
    final_fps: float
    thermal_throttle_pct: float
    avg_temp_c: float | None = None
    peak_temp_c: float | None = None
    avg_power_w: float | None = None
    peak_power_w: float | None = None
    fps_per_watt: float | None = None
    telemetry_scope: str | None = None
    telemetry_samples: list[dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.telemetry_samples is None:
            object.__setattr__(self, "telemetry_samples", [])


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete structured output of a single benchmark run."""

    run_id: str
    run_name: str
    timestamp_utc: str
    device: dict[str, Any]
    model: dict[str, Any]
    config: dict[str, Any]
    latency: LatencyMetrics | None = None
    soak: SoakMetrics | None = None
    accuracy: dict[str, float] | None = None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return _to_plain(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _dump_yaml_fallback(data: Any, indent: int = 0) -> str:
    prefix = "  " * indent
    if isinstance(data, dict):
        if not data:
            return f"{prefix}{{}}"
        lines: list[str] = []
        for k, v in data.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{prefix}{k}:")
                lines.append(_dump_yaml_fallback(v, indent + 1))
            else:
                lines.append(f"{prefix}{k}: {_format_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not data:
            return f"{prefix}[]"
        lines = []
        for item in data:
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{prefix}-")
                lines.append(_dump_yaml_fallback(item, indent + 1))
            else:
                lines.append(f"{prefix}- {_format_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{prefix}{_format_yaml_scalar(data)}"


def _format_yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, dict):
        return "{}"
    if isinstance(val, list):
        return "[]"
    return json.dumps(str(val))


def save_report(report: BenchmarkReport, output_dir: str | Path) -> Path:
    """Write report.json and resolved_config.yaml under output_dir/<run_id>/."""
    run_dir = Path(output_dir) / report.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    report_path = run_dir / "report.json"
    report_path.write_text(
        json.dumps(asdict(report), indent=2, default=_json_default),
        encoding="utf-8",
    )

    resolved_cfg_path = run_dir / "resolved_config.yaml"
    plain_cfg = _to_plain(report.config)
    try:
        import yaml

        yaml_text = yaml.safe_dump(plain_cfg, sort_keys=False)
    except ImportError:
        yaml_text = _dump_yaml_fallback(plain_cfg) + "\n"
    resolved_cfg_path.write_text(yaml_text, encoding="utf-8")

    return report_path


def format_summary_table(report: BenchmarkReport) -> str:
    """Format a readable terminal summary of the BenchmarkReport."""
    lines: list[str] = [
        f"=== OnEdge Benchmark: {report.run_name} ({report.run_id}) ===",
        f"Timestamp : {report.timestamp_utc}",
        (
            "Device    : "
            f"{report.device.get('hostname', 'unknown')} | "
            f"{report.device.get('os', '')} {report.device.get('arch', '')} | "
            f"CPUs={report.device.get('cpu_count', '?')}"
        ),
        (
            "Model     : "
            f"{report.model.get('backend', 'unknown')} -> {report.model.get('path', '')}"
        ),
    ]

    if report.latency is not None:
        lat = report.latency
        lines.extend(
            [
                "",
                f"Latency ({lat.runs} runs):",
                (
                    f"  Mean: {lat.mean_ms:.2f} ms (std {lat.std_ms:.2f} ms) | "
                    f"Min/Max: {lat.min_ms:.2f} / {lat.max_ms:.2f} ms | "
                    f"FPS: {lat.fps:.2f}"
                ),
                (
                    f"  Percentiles (p50/p95/p99): "
                    f"{lat.p50_ms:.2f} / {lat.p95_ms:.2f} / {lat.p99_ms:.2f} ms"
                ),
                (
                    f"  Stages (pre/infer/post): "
                    f"{lat.mean_preprocess_ms:.2f} / "
                    f"{lat.mean_infer_ms:.2f} / "
                    f"{lat.mean_postprocess_ms:.2f} ms"
                ),
                (
                    f"  Stage FPS (model/post/combined): "
                    f"{f'{lat.model_fps:.2f}' if lat.model_fps is not None else 'N/A'} / "
                    f"{f'{lat.postprocess_fps:.2f}' if lat.postprocess_fps is not None else 'N/A'} / "
                    f"{f'{lat.combined_fps:.2f}' if lat.combined_fps is not None else 'N/A'}"
                ),
            ]
        )

    if report.soak is not None:
        soak = report.soak
        temp_str = (
            f"{soak.avg_temp_c:.1f} / {soak.peak_temp_c:.1f} C"
            if soak.avg_temp_c is not None and soak.peak_temp_c is not None
            else "N/A"
        )
        power_str = (
            f"{soak.avg_power_w:.2f} / {soak.peak_power_w:.2f} W"
            if soak.avg_power_w is not None and soak.peak_power_w is not None
            else "N/A"
        )
        fpw_str = f"{soak.fps_per_watt:.2f}" if soak.fps_per_watt is not None else "N/A"
        lines.extend(
            [
                "",
                f"Soak ({soak.duration_s:.2f} s, {soak.total_frames} frames):",
                (
                    f"  FPS: {soak.fps:.2f} | "
                    f"Initial/Final: {soak.initial_fps:.2f} / {soak.final_fps:.2f} | "
                    f"Throttle: {soak.thermal_throttle_pct:.1f}%"
                ),
                (
                    f"  Temp (avg/peak): {temp_str} | "
                    f"Power (avg/peak): {power_str} | "
                    f"FPS/W: {fpw_str}"
                ),
            ]
        )

    if report.accuracy is not None:
        lines.extend(["", "Accuracy:"])
        for metric_name, value in report.accuracy.items():
            lines.append(f"  {metric_name}: {value:.4f}")

    return "\n".join(lines)
