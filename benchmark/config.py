from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackendTargetConfig:
    """Configuration for a single backend target in a benchmark suite."""

    name: str
    config_path: str
    processing: str | None = None
    reference: bool = False
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Top-level configuration for a cross-backend benchmark run."""

    name: str
    task: str
    dataset: dict[str, Any] = field(default_factory=dict)
    targets: tuple[BackendTargetConfig, ...] = ()
    warmup_runs: int = 5
    num_runs: int = 50
    telemetry_source: str = "auto"
    output_dir: str = "results"


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load a BenchmarkConfig from a YAML file (stub requiring PyYAML)."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load benchmark YAML configs. "
            "Install with: pip install pyyaml"
        ) from exc

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    targets = tuple(
        BackendTargetConfig(
            name=t["name"],
            config_path=t["config_path"],
            processing=t.get("processing"),
            reference=bool(t.get("reference", False)),
            options=dict(t.get("options", {})),
        )
        for t in raw.get("targets", ())
    )
    return BenchmarkConfig(
        name=raw.get("name", Path(path).stem),
        task=raw.get("task", "generic"),
        dataset=dict(raw.get("dataset", {})),
        targets=targets,
        warmup_runs=int(raw.get("warmup_runs", 5)),
        num_runs=int(raw.get("num_runs", 50)),
        telemetry_source=str(raw.get("telemetry_source", "auto")),
        output_dir=str(raw.get("output_dir", "results")),
    )
