from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(report: dict[str, Any], output_dir: str | Path, filename: str = "report.json") -> Path:
    """Write benchmark results to a JSON file under output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target = out_path / filename
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return target


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise terminal summary of a benchmark report."""
    name = report.get("name", "benchmark")
    print(f"Benchmark: {name}")
    for target_name, metrics in report.get("targets", {}).items():
        print(f"  - {target_name}: {metrics}")
