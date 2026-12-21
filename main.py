from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

from benchmark.config import load_benchmark_config
from benchmark.core import EVENT_PREFIX
from benchmark.registry import create_benchmark
from benchmark.report import format_summary_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onedge",
        description="OnEdge cross-backend model benchmarking CLI.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to benchmark YAML or JSON configuration file.",
    )
    parser.add_argument(
        "--model",
        dest="model_path",
        type=str,
        default=None,
        help="Optional override for model.path.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Optional override for benchmark modes (e.g. latency soak accuracy).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for output.dir.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--stream-json",
        action="store_true",
        help="Emit structured @@ONEDGE_EVENT@@ JSON progress lines to stdout.",
    )
    return parser


def _parse_modes_arg(raw_modes: list[str] | None) -> list[str] | None:
    if raw_modes is None:
        return None
    parsed: list[str] = []
    for item in raw_modes:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                parsed.append(stripped)
    return parsed


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.model_path is not None:
        overrides["model_path"] = args.model_path
    if args.modes is not None:
        overrides["modes"] = _parse_modes_arg(args.modes)
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.no_progress or args.stream_json:
        overrides["show_progress"] = False

    if not args.stream_json:
        config = load_benchmark_config(args.config, overrides=overrides)
        runner = create_benchmark(config)
        report = runner.run()
        print(format_summary_table(report))
        report_path = Path(config.output.dir) / report.run_id / "report.json"
        print(f"\nReport saved to: {report_path}")
        return 0

    try:
        config = load_benchmark_config(args.config, overrides=overrides)
        runner = create_benchmark(config, stream_json=True)
        report = runner.run()
        print(format_summary_table(report), flush=True)
        report_path = Path(config.output.dir) / report.run_id / "report.json"
        print(f"\nReport saved to: {report_path}", flush=True)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.stdout.flush()
        print(
            f"{EVENT_PREFIX}{json.dumps({'type': 'error', 'message': str(exc)}, separators=(',', ':'))}",
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
