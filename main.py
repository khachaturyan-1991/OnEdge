from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.config import load_benchmark_config
from benchmark.report import print_summary, write_report
from benchmark.runner import BenchmarkRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onedge",
        description="OnEdge cross-backend model benchmarking CLI.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to benchmark YAML configuration file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_benchmark_config(args.config)
    runner = BenchmarkRunner(config=config)
    report = runner.run()
    write_report(report, config.output_dir)
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
