from __future__ import annotations

from typing import Any

from benchmark.config import BenchmarkConfig
from benchmark.datasets.base import DatasetAdapter
from benchmark.evaluators.base import Evaluator
from telemetry.base import TelemetryCollector
from telemetry.registry import get_telemetry_collector


class BenchmarkRunner:
    """Skeleton orchestrator for cross-backend latency, accuracy, drift, and telemetry."""

    def __init__(
        self,
        config: BenchmarkConfig,
        dataset: DatasetAdapter | None = None,
        evaluator: Evaluator | None = None,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.evaluator = evaluator
        self.telemetry = telemetry or get_telemetry_collector(config.telemetry_source)

    def run(self) -> dict[str, Any]:
        """Execute the configured benchmark suite (skeleton)."""
        raise NotImplementedError("BenchmarkRunner.run() is not implemented yet")
