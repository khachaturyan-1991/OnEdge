from __future__ import annotations

from typing import Any, Callable

from benchmark.config import BenchmarkConfig
from benchmark.core import BenchmarkCore, SyntheticBenchmark
from benchmark.tasks.detection_coco import DetectionCocoBenchmark
from benchmark.tasks.market_reid import MarketReidBenchmark

_BENCHMARK_REGISTRY: dict[str, type[BenchmarkCore]] = {
    "synthetic": SyntheticBenchmark,
    "coco_detection": DetectionCocoBenchmark,
    "market_reid": MarketReidBenchmark,
}


def register_benchmark(
    dataset_format: str, cls: type[BenchmarkCore]
) -> None:
    """Register a BenchmarkCore subclass for a dataset format."""
    if not isinstance(dataset_format, str) or not dataset_format.strip():
        raise ValueError("dataset_format must be a non-empty string")
    _BENCHMARK_REGISTRY[dataset_format.strip().lower()] = cls


def create_benchmark(
    config: BenchmarkConfig,
    *,
    stream_json: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> BenchmarkCore:
    """Instantiate the appropriate BenchmarkCore for config.dataset."""
    dataset_format = (
        config.dataset.format.strip().lower()
        if config.dataset is not None
        else "synthetic"
    )
    cls = _BENCHMARK_REGISTRY.get(dataset_format)
    if cls is None:
        supported = ", ".join(sorted(_BENCHMARK_REGISTRY))
        raise ValueError(
            f"Unsupported dataset format {dataset_format!r}. Supported: {supported}"
        )
    if stream_json or on_event is not None:
        return cls(config, stream_json=stream_json, on_event=on_event)
    return cls(config)


__all__ = ["create_benchmark", "register_benchmark"]
