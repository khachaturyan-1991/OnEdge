from __future__ import annotations

from benchmark.config import BenchmarkConfig
from benchmark.core import BenchmarkCore, SyntheticBenchmark
from benchmark.tasks.detection_coco import DetectionCocoBenchmark

_BENCHMARK_REGISTRY: dict[str, type[BenchmarkCore]] = {
    "synthetic": SyntheticBenchmark,
    "coco_detection": DetectionCocoBenchmark,
}


def register_benchmark(
    dataset_format: str, cls: type[BenchmarkCore]
) -> None:
    """Register a BenchmarkCore subclass for a dataset format."""
    if not isinstance(dataset_format, str) or not dataset_format.strip():
        raise ValueError("dataset_format must be a non-empty string")
    _BENCHMARK_REGISTRY[dataset_format.strip().lower()] = cls


def create_benchmark(config: BenchmarkConfig) -> BenchmarkCore:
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
    return cls(config)


__all__ = ["create_benchmark", "register_benchmark"]
