from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TelemetrySample:
    """Single hardware telemetry reading captured during benchmarking."""

    timestamp: float
    power_w: float | None = None
    temp_c: float | None = None
    utilization_pct: float | None = None
    memory_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class TelemetryCollector(ABC):
    """Abstract base class for hardware telemetry collectors."""

    @abstractmethod
    def start(self) -> None:
        """Start collecting telemetry samples."""

    @abstractmethod
    def sample(self) -> TelemetrySample | None:
        """Capture and return a single telemetry sample, or None if unavailable."""

    @abstractmethod
    def stop(self) -> list[TelemetrySample]:
        """Stop collection and return all recorded samples."""

    def __enter__(self) -> TelemetryCollector:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
