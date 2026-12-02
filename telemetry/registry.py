from __future__ import annotations

from typing import Any

from telemetry.base import TelemetryCollector
from telemetry.noop import NoopTelemetryCollector

_COLLECTOR_FACTORIES: dict[str, type[TelemetryCollector]] = {
    "none": NoopTelemetryCollector,
    "noop": NoopTelemetryCollector,
    "auto": NoopTelemetryCollector,
}


def get_telemetry_collector(
    source: str = "auto", **kwargs: Any
) -> TelemetryCollector:
    """Resolve a telemetry source name ('auto', 'none', ...) to a TelemetryCollector."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Invalid telemetry source {source!r}: expected non-empty string")

    key = source.strip().lower()
    factory = _COLLECTOR_FACTORIES.get(key)
    if factory is None:
        supported = ", ".join(sorted(_COLLECTOR_FACTORIES))
        raise ValueError(
            f"Unknown telemetry source {source!r}. Supported: {supported}"
        )
    return factory(**kwargs)


create_telemetry_collector = get_telemetry_collector

__all__ = ["create_telemetry_collector", "get_telemetry_collector"]
