from __future__ import annotations

from telemetry.base import TelemetryCollector, TelemetrySample


class NoopTelemetryCollector(TelemetryCollector):
    """No-op telemetry collector used when hardware telemetry is disabled or unavailable."""

    def start(self) -> None:
        pass

    def sample(self) -> TelemetrySample | None:
        return None

    def stop(self) -> list[TelemetrySample]:
        return []
