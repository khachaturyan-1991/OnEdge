from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum, auto
import json
import logging
import os
from pathlib import Path
import platform
import socket
import tempfile
import time
from typing import Any, Callable
import uuid

import numpy as np
from typing_extensions import Self, final

from benchmark.config import BenchmarkConfig
from benchmark.progress import progress_iter
from benchmark.report import (
    BenchmarkReport,
    LatencyMetrics,
    SoakMetrics,
    save_report,
)
from loader import LoadCore, load_model
from processing import get_processing
from processing.processing_core import EmptyProcessing
from telemetry import NoopTelemetryCollector, TelemetryCollector, TelemetrySample, create_telemetry_collector

logger = logging.getLogger(__name__)
EVENT_PREFIX = "@@ONEDGE_EVENT@@"


class BenchmarkState(Enum):
    CREATED = auto()
    READY = auto()
    CLOSED = auto()


def _collect_device_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }


def _sample_to_dict(sample: TelemetrySample) -> dict[str, Any]:
    return asdict(sample)


class BenchmarkCore(ABC):
    """Abstract base class for benchmarks following the Template Method pattern.

    Lifecycle:
        CREATED -> READY -> CLOSED
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        stream_json: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.model: LoadCore | None = None
        self.telemetry: TelemetryCollector | None = None
        self._state: BenchmarkState = BenchmarkState.CREATED
        self._telemetry_running: bool = False
        self._stream_json: bool = bool(stream_json)
        self._on_event: Callable[[dict[str, Any]], None] | None = on_event
        self._event_interval_s: float = 0.25

    def _emit_event(self, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(payload)
        if self._stream_json:
            print(
                f"{EVENT_PREFIX}{json.dumps(payload, separators=(',', ':'))}",
                flush=True,
            )

    def _emit_progress(
        self,
        *,
        stage: str,
        current: float | int,
        total: float | int,
        fps: float | None = None,
        temp_c: float | None = None,
        power_w: float | None = None,
    ) -> None:
        pct = (float(current) / float(total) * 100.0) if float(total) > 0.0 else 100.0
        pct = max(0.0, min(100.0, pct))
        self._emit_event(
            {
                "type": "progress",
                "stage": stage,
                "current": current,
                "total": total,
                "pct": round(pct, 1),
                "fps": round(fps, 2) if fps is not None else None,
                "temp_c": round(temp_c, 2) if temp_c is not None else None,
                "power_w": round(power_w, 2) if power_w is not None else None,
            }
        )

    def _build_loader_config_dict(self) -> dict[str, Any]:
        model_cfg = self.config.model
        cfg: dict[str, Any] = {
            "model_path": model_cfg.path,
            **model_cfg.backend_options,
        }
        delegate_cfg = self.config.delegate
        if delegate_cfg is not None:
            if delegate_cfg.path is not None:
                del_path = (
                    list(delegate_cfg.path)
                    if isinstance(delegate_cfg.path, (list, tuple))
                    else delegate_cfg.path
                )
                cfg.setdefault("delegate_path", del_path)
            if delegate_cfg.options:
                cfg.setdefault("delegate_options", dict(delegate_cfg.options))
            if delegate_cfg.num_threads is not None:
                cfg.setdefault("num_threads", delegate_cfg.num_threads)
        if model_cfg.backend is not None:
            cfg["backend"] = model_cfg.backend
        if model_cfg.input_layout is not None:
            cfg["input_layout"] = model_cfg.input_layout
        if model_cfg.target_input_layout is not None:
            cfg["target_input_layout"] = model_cfg.target_input_layout
        if model_cfg.output_order is not None:
            cfg["output_order"] = list(model_cfg.output_order)
        if self.config.processing.params:
            cfg["processing"] = dict(self.config.processing.params)
        return cfg

    @final
    def setup(self) -> None:
        if self._state is BenchmarkState.READY:
            return
        if self._state is BenchmarkState.CLOSED:
            raise RuntimeError("setup() not allowed in state CLOSED")

        loader_cfg = self._build_loader_config_dict()
        processing_cls = get_processing(self.config.processing.name)
        logger.info(
            "Preparing model loader (model_path=%s, backend=%s, delegate_path=%s, num_threads=%s)",
            loader_cfg.get("model_path"),
            loader_cfg.get("backend") or "auto",
            loader_cfg.get("delegate_path"),
            loader_cfg.get("num_threads"),
        )

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                encoding="utf-8",
                delete=False,
            ) as tmp:
                json.dump(loader_cfg, tmp)
                tmp_path = Path(tmp.name)

            self.model = load_model(str(tmp_path), processing_cls)
            self.model.load()
        except Exception:
            self.teardown()
            raise
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        if self.config.telemetry.enabled:
            self.telemetry = create_telemetry_collector(self.config.telemetry.source)
        else:
            self.telemetry = NoopTelemetryCollector()

        if "accuracy" in self.config.benchmark.modes:
            try:
                self._setup_task()
            except Exception:
                self.teardown()
                raise

        self._state = BenchmarkState.READY

    @final
    def teardown(self) -> None:
        if self._state is BenchmarkState.CLOSED:
            return

        try:
            if self.telemetry is not None and self._telemetry_running:
                try:
                    self.telemetry.stop()
                finally:
                    self._telemetry_running = False
        finally:
            if self.model is not None:
                try:
                    self.model.close()
                except RuntimeError:
                    # Model may still be in CREATED state if load() failed early.
                    pass
                self.model = None
            self.telemetry = None
            self._state = BenchmarkState.CLOSED

    @final
    def __enter__(self) -> Self:
        if self._state is BenchmarkState.CREATED:
            self.setup()
        elif self._state is BenchmarkState.CLOSED:
            raise RuntimeError("Cannot enter context manager in state CLOSED")
        return self

    @final
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.teardown()

    @final
    def run(self) -> BenchmarkReport:
        try:
            if self._state is BenchmarkState.CREATED:
                self.setup()
            elif self._state is BenchmarkState.CLOSED:
                raise RuntimeError("run() not allowed in state CLOSED")

            assert self.model is not None
            modes = self.config.benchmark.modes

            self._emit_event(
                {
                    "type": "start",
                    "run_name": self.config.run_name,
                    "modes": list(modes),
                    "model": self.config.model.path,
                }
            )

            latency_metrics: LatencyMetrics | None = None
            soak_metrics: SoakMetrics | None = None
            accuracy_metrics: dict[str, float] | None = None

            needs_sample = ("latency" in modes) or ("soak" in modes) or (
                self.config.benchmark.warmup_runs > 0
            )
            sample = self._get_sample_input() if needs_sample else None

            if self.config.benchmark.warmup_runs > 0 and sample is not None:
                self._emit_event({"type": "stage", "stage": "warmup", "status": "started"})
                self._run_warmup(sample)
                self._emit_event({"type": "stage", "stage": "warmup", "status": "done"})

            for mode in modes:
                if mode == "latency":
                    self._emit_event({"type": "stage", "stage": "latency", "status": "started"})
                    latency_metrics = self._run_latency(sample)
                    self._emit_event(
                        {
                            "type": "stage",
                            "stage": "latency",
                            "status": "done",
                            "model_fps": latency_metrics.model_fps,
                            "postprocess_fps": latency_metrics.postprocess_fps,
                            "combined_fps": latency_metrics.combined_fps,
                        }
                    )
                elif mode == "soak":
                    self._emit_event({"type": "stage", "stage": "soak", "status": "started"})
                    soak_metrics = self._run_soak(sample)
                    self._emit_event({"type": "stage", "stage": "soak", "status": "done"})
                elif mode == "accuracy":
                    self._emit_event({"type": "stage", "stage": "accuracy", "status": "started"})
                    accuracy_metrics = self._run_accuracy()
                    self._emit_event({"type": "stage", "stage": "accuracy", "status": "done"})

            now = datetime.now(timezone.utc)
            run_id = f"{self.config.run_name}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            report = BenchmarkReport(
                run_id=run_id,
                run_name=self.config.run_name,
                timestamp_utc=now.isoformat(),
                device=_collect_device_info(),
                model={
                    "path": self.config.model.path,
                    "backend": type(self.model).__name__,
                    "input_details": dict(self.model.input_details),
                    "output_details": dict(self.model.output_details),
                },
                config=asdict(self.config),
                latency=latency_metrics,
                soak=soak_metrics,
                accuracy=accuracy_metrics,
            )
            report_path = save_report(report, self.config.output.dir)
            task_artifacts: dict[str, Any] | None = None
            if "accuracy" in modes:
                task_artifacts = self._save_task_artifacts(report_path.parent)

            complete_payload: dict[str, Any] = {
                "type": "complete",
                "run_id": report.run_id,
                "report_path": str(report_path),
                "summary": {
                    "latency_p50_ms": latency_metrics.p50_ms if latency_metrics else None,
                    "latency_p95_ms": latency_metrics.p95_ms if latency_metrics else None,
                    "latency_p99_ms": latency_metrics.p99_ms if latency_metrics else None,
                    "latency_fps": latency_metrics.fps if latency_metrics else None,
                    "model_fps": latency_metrics.model_fps if latency_metrics else None,
                    "postprocess_fps": latency_metrics.postprocess_fps if latency_metrics else None,
                    "combined_fps": latency_metrics.combined_fps if latency_metrics else None,
                    "soak_fps": soak_metrics.fps if soak_metrics else None,
                    "peak_temp_c": soak_metrics.peak_temp_c if soak_metrics else None,
                    "avg_power_w": soak_metrics.avg_power_w if soak_metrics else None,
                    "fps_per_watt": soak_metrics.fps_per_watt if soak_metrics else None,
                    "accuracy": accuracy_metrics,
                },
            }
            if task_artifacts:
                complete_payload["artifacts"] = dict(task_artifacts)
                if "failures_path" in task_artifacts:
                    complete_payload["failures_path"] = task_artifacts["failures_path"]
            self._emit_event(complete_payload)
            return report
        except Exception as exc:
            self._emit_event({"type": "error", "message": str(exc)})
            raise
        finally:
            self.teardown()

    @final
    def _run_warmup(self, sample: Any) -> None:
        assert self.model is not None
        total = self.config.benchmark.warmup_runs
        last_emit = time.perf_counter()
        for idx in progress_iter(
            range(total),
            desc="Warmup",
            unit="iter",
            disable=not self.config.benchmark.show_progress,
            leave=False,
        ):
            self.model.run(sample)
            if self._stream_json or self._on_event is not None:
                now = time.perf_counter()
                if (now - last_emit) >= self._event_interval_s or idx == total - 1:
                    self._emit_progress(stage="warmup", current=idx + 1, total=total)
                    last_emit = now

    @final
    def _run_latency(self, sample: Any) -> LatencyMetrics:
        assert self.model is not None
        runs = self.config.benchmark.latency_runs
        totals: list[float] = []
        preprocesses: list[float] = []
        infers: list[float] = []
        postprocesses: list[float] = []
        last_emit = time.perf_counter()

        for idx in progress_iter(
            range(runs),
            desc="Latency",
            unit="iter",
            disable=not self.config.benchmark.show_progress,
        ):
            result = self.model.run_with_details(sample)
            timings = result.timings
            totals.append(float(timings["total_ms"]))
            preprocesses.append(float(timings["preprocess_ms"]))
            infers.append(float(timings["infer_ms"]))
            postprocesses.append(float(timings["postprocess_ms"]))

            if self._stream_json or self._on_event is not None:
                now = time.perf_counter()
                if (now - last_emit) >= self._event_interval_s or idx == runs - 1:
                    recent = totals[-16:]
                    mean_recent = sum(recent) / len(recent)
                    rolling_fps = 1000.0 / mean_recent if mean_recent > 0.0 else 0.0
                    self._emit_progress(
                        stage="latency",
                        current=idx + 1,
                        total=runs,
                        fps=rolling_fps,
                    )
                    last_emit = now

        arr = np.asarray(totals, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

        mean_pre = float(np.mean(preprocesses))
        mean_infer = float(np.mean(infers))
        mean_post = float(np.mean(postprocesses))
        infer_post_samples = [i + p for i, p in zip(infers, postprocesses)]
        mean_infer_post = float(np.mean(infer_post_samples)) if infer_post_samples else 0.0

        proc_name = str(self.config.processing.name or "").strip().lower()
        proc_obj = getattr(self.model, "processing", None)
        has_active_postproc = (
            proc_name not in ("", "none", "empty")
            and not isinstance(proc_obj, EmptyProcessing)
        )

        model_fps = 1000.0 / mean_infer if mean_infer > 0.0 else None
        postprocess_fps = (
            1000.0 / mean_post
            if (has_active_postproc and mean_post > 0.0)
            else None
        )
        combined_fps = 1000.0 / mean_infer_post if mean_infer_post > 0.0 else None

        logger.info(
            "Stage FPS — Model: %s | Postprocess: %s | Combined (Model+Post): %s",
            f"{model_fps:.2f}" if model_fps is not None else "N/A",
            f"{postprocess_fps:.2f}" if postprocess_fps is not None else "N/A",
            f"{combined_fps:.2f}" if combined_fps is not None else "N/A",
        )

        return LatencyMetrics(
            runs=runs,
            mean_ms=mean_ms,
            std_ms=float(np.std(arr)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            mean_preprocess_ms=mean_pre,
            mean_infer_ms=mean_infer,
            mean_postprocess_ms=mean_post,
            fps=fps,
            model_fps=model_fps,
            postprocess_fps=postprocess_fps,
            combined_fps=combined_fps,
            mean_infer_postprocess_ms=mean_infer_post,
        )

    @final
    def _run_soak(self, sample: Any) -> SoakMetrics:
        assert self.model is not None
        duration_s = float(self.config.benchmark.soak_duration_s)
        interval_s = self.config.telemetry.interval_ms / 1000.0

        samples: list[TelemetrySample] = []
        frame_timestamps: list[float] = []

        if self.telemetry is not None:
            self.telemetry.start()
            self._telemetry_running = True

        soak_total = round(duration_s, 1)
        pbar = progress_iter(
            total=soak_total,
            desc="Soak",
            unit="s",
            disable=not self.config.benchmark.show_progress,
        )
        start = time.perf_counter()
        next_sample_at = start
        last_pbar_t = start
        last_event_t = start
        last_event_frames = 0
        latest_sample: TelemetrySample | None = None
        reported_s = 0.0
        try:
            while True:
                now = time.perf_counter()
                if now - start >= duration_s:
                    break
                self.model.run(sample)
                done = time.perf_counter()
                frame_timestamps.append(done - start)
                if (
                    self.telemetry is not None
                    and done >= next_sample_at
                ):
                    reading = self.telemetry.sample()
                    if reading is not None:
                        samples.append(reading)
                        latest_sample = reading
                    next_sample_at = done + interval_s
                if done - last_pbar_t >= 0.25:
                    target_s = min(soak_total, round(done - start, 2))
                    delta = max(0.0, target_s - reported_s)
                    if delta > 0.0:
                        pbar.update(delta)
                        reported_s += delta
                    last_pbar_t = done
                if (self._stream_json or self._on_event is not None) and (
                    done - last_event_t >= self._event_interval_s
                ):
                    dt = max(done - last_event_t, 1e-9)
                    df = len(frame_timestamps) - last_event_frames
                    rolling_fps = df / dt
                    self._emit_progress(
                        stage="soak",
                        current=round(min(duration_s, done - start), 2),
                        total=round(duration_s, 2),
                        fps=rolling_fps,
                        temp_c=latest_sample.temp_c if latest_sample is not None else None,
                        power_w=latest_sample.power_w if latest_sample is not None else None,
                    )
                    last_event_t = done
                    last_event_frames = len(frame_timestamps)
        finally:
            remaining = max(0.0, soak_total - reported_s)
            if remaining > 0.0:
                pbar.update(remaining)
            pbar.close()
            if self.telemetry is not None and self._telemetry_running:
                stopped_samples = self.telemetry.stop()
                self._telemetry_running = False
                if not samples and stopped_samples:
                    samples = list(stopped_samples)

        elapsed = max(time.perf_counter() - start, 1e-9)
        total_frames = len(frame_timestamps)
        fps = total_frames / elapsed
        if self._stream_json or self._on_event is not None:
            self._emit_progress(
                stage="soak",
                current=round(duration_s, 2),
                total=round(duration_s, 2),
                fps=fps,
                temp_c=latest_sample.temp_c if latest_sample is not None else None,
                power_w=latest_sample.power_w if latest_sample is not None else None,
            )

        window_s = duration_s * 0.2
        if window_s > 0.0 and total_frames > 0:
            initial_frames = sum(1 for t in frame_timestamps if t <= window_s)
            final_frames = sum(
                1 for t in frame_timestamps if t >= max(0.0, elapsed - window_s)
            )
            initial_fps = initial_frames / window_s
            final_fps = final_frames / window_s
        else:
            initial_fps = fps
            final_fps = fps

        if initial_fps > 0.0:
            thermal_throttle_pct = max(
                0.0, (initial_fps - final_fps) / initial_fps * 100.0
            )
        else:
            thermal_throttle_pct = 0.0

        temps = [s.temp_c for s in samples if s.temp_c is not None]
        powers = [s.power_w for s in samples if s.power_w is not None]

        avg_temp_c = float(np.mean(temps)) if temps else None
        peak_temp_c = float(np.max(temps)) if temps else None
        avg_power_w = float(np.mean(powers)) if powers else None
        peak_power_w = float(np.max(powers)) if powers else None
        fps_per_watt = (
            fps / avg_power_w
            if avg_power_w is not None and avg_power_w > 0.0
            else None
        )

        return SoakMetrics(
            duration_s=elapsed,
            total_frames=total_frames,
            fps=fps,
            initial_fps=initial_fps,
            final_fps=final_fps,
            thermal_throttle_pct=thermal_throttle_pct,
            avg_temp_c=avg_temp_c,
            peak_temp_c=peak_temp_c,
            avg_power_w=avg_power_w,
            peak_power_w=peak_power_w,
            fps_per_watt=fps_per_watt,
            telemetry_scope=self.config.telemetry.source if self.config.telemetry.enabled else "disabled",
            telemetry_samples=[_sample_to_dict(s) for s in samples],
        )

    @final
    def _run_accuracy(self) -> dict[str, float]:
        metrics = self._evaluate_accuracy()
        if not isinstance(metrics, dict):
            raise TypeError(
                f"_evaluate_accuracy() must return dict[str, float], got {type(metrics).__name__}"
            )
        return {str(k): float(v) for k, v in metrics.items()}

    # ----- subclass hooks -----

    def _setup_task(self) -> None:
        """Optional hook for loading task datasets/annotations when accuracy mode is active."""

    def _save_task_artifacts(self, run_dir: Path) -> dict[str, Any] | None:
        """Optional hook to persist task-specific artifacts inside `run_dir` after accuracy mode."""
        return None

    def _get_sample_input(self) -> Any:
        """Generate a synthetic sample input matching the configured model/processing pipeline."""
        assert self.model is not None
        rng = np.random.default_rng(self.config.benchmark.seed)

        if self.config.processing.name.lower() == "none":
            if self.model.input_details:
                raw_shape = next(iter(self.model.input_details.values()))
                concrete_shape = tuple(
                    dim if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 else 1
                    for dim in raw_shape
                )
            else:
                concrete_shape = (1, 3, 640, 640)

            model_dtype = getattr(self.model, "input_dtype", None)
            if model_dtype is not None and np.dtype(model_dtype) == np.uint8:
                return rng.integers(0, 256, size=concrete_shape, dtype=np.uint8)
            return rng.random(size=concrete_shape, dtype=np.float32)

        image_size = self.config.processing.params.get("image_size")
        if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
            h, w = int(image_size[-2]), int(image_size[-1])
        elif self.model.input_details:
            raw_shape = next(iter(self.model.input_details.values()))
            dims = [
                dim if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 else 640
                for dim in raw_shape
            ]
            if len(dims) == 4:
                # NCHW (N, 3, H, W) vs NHWC (N, H, W, 3)
                if dims[1] in (1, 3) and dims[3] not in (1, 3):
                    h, w = dims[2], dims[3]
                else:
                    h, w = dims[1], dims[2]
            elif len(dims) == 3:
                if dims[0] in (1, 3) and dims[2] not in (1, 3):
                    h, w = dims[1], dims[2]
                else:
                    h, w = dims[0], dims[1]
            else:
                h, w = 640, 640
        else:
            h, w = 640, 640

        return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    @abstractmethod
    def _evaluate_accuracy(self) -> dict[str, float]:
        """Run task-specific accuracy evaluation and return scalar metrics."""


class SyntheticBenchmark(BenchmarkCore):
    """Concrete BenchmarkCore for dataset-free latency and soak runs."""

    def _evaluate_accuracy(self) -> dict[str, float]:
        raise ValueError(
            "Accuracy mode requires a dataset-backed benchmark task "
            "(e.g., coco_detection, market_reid), not 'synthetic'."
        )
