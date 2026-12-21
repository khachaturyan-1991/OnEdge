"""Event-driven runtime status, stage milestones, and fallback warning detection for the UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re
from typing import Any

STAGE_ORDER: tuple[str, ...] = ("warmup", "latency", "soak", "accuracy")

_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bxnnpack\b", re.IGNORECASE),
    re.compile(r"\b(?:falling\s+back|fallback)\s+to\s+cpu\b", re.IGNORECASE),
    re.compile(r"\bcpu\s+fallback\b", re.IGNORECASE),
    re.compile(
        r"\bdelegate\b.*\b(?:fail(?:ed)?|error|unsupported|unavailable|disabled|cpu)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\busing\s+cpu\s+(?:execution|provider|backend)\b", re.IGNORECASE),
)


def detect_fallback_warning(line: str) -> str | None:
    """Return a concise warning string if `line` indicates CPU/XNNPACK fallback or delegate issues."""
    cleaned = str(line or "").strip()
    if not cleaned:
        return None
    for pat in _FALLBACK_PATTERNS:
        if pat.search(cleaned):
            if len(cleaned) > 160:
                return cleaned[:157] + "..."
            return cleaned
    return None


@dataclass
class RuntimeStatusState:
    """Tracks live status pill, exit code, model/delegate state, stage milestones, and outcome."""

    status_text: str = "● Idle"
    status_cls: str = "save-indicator"
    exit_code: int | None = None
    exit_text: str = "exit: —"
    exit_cls: str = "save-indicator"
    model_text: str = "Model: —"
    model_cls: str = "save-indicator"
    model_name: str | None = None
    fallback_warning: str | None = None
    stages: dict[str, str] = field(
        default_factory=lambda: {stage: "pending" for stage in STAGE_ORDER}
    )
    configured_modes: list[str] = field(default_factory=list)
    result_text: str = ""
    result_cls: str = "connection-feedback"
    dirty: bool = False

    def reset_for_run(self) -> None:
        """Reset all runtime indicators cleanly at the start of a new benchmark run."""
        self.status_text = "● Starting…"
        self.status_cls = "save-indicator saving"
        self.exit_code = None
        self.exit_text = "exit: —"
        self.exit_cls = "save-indicator"
        self.model_text = "Model: Loading…"
        self.model_cls = "save-indicator saving"
        self.model_name = None
        self.fallback_warning = None
        self.stages = {stage: "pending" for stage in STAGE_ORDER}
        self.configured_modes = []
        self.result_text = ""
        self.result_cls = "connection-feedback"
        self.dirty = True

    def reset_idle(self) -> None:
        """Return status indicators to idle (e.g., on disconnect)."""
        self.status_text = "● Idle"
        self.status_cls = "save-indicator"
        self.exit_code = None
        self.exit_text = "exit: —"
        self.exit_cls = "save-indicator"
        self.model_text = "Model: —"
        self.model_cls = "save-indicator"
        self.model_name = None
        self.fallback_warning = None
        self.stages = {stage: "pending" for stage in STAGE_ORDER}
        self.configured_modes = []
        self.result_text = ""
        self.result_cls = "connection-feedback"
        self.dirty = True

    def inspect_log_line(self, line: str) -> str | None:
        """Inspect a non-event stdout/stderr line for delegate/CPU fallback warnings."""
        warning = detect_fallback_warning(line)
        if warning is not None:
            self.fallback_warning = warning
            self.dirty = True
        return warning

    def apply_event(self, evt: dict[str, Any]) -> None:
        """Update status, model load outcome, and stage milestones from a parsed stream event."""
        etype = str(evt.get("type") or "").strip().lower()
        if etype == "start":
            raw_model = str(evt.get("model") or "").strip()
            model_name = (
                PurePosixPath(raw_model.replace("\\", "/")).name if raw_model else ""
            )
            self.model_name = model_name or None
            self.model_text = (
                f"Model: Loaded ({model_name})" if model_name else "Model: Loaded"
            )
            self.model_cls = "save-indicator saved"
            self.status_text = "● Running"
            self.status_cls = "save-indicator saving"

            raw_modes = evt.get("modes")
            if isinstance(raw_modes, (list, tuple)):
                modes = [str(m).strip().lower() for m in raw_modes if str(m).strip()]
                self.configured_modes = modes
                for stage in ("latency", "soak", "accuracy"):
                    if stage not in modes:
                        self.stages[stage] = "skipped"
        elif etype == "stage":
            stage = str(evt.get("stage") or "").strip().lower()
            status = str(evt.get("status") or "").strip().lower()
            if stage in self.stages:
                if status == "started":
                    self.stages[stage] = "active"
                    self.status_text = f"● {stage.capitalize()}"
                    self.status_cls = "save-indicator saving"
                elif status == "done":
                    self.stages[stage] = "done"
        elif etype == "progress":
            stage = str(evt.get("stage") or "").strip().lower()
            if stage in self.stages and self.stages[stage] == "pending":
                self.stages[stage] = "active"
            pct = evt.get("pct")
            if stage:
                if pct is not None:
                    self.status_text = f"● {stage.capitalize()} ({float(pct):.0f}%)"
                else:
                    self.status_text = f"● {stage.capitalize()}"
                self.status_cls = "save-indicator saving"
        elif etype == "complete":
            for stage, state in list(self.stages.items()):
                if state == "active":
                    self.stages[stage] = "done"
            self.status_text = "● Complete"
            self.status_cls = "save-indicator saved"

            report_path = str(evt.get("report_path") or "").strip()
            summary = evt.get("summary") if isinstance(evt.get("summary"), dict) else {}
            parts: list[str] = []
            p50 = summary.get("latency_p50_ms")
            if p50 is not None:
                parts.append(f"p50={float(p50):.2f} ms")
            soak_fps = summary.get("soak_fps")
            if soak_fps is not None:
                parts.append(f"soak={float(soak_fps):.1f} FPS")
            acc = summary.get("accuracy")
            if isinstance(acc, dict) and acc:
                acc_items = [
                    (k, v) for k, v in acc.items() if not str(k).startswith("num_")
                ] or list(acc.items())
                for k, v in acc_items[:2]:
                    parts.append(f"{k}={float(v):.3f}")

            summary_str = ", ".join(parts)
            if report_path and summary_str:
                self.result_text = f"Complete ({summary_str}) — {report_path}"
            elif report_path:
                self.result_text = f"Complete — {report_path}"
            elif summary_str:
                self.result_text = f"Complete ({summary_str})"
            else:
                self.result_text = "Complete"
            self.result_cls = "connection-feedback positive"
        elif etype == "error":
            for stage, state in list(self.stages.items()):
                if state == "active":
                    self.stages[stage] = "error"
            if self.model_cls == "save-indicator saving":
                self.model_text = "Model: Load failed"
                self.model_cls = "save-indicator missing"
            self.status_text = "▲ Failed"
            self.status_cls = "save-indicator missing"
            msg = str(evt.get("message") or "Benchmark failed").strip()
            self.result_text = f"Failed: {msg}"
            self.result_cls = "connection-feedback error"
        self.dirty = True

    def finish_process(
        self,
        exit_code: int | None,
        *,
        cancelled: bool = False,
        error_message: str | None = None,
    ) -> None:
        """Finalize status, exit code badge, and outcome after the remote process exits."""
        self.exit_code = exit_code
        if cancelled:
            self.status_text = "▲ Cancelled"
            self.status_cls = "save-indicator warning"
            self.exit_text = (
                f"exit: {exit_code}" if exit_code is not None else "exit: cancelled"
            )
            self.exit_cls = "save-indicator warning"
            for stage, state in list(self.stages.items()):
                if state == "active":
                    self.stages[stage] = "error"
            if not self.result_text:
                self.result_text = "Run cancelled by user."
            self.result_cls = "connection-feedback"
        elif exit_code == 0 and not error_message:
            self.exit_text = "exit: 0"
            self.exit_cls = "save-indicator saved"
            if self.status_text != "● Complete":
                self.status_text = "● Complete"
                self.status_cls = "save-indicator saved"
        else:
            code_txt = str(exit_code) if exit_code is not None else "?"
            self.exit_text = f"exit: {code_txt}"
            self.exit_cls = "save-indicator missing"
            self.status_text = "▲ Failed"
            self.status_cls = "save-indicator missing"
            if self.model_cls == "save-indicator saving":
                self.model_text = "Model: Load failed"
                self.model_cls = "save-indicator missing"
            for stage, state in list(self.stages.items()):
                if state == "active":
                    self.stages[stage] = "error"
            if not self.result_text:
                msg = str(error_message or f"Process exited with status {code_txt}.")
                self.result_text = f"Failed (exit {code_txt}): {msg}"
            elif exit_code is not None and f"exit {exit_code}" not in self.result_text.lower():
                self.result_text = f"{self.result_text} (exit {code_txt})"
            self.result_cls = "connection-feedback error"
        self.dirty = True


__all__ = ["STAGE_ORDER", "RuntimeStatusState", "detect_fallback_warning"]
