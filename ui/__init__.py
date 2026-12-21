"""OnEdge local workstation Web UI package."""

from __future__ import annotations

from ui.deps import CORE_IMPORTS, resolve_required_deps
from ui.devices import DeviceStore, SavedDevice
from ui.history import (
    build_latency_breakdown_chart,
    build_pareto_chart,
    build_soak_timeseries_chart,
    export_rows_csv,
    export_rows_markdown,
    extract_run_row,
    load_local_reports,
)
from ui.runtime_status import STAGE_ORDER, RuntimeStatusState, detect_fallback_warning
from ui.ssh_client import (
    DEFAULT_REMOTE_REPO_PATH,
    EVENT_PREFIX,
    CommandResult,
    SSHCommandRunningError,
    SSHConnectionConfig,
    SSHConnectionError,
    SSHError,
    SSHSession,
    TerminalStreamBuffer,
    build_remote_shell_command,
    format_remote_dir_expr,
    parse_event_line,
    parse_ssh_target,
)
from ui.sync import (
    EXCLUDE_DIRS,
    EXCLUDE_SUFFIXES,
    RUNTIME_INCLUDE,
    build_runtime_archive,
    compute_runtime_hash,
    resolve_repo_root,
)

__all__ = [
    "CommandResult",
    "CORE_IMPORTS",
    "DEFAULT_REMOTE_REPO_PATH",
    "DeviceStore",
    "EVENT_PREFIX",
    "EXCLUDE_DIRS",
    "EXCLUDE_SUFFIXES",
    "RUNTIME_INCLUDE",
    "RuntimeStatusState",
    "STAGE_ORDER",
    "SavedDevice",
    "SSHCommandRunningError",
    "SSHConnectionConfig",
    "SSHConnectionError",
    "SSHError",
    "SSHSession",
    "TerminalStreamBuffer",
    "build_latency_breakdown_chart",
    "build_pareto_chart",
    "build_remote_shell_command",
    "build_runtime_archive",
    "build_soak_timeseries_chart",
    "compute_runtime_hash",
    "detect_fallback_warning",
    "export_rows_csv",
    "export_rows_markdown",
    "extract_run_row",
    "format_remote_dir_expr",
    "load_local_reports",
    "parse_event_line",
    "parse_ssh_target",
    "resolve_repo_root",
    "resolve_required_deps",
]
