#!/usr/bin/env python3
"""OnEdge — Local workstation Web UI entry point.

Run locally with:
    python -m ui.app
"""

from __future__ import annotations

import argparse
import atexit
import base64
import binascii
import html
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import threading
from typing import Any
from urllib.parse import quote

from ui.components import autoscroll_log_textarea, inject_theme, render_header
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
from ui.runtime_status import STAGE_ORDER, RuntimeStatusState
from ui.ssh_client import (
    DEFAULT_REMOTE_REPO_PATH,
    SSHConnectionConfig,
    SSHError,
    SSHSession,
    TerminalStreamBuffer,
    format_remote_dir_expr,
    parse_event_line,
    parse_ssh_target,
)
from ui.sync import resolve_repo_root

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_ACTIVE_SESSIONS: set[SSHSession] = set()
_SESSIONS_LOCK = threading.Lock()


def _import_nicegui() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from fastapi import Request
        from fastapi.responses import PlainTextResponse
        from nicegui import app, run, ui
    except ImportError as exc:
        raise ImportError(
            "nicegui is required to run the OnEdge local Web UI. "
            "Install UI dependencies on your workstation with: pip install -e '.[ui]'"
        ) from exc
    return app, run, ui, Request, PlainTextResponse


def is_loopback_address(address: str | None) -> bool:
    """Return True if `address` refers to a local loopback interface."""
    cleaned = str(address or "").strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned in LOOPBACK_HOSTS


def resolve_runtime_bind_config(
    *,
    host_override: str | None = None,
    port_override: int | None = None,
    environ: dict[str, str] | None = None,
    in_docker: bool | None = None,
) -> tuple[str, int]:
    """Resolve `(listen_host, port)` and require `ONEDGE_AUTH_TOKEN` for non-loopback exposure.

    Inside a container (`/.dockerenv`), defaults `listen_host` to `0.0.0.0` so host port
    forwarding (`127.0.0.1:<port>:<port>`) works while still enforcing `ONEDGE_AUTH_TOKEN`
    whenever `ONEDGE_BIND_ADDRESS` or `ONEDGE_HOST` exposes a non-loopback interface.
    """
    env = environ if environ is not None else os.environ
    in_container = Path("/.dockerenv").exists() if in_docker is None else bool(in_docker)

    bind_address = (
        str(env.get("ONEDGE_BIND_ADDRESS") or "127.0.0.1").strip() or "127.0.0.1"
    )
    explicit_host = str(host_override or env.get("ONEDGE_HOST") or "").strip()
    if explicit_host:
        listen_host = explicit_host
    else:
        listen_host = "0.0.0.0" if in_container else bind_address

    effective_public_host = bind_address if (in_container and not explicit_host) else listen_host
    auth_token = str(env.get("ONEDGE_AUTH_TOKEN") or "").strip()
    if (
        not is_loopback_address(bind_address)
        or not is_loopback_address(effective_public_host)
    ) and not auth_token:
        raise RuntimeError(
            f"Refusing to expose OnEdge Web UI on non-loopback address '{effective_public_host}' "
            "without authentication. Bind to 127.0.0.1 (default) or set ONEDGE_AUTH_TOKEN."
        )

    raw_port = port_override if port_override is not None else (env.get("ONEDGE_PORT") or "8080")
    port = int(str(raw_port).strip() or "8080")
    if not (1 <= port <= 65535):
        raise ValueError(f"Port must be between 1 and 65535, got {port}")
    return listen_host, port


def is_request_authorized(headers: Any, expected_token: str) -> bool:
    """Validate incoming `Authorization` header (Bearer or HTTP Basic) against `expected_token`."""
    token = str(expected_token or "").strip()
    if not token:
        return True

    getter = getattr(headers, "get", None)
    auth_header = (
        str(getter("authorization") or getter("Authorization") or "").strip()
        if callable(getter)
        else ""
    )
    if not auth_header:
        return False

    scheme, _, param = auth_header.partition(" ")
    scheme_lower = scheme.lower()
    param = param.strip()
    if scheme_lower == "bearer" and param:
        return secrets.compare_digest(param, token)

    if scheme_lower == "basic" and param:
        try:
            decoded = base64.b64decode(param).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return False
        _, sep, password = decoded.partition(":")
        candidate = password if sep else decoded
        return secrets.compare_digest(candidate, token)

    return False


def _register_session(session: SSHSession) -> None:
    with _SESSIONS_LOCK:
        _ACTIVE_SESSIONS.add(session)


def _unregister_session(session: SSHSession) -> None:
    with _SESSIONS_LOCK:
        _ACTIVE_SESSIONS.discard(session)
    session.disconnect()


def shutdown_all_sessions() -> None:
    """Disconnect all active SSH sessions cleanly on server shutdown."""
    with _SESSIONS_LOCK:
        sessions = list(_ACTIVE_SESSIONS)
        _ACTIVE_SESSIONS.clear()
    for session in sessions:
        session.disconnect()


def _list_local_configs(repo_root: Path) -> list[str]:
    cfg_dir = repo_root / "configs"
    if not cfg_dir.is_dir():
        return []
    files = sorted(
        p.name
        for p in cfg_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    return files


def _safe_run_dir(results_root: Path, run_id: str) -> Path:
    """Resolve `results_root / run_id` safely, rejecting path traversal."""
    cleaned = str(run_id or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid run_id")
    base = results_root.resolve()
    candidate = (base / cleaned).resolve()
    if not candidate.is_relative_to(base) or candidate == base:
        raise ValueError("run_id escapes results directory")
    return candidate


def _safe_sample_path(run_dir: Path, file_name: str) -> Path:
    """Resolve `run_dir / 'samples' / file_name` safely, rejecting path traversal."""
    cleaned = str(file_name or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid sample file_name")
    samples_root = (run_dir / "samples").resolve()
    candidate = (samples_root / cleaned).resolve()
    if not candidate.is_relative_to(samples_root) or candidate == samples_root:
        raise ValueError("Sample path escapes samples directory")
    return candidate


def list_local_failure_runs(results_root: Path) -> list[dict[str, Any]]:
    """Return metadata for local runs in `results_root` that contain `failures.json`."""
    if not results_root.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for entry in results_root.iterdir():
        if not entry.is_dir():
            continue
        failures_file = entry / "failures.json"
        if not failures_file.is_file():
            continue
        item: dict[str, Any] = {
            "run_id": entry.name,
            "mtime": failures_file.stat().st_mtime,
        }
        report_file = entry / "report.json"
        if report_file.is_file():
            try:
                rep = json.loads(report_file.read_text(encoding="utf-8"))
                item["run_name"] = rep.get("run_name")
                item["timestamp_utc"] = rep.get("timestamp_utc")
                item["accuracy"] = rep.get("accuracy")
            except (OSError, json.JSONDecodeError):
                pass
        runs.append(item)
    runs.sort(key=lambda r: float(r.get("mtime", 0.0)), reverse=True)
    return runs


def register_routes(app: Any, run: Any, ui: Any, PlainTextResponse: Any) -> None:
    """Register optional auth middleware, failure inspection APIs, and the main OnEdge UI."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse, JSONResponse

    @app.get("/api/runs")
    async def api_list_runs() -> Any:
        results_root = resolve_repo_root() / "results"
        return JSONResponse({"runs": list_local_failure_runs(results_root)})

    @app.get("/api/runs/{run_id}/failures")
    async def api_get_failures(run_id: str) -> Any:
        results_root = resolve_repo_root() / "results"
        try:
            run_dir = _safe_run_dir(results_root, run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        failures_file = run_dir / "failures.json"
        if not failures_file.is_file():
            raise HTTPException(status_code=404, detail="failures.json not found")
        return JSONResponse(json.loads(failures_file.read_text(encoding="utf-8")))

    @app.get("/api/runs/{run_id}/samples/{file_name}")
    async def api_get_sample_image(run_id: str, file_name: str) -> Any:
        results_root = resolve_repo_root() / "results"
        try:
            run_dir = _safe_run_dir(results_root, run_id)
            sample_file = _safe_sample_path(run_dir, file_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not sample_file.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found")
        return FileResponse(path=str(sample_file))

    @app.middleware("http")
    async def enforce_optional_auth(request: Any, call_next: Any) -> Any:
        expected_token = str(os.environ.get("ONEDGE_AUTH_TOKEN") or "").strip()
        if expected_token and not is_request_authorized(request.headers, expected_token):
            return PlainTextResponse(
                "Authentication required.",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="OnEdge"'},
            )
        return await call_next(request)

    @ui.page("/")
    def index_page(client: Any) -> None:
        ui.run_javascript("document.documentElement.lang = 'en';")
        inject_theme(ui)
        header_conn_badge = render_header(ui)

        session = SSHSession()
        _register_session(session)
        client.on_disconnect(lambda: _unregister_session(session))
        device_store = DeviceStore()
        device_state: dict[str, Any] = {
            "devices": {},
            "suppress_select": False,
        }

        log_buffer = TerminalStreamBuffer()
        buffer_lock = threading.Lock()
        runtime_state = RuntimeStatusState()
        stream_state: dict[str, Any] = {
            "dirty": False,
            "force_bottom": False,
            "connecting": False,
            "syncing": False,
            "bootstrapping": False,
            "benchmarking": False,
            "sync_text": "Not synced",
            "sync_cls": "save-indicator",
            "env_text": "env: —",
            "env_cls": "save-indicator",
            "bench_stage": "Idle",
            "bench_stage_cls": "save-indicator",
            "bench_pct": 0.0,
            "bench_fps": "—",
            "bench_temp": "—",
            "bench_power": "—",
            "bench_dirty": False,
            "complete_event": None,
            "bench_error": None,
        }

        default_host = os.environ.get("ONEDGE_SSH_HOST", "")
        default_port = int(os.environ.get("ONEDGE_SSH_PORT", "22") or "22")
        default_user = os.environ.get("ONEDGE_SSH_USER", "root")
        default_key = os.environ.get("ONEDGE_SSH_KEY", "")
        default_remote_dir = os.environ.get("ONEDGE_REMOTE_DIR", DEFAULT_REMOTE_REPO_PATH)
        session.set_remote_dir(default_remote_dir)

        def append_log_chunk(chunk: str) -> None:
            with buffer_lock:
                log_buffer.append(chunk)
                stream_state["dirty"] = True

        def append_log_line(line: str, *, force_bottom: bool = False) -> None:
            with buffer_lock:
                log_buffer.append_line(line)
                stream_state["dirty"] = True
                if force_bottom:
                    stream_state["force_bottom"] = True

        with ui.element("main").classes("page-container"):
            ui.html('<h1 class="page-title">Remote NPU Console</h1>')
            ui.html(
                '<p class="page-subtitle">'
                "Connect over SSH from your workstation to execute and stream commands inside the remote "
                '<span translate="no">OnEdge</span> directory.'
                "</p>"
            )

            with ui.element("div").classes("inspector-nav-tabs"):
                tab_runner_btn = ui.button("Runner & Console", icon="terminal").props("color=primary")
                tab_inspector_btn = ui.button("Failure Inspector", icon="biotech").props("outline")
                tab_history_btn = ui.button("History & Compare", icon="leaderboard").props("outline")

            runner_view = ui.element("div").classes("w-full")
            history_view = ui.element("div").classes("w-full")
            history_view.set_visibility(False)
            inspector_view = ui.element("div").classes("w-full")
            inspector_view.set_visibility(False)

            def _switch_main_tab(target: str, *, inspect_run_id: str | None = None) -> None:
                runner_view.set_visibility(target == "runner")
                history_view.set_visibility(target == "history")
                inspector_view.set_visibility(target == "inspector")

                for key, btn in (
                    ("runner", tab_runner_btn),
                    ("history", tab_history_btn),
                    ("inspector", tab_inspector_btn),
                ):
                    if key == target:
                        btn.props(remove="outline", add="color=primary")
                    else:
                        btn.props("outline")

                if target == "history":
                    refresh_history_runs()
                    ui.timer(
                        0.06,
                        lambda: history_echart.run_chart_method("resize"),
                        once=True,
                    )
                elif target == "inspector":
                    refresh_inspector_runs(preferred_run_id=inspect_run_id)

            tab_runner_btn.on("click", lambda: _switch_main_tab("runner"))
            tab_history_btn.on("click", lambda: _switch_main_tab("history"))
            tab_inspector_btn.on("click", lambda: _switch_main_tab("inspector"))

            with runner_view:

                # ── Card 1: Target Board SSH Connection ───────────────────
                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        ui.html(
                            '<h2 class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">router</span>'
                            "Target Board Connection"
                            "</h2>"
                        )
                        with ui.element("div").classes("console-meta-pills"):
                            env_badge = (
                                ui.label("env: —")
                                .classes("save-indicator")
                                .props('role="status" aria-live="polite" translate="no"')
                            )
                            sync_badge = (
                                ui.label("Not synced")
                                .classes("save-indicator")
                                .props('role="status" aria-live="polite" translate="no"')
                            )
                            card_conn_pill = ui.label("● Disconnected").classes("save-indicator")

                    with ui.element("div").classes("benchmark-toolbar"):
                        with ui.element("div").classes("field-stack benchmark-preset-wrap"):
                            ui.html(
                                '<label for="saved-device-select" class="field-label">'
                                "Saved Device"
                                "</label>"
                            )
                            device_select = (
                                ui.select(
                                    options={},
                                    value=None,
                                    with_input=False,
                                    clearable=True,
                                )
                                .props('outlined dense input-id="saved-device-select"')
                                .classes("w-full")
                            )
                        with ui.element("div").classes("command-buttons-group"):
                            save_device_btn = (
                                ui.button(icon="bookmark_add")
                                .props('outline aria-label="Save current board"')
                                .classes("icon-action-btn")
                            )
                            with save_device_btn:
                                ui.tooltip("Save current board")

                            delete_device_btn = (
                                ui.button(icon="delete_outline")
                                .props('outline color=negative aria-label="Delete selected device"')
                                .classes("icon-action-btn")
                            )
                            with delete_device_btn:
                                ui.tooltip("Delete selected device")

                    with ui.dialog().props('aria-labelledby="save-device-dialog-title"') as save_device_dialog:
                        with ui.element("div").classes("onedge-modal-card"):
                            ui.html(
                                '<h2 id="save-device-dialog-title" class="config-section-title" style="margin-bottom: 12px;">'
                                '<span class="material-icons" aria-hidden="true">bookmark_add</span>'
                                "Save Device Profile"
                                "</h2>"
                            )
                            with ui.element("div").classes("field-stack"):
                                ui.html('<label for="save-device-name" class="field-label">Device Name</label>')
                                ui.html(
                                    '<span id="save-device-hint" class="field-hint">'
                                    "Saves host, port, username, SSH key path, and remote path. Passwords are never stored."
                                    "</span>"
                                )
                                device_name_input = (
                                    ui.input(placeholder="e.g., RPi5 Hailo-8L…")
                                    .props(
                                        'outlined dense autofocus input-id="save-device-name" name="device_name" '
                                        'aria-describedby="save-device-hint" enterkeyhint="done" autocomplete="off"'
                                    )
                                    .classes("w-full")
                                )
                                save_device_error = (
                                    ui.label("")
                                    .classes("connection-feedback error")
                                    .props('role="alert"')
                                )
                                save_device_error.set_visibility(False)
                            with ui.element("div").classes("modal-actions-row"):
                                cancel_save_device_btn = ui.button("Cancel").props("outline")
                                confirm_save_device_btn = ui.button("Save", icon="check").props("color=primary")

                    with ui.element("div").classes("connection-grid"):
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="ssh-host" class="field-label">SSH Target (Host or user@host)</label>')
                            host_input = (
                                ui.input(value=default_host, placeholder="root@172.16.37.233 or 192.168.1.50…")
                                .props(
                                    'outlined dense input-id="ssh-host" name="ssh_host" '
                                    'autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"'
                                )
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="ssh-port" class="field-label">SSH Port</label>')
                            port_input = (
                                ui.number(value=default_port, min=1, max=65535, precision=0, format="%.0f")
                                .props('outlined dense input-id="ssh-port" name="ssh_port" inputmode="numeric"')
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="ssh-user" class="field-label">Username</label>')
                            user_input = (
                                ui.input(value=default_user, placeholder="root…")
                                .props(
                                    'outlined dense input-id="ssh-user" name="ssh_user" '
                                    'autocomplete="username" autocorrect="off" autocapitalize="none" spellcheck="false"'
                                )
                                .classes("w-full")
                            )

                    with ui.element("div").classes("connection-grid connection-grid--secondary"):
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="ssh-password" class="field-label">Password</label>')
                            password_input = (
                                ui.input(
                                    placeholder="Optional (SSH key / Dropbear root)…",
                                    password=True,
                                    password_toggle_button=True,
                                )
                                .props(
                                    'outlined dense input-id="ssh-password" name="ssh_password" '
                                    'autocomplete="current-password"'
                                )
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="ssh-key" class="field-label">SSH Key Path</label>')
                            key_input = (
                                ui.input(value=default_key, placeholder="~/.ssh/id_ed25519 (optional)…")
                                .props(
                                    'outlined dense input-id="ssh-key" name="ssh_key" '
                                    'autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"'
                                )
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html(
                                '<label for="ssh-remote-dir" class="field-label">Remote Path</label>'
                            )
                            remote_dir_input = (
                                ui.input(value=default_remote_dir, placeholder="~/.onedge_runner…")
                                .props(
                                    'outlined dense input-id="ssh-remote-dir" name="remote_dir" '
                                    'autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"'
                                )
                                .classes("w-full")
                            )

                    with ui.element("div").classes("connection-actions-row"):
                        conn_feedback = (
                            ui.label("Enter board SSH details and click Connect to auto-sync runtime.")
                            .classes("connection-feedback")
                            .props('role="status" aria-live="polite"')
                        )
                        with ui.element("div").classes("command-buttons-group"):
                            resync_btn = ui.button("Re-Sync", icon="sync").props("outline")
                            setup_env_btn = ui.button("Setup Env", icon="build").props("outline")
                            disconnect_btn = ui.button("Disconnect", icon="link_off").props(
                                "outline color=negative"
                            )
                            connect_btn = ui.button("Connect", icon="link").props("color=primary")

                # ── Card 2: Benchmark Runner (YAML + Live Telemetry) ──────
                repo_root_path = resolve_repo_root()
                preset_files = _list_local_configs(repo_root_path)
                initial_preset = preset_files[0] if preset_files else None
                initial_yaml = ""
                if initial_preset is not None:
                    try:
                        initial_yaml = (repo_root_path / "configs" / initial_preset).read_text(
                            encoding="utf-8"
                        )
                    except OSError:
                        initial_yaml = ""

                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        ui.html(
                            '<h2 class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">speed</span>'
                            "Benchmark Runner"
                            "</h2>"
                        )
                        bench_stage_pill = (
                            ui.label("● Idle")
                            .classes("save-indicator")
                            .props('role="status" aria-live="polite"')
                        )

                    with ui.element("div").classes("benchmark-toolbar"):
                        with ui.element("div").classes("field-stack benchmark-preset-wrap"):
                            ui.html(
                                '<label for="bench-preset-select" class="field-label">'
                                "Preset Config (configs/*.yaml)"
                                "</label>"
                            )
                            preset_select = (
                                ui.select(
                                    options=preset_files,
                                    value=initial_preset,
                                    with_input=False,
                                )
                                .props('outlined dense input-id="bench-preset-select"')
                                .classes("w-full")
                            )

                        with ui.element("div").classes("command-buttons-group"):
                            async def handle_yaml_upload(event: Any) -> None:
                                try:
                                    raw_name = str(getattr(event.file, "name", "") or "config.yaml")
                                    fname = Path(raw_name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() not in (".yaml", ".yml"):
                                        raise ValueError("Please upload a .yaml or .yml file.")
                                    raw_bytes = await event.file.read()
                                    text = raw_bytes.decode("utf-8")
                                    yaml_editor.set_value(text)
                                    bench_feedback.set_text(f"Loaded uploaded config: {fname}")
                                    bench_feedback.classes(replace="connection-feedback positive")
                                except Exception as exc:
                                    bench_feedback.set_text(f"Upload failed: {exc}")
                                    bench_feedback.classes(replace="connection-feedback error")
                                finally:
                                    yaml_uploader.reset()

                            yaml_uploader = (
                                ui.upload(
                                    label="Upload YAML",
                                    auto_upload=True,
                                    on_upload=handle_yaml_upload,
                                )
                                .props("accept=.yaml,.yml")
                                .style("display:none")
                            )
                            yaml_file_input = (
                                ui.element("input")
                                .props('type="file" accept=".yaml,.yml"')
                                .style("display:none")
                            )
                            yaml_file_input.on(
                                "change",
                                js_handler=(
                                    f"(e) => {{ const inp = e.target; const u = getElement({yaml_uploader.id}); "
                                    f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
                                    f"inp.value = ''; }}"
                                ),
                            )
                            upload_yaml_btn = (
                                ui.button("Upload YAML", icon="upload_file")
                                .props("outline")
                                .on("click", js_handler=f"() => getHtmlElement({yaml_file_input.id}).click()")
                            )
                            run_bench_btn = ui.button("Run Benchmark", icon="play_arrow").props("color=primary")
                            stop_bench_btn = ui.button("Stop", icon="stop").props("outline color=negative")

                    with ui.element("div").classes("field-stack"):
                        ui.html(
                            '<label for="yaml-config-editor" class="field-label">'
                            "Active Benchmark YAML (uploaded to .onedge_active_config.yaml on run)"
                            "</label>"
                        )
                        yaml_editor = (
                            ui.textarea(value=initial_yaml)
                            .props(
                                'outlined input-id="yaml-config-editor" '
                                'spellcheck="false" autocomplete="off"'
                            )
                            .classes("w-full yaml-editor-textarea")
                        )

                    with ui.element("div").classes("benchmark-progress-wrap"):
                        with ui.element("div").classes("benchmark-progress-header"):
                            bench_feedback = (
                                ui.label("Select or upload a YAML config, then click Run Benchmark.")
                                .classes("connection-feedback")
                                .props('role="status" aria-live="polite"')
                            )
                            bench_pct_label = ui.label("0%").classes("benchmark-pct-label")
                        bench_progress_bar = (
                            ui.linear_progress(value=0.0, show_value=False)
                            .props("rounded size=8px color=primary")
                            .classes("w-full")
                        )

                    with ui.element("div").classes("telemetry-strip"):
                        with ui.element("div").classes("telemetry-tile"):
                            ui.label("Live FPS").classes("telemetry-tile-label")
                            live_fps_val = ui.label("—").classes("telemetry-tile-value")
                        with ui.element("div").classes("telemetry-tile"):
                            ui.label("Temp (°C)").classes("telemetry-tile-label")
                            live_temp_val = ui.label("—").classes("telemetry-tile-value")
                        with ui.element("div").classes("telemetry-tile"):
                            ui.label("Power (W)").classes("telemetry-tile-label")
                            live_power_val = ui.label("—").classes("telemetry-tile-value")

                    with ui.element("div").classes("summary-card") as summary_card:
                        ui.html(
                            '<div class="config-section-title" style="margin-bottom:4px;">'
                            '<span class="material-icons" aria-hidden="true">task_alt</span>'
                            "Run Summary"
                            "</div>"
                        )
                        with ui.element("div").classes("summary-grid"):
                            with ui.element("div").classes("summary-metric"):
                                ui.label("Latency (p50 / p95 / p99)").classes("summary-metric-label")
                                sum_latency_val = ui.label("—").classes("summary-metric-value")
                            with ui.element("div").classes("summary-metric"):
                                ui.label("Stage FPS (Model / Post / Combined)").classes("summary-metric-label")
                                sum_stage_fps_val = ui.label("—").classes("summary-metric-value")
                            with ui.element("div").classes("summary-metric"):
                                ui.label("Soak FPS").classes("summary-metric-label")
                                sum_soak_val = ui.label("—").classes("summary-metric-value")
                            with ui.element("div").classes("summary-metric"):
                                ui.label("Accuracy").classes("summary-metric-label")
                                sum_accuracy_val = ui.label("—").classes("summary-metric-value")
                        with ui.element("div").classes("card-header-row").style("margin-top: 12px; margin-bottom: 0;"):
                            sum_saved_path_lbl = ui.label("").classes("summary-saved-path").style("margin-top: 0;")
                            view_in_history_btn = ui.button("View in History", icon="leaderboard").props("outline")
                            view_in_history_btn.on("click", lambda: _switch_main_tab("history"))
                    summary_card.set_visibility(False)

                # ── Card 3: Read-Only Runtime Status & Debug Log ────────
                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        ui.html(
                            '<h2 class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">terminal</span>'
                            "Runtime Status &amp; Log"
                            "</h2>"
                        )
                        with ui.element("div").classes("console-meta-pills"):
                            cwd_pill = (
                                ui.label(f"cwd: {session.remote_dir}")
                                .classes("cwd-pill")
                                .props('translate="no"')
                            )
                            exec_status_pill = (
                                ui.label("● Idle")
                                .classes("save-indicator")
                                .props('role="status" aria-live="polite"')
                            )
                            exit_code_pill = (
                                ui.label("exit: —")
                                .classes("save-indicator")
                                .props('role="status" aria-live="polite" translate="no"')
                            )
                            clear_btn = ui.button("Clear Log", icon="delete_sweep").props("outline")

                    with ui.element("div").classes("runtime-milestone-strip"):
                        with ui.element("div").classes("runtime-milestone-row"):
                            model_status_pill = (
                                ui.label("Model: —")
                                .classes("save-indicator")
                                .props('role="status" aria-live="polite"')
                            )
                            with ui.element("div").classes("runtime-stage-pills"):
                                stage_milestone_pills: dict[str, Any] = {}
                                for st_key in STAGE_ORDER:
                                    stage_milestone_pills[st_key] = ui.label(
                                        st_key.capitalize()
                                    ).classes("save-indicator")
                        fallback_warning_lbl = (
                            ui.label("")
                            .classes("runtime-fallback-banner")
                            .props('role="status" aria-live="polite"')
                        )
                        fallback_warning_lbl.set_visibility(False)
                        runtime_result_lbl = (
                            ui.label("")
                            .classes("connection-feedback")
                            .props('role="status" aria-live="polite"')
                        )
                        runtime_result_lbl.set_visibility(False)

                    terminal_output = (
                        ui.textarea(value="")
                        .props('readonly outlined aria-label="Runtime debug log output"')
                        .classes("w-full terminal-log-textarea")
                    )

            # ── History & Cross-Board Comparison View (accessible online & offline) ─
            history_state: dict[str, Any] = {
                "reports_by_id": {},
                "all_rows": [],
                "filtered_rows": [],
                "chart_tab": "latency",
                "pareto_x": "latency_p50_ms",
                "suppress_filter": False,
            }

            history_columns: list[dict[str, Any]] = [
                {"name": "run_name", "label": "Run", "field": "run_name", "align": "left", "sortable": True},
                {"name": "board", "label": "Board", "field": "board", "align": "left", "sortable": True},
                {"name": "model", "label": "Model", "field": "model", "align": "left", "sortable": True},
                {"name": "backend", "label": "Backend", "field": "backend", "align": "left", "sortable": True},
                {"name": "task", "label": "Task", "field": "task", "align": "left", "sortable": True},
                {"name": "latency_p50_ms", "label": "p50 (ms)", "field": "latency_p50_ms", "align": "right", "sortable": True},
                {"name": "latency_p95_ms", "label": "p95 (ms)", "field": "latency_p95_ms", "align": "right", "sortable": True},
                {"name": "model_fps", "label": "Model FPS", "field": "model_fps", "align": "right", "sortable": True},
                {"name": "postprocess_fps", "label": "Post FPS", "field": "postprocess_fps", "align": "right", "sortable": True},
                {"name": "combined_fps", "label": "Combined FPS", "field": "combined_fps", "align": "right", "sortable": True},
                {"name": "soak_fps", "label": "Soak FPS", "field": "soak_fps", "align": "right", "sortable": True},
                {"name": "peak_temp_c", "label": "Peak Temp (°C)", "field": "peak_temp_c", "align": "right", "sortable": True},
                {"name": "avg_power_w", "label": "Avg Power (W)", "field": "avg_power_w", "align": "right", "sortable": True},
                {"name": "fps_per_watt", "label": "FPS/W", "field": "fps_per_watt", "align": "right", "sortable": True},
                {"name": "accuracy", "label": "Accuracy", "field": "primary_accuracy_value", "align": "right", "sortable": True},
                {"name": "failures", "label": "Failures", "field": "has_failures", "align": "center", "sortable": False},
            ]

            with history_view:
                # Card A: Run Leaderboard & Filters
                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        ui.html(
                            '<h2 id="history-leaderboard-title" class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">leaderboard</span>'
                            "Run Leaderboard &amp; Filters"
                            "</h2>"
                        )
                        with ui.element("div").classes("command-buttons-group"):
                            hist_refresh_btn = ui.button("Refresh", icon="refresh").props("outline")
                            hist_csv_btn = ui.button("Export CSV", icon="download").props("outline")
                            hist_md_btn = ui.button("Export Markdown", icon="description").props("outline")
                            hist_delete_btn = ui.button("Delete Selected", icon="delete_outline").props(
                                "outline color=negative"
                            )
                            hist_delete_btn.set_enabled(False)

                    with ui.dialog().props('aria-labelledby="delete-runs-dialog-title"') as hist_delete_dialog:
                        with ui.element("div").classes("onedge-modal-card"):
                            ui.html(
                                '<h2 id="delete-runs-dialog-title" class="config-section-title" style="margin-bottom: 12px;">'
                                '<span class="material-icons" aria-hidden="true">delete_forever</span>'
                                "Delete Local Benchmark Runs"
                                "</h2>"
                            )
                            hist_delete_prompt = ui.label("").classes("field-label")
                            ui.label(
                                "This permanently deletes the selected local results/<run_id>/ folder(s) from this workstation."
                            ).classes("field-hint").style("margin-top: 6px;")
                            with ui.element("div").classes("modal-actions-row"):
                                hist_cancel_del_btn = ui.button("Cancel").props("outline autofocus")
                                hist_confirm_del_btn = ui.button("Delete", icon="delete").props("color=negative")

                    with ui.element("div").classes("history-filter-grid"):
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="hist-search-input" class="field-label">Search</label>')
                            hist_search_input = (
                                ui.input(placeholder="Run name, model, or board…")
                                .props(
                                    'outlined dense clearable input-id="hist-search-input" '
                                    'autocomplete="off" spellcheck="false"'
                                )
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="hist-board-select" class="field-label">Board</label>')
                            hist_board_select = (
                                ui.select(options=["All Boards"], value="All Boards", with_input=False)
                                .props('outlined dense input-id="hist-board-select"')
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="hist-backend-select" class="field-label">Backend</label>')
                            hist_backend_select = (
                                ui.select(options=["All Backends"], value="All Backends", with_input=False)
                                .props('outlined dense input-id="hist-backend-select"')
                                .classes("w-full")
                            )
                        with ui.element("div").classes("field-stack"):
                            ui.html('<label for="hist-task-select" class="field-label">Task</label>')
                            hist_task_select = (
                                ui.select(options=["All Tasks"], value="All Tasks", with_input=False)
                                .props('outlined dense input-id="hist-task-select"')
                                .classes("w-full")
                            )

                    hist_status_lbl = (
                        ui.label("No local benchmark runs loaded.")
                        .classes("connection-feedback")
                        .props('role="status" aria-live="polite"')
                        .style("margin-bottom: 12px; display: block;")
                    )

                    with (
                        ui.element("div")
                        .classes("history-table-wrap")
                        .props('tabindex="0" role="region" aria-labelledby="history-leaderboard-title"')
                    ):
                        history_table = ui.table(
                            columns=history_columns,
                            rows=[],
                            row_key="run_id",
                            selection="multiple",
                            pagination=10,
                            on_select=lambda _e: _on_history_selection_change(),
                        ).classes("w-full").props("flat")
                        history_table.add_slot(
                            "body-cell-accuracy",
                            r"""
                            <q-td :props="props">
                                <span>{{ props.row.accuracy_summary || '—' }}</span>
                            </q-td>
                            """,
                        )
                        history_table.add_slot(
                            "body-cell-failures",
                            r"""
                            <q-td :props="props">
                                <q-btn v-if="props.row.has_failures"
                                       flat dense no-caps icon="biotech" label="Inspect" color="primary"
                                       @click.stop="$parent.$emit('inspect_run', props.row.run_id)" />
                                <span v-else style="color: var(--text-muted);">—</span>
                            </q-td>
                            """,
                        )

                # Card B: Interactive Comparison Charts
                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        ui.html(
                            '<h2 class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">stacked_line_chart</span>'
                            "Cross-Board &amp; Model Comparison"
                            "</h2>"
                        )
                        hist_compare_caption = ui.label(
                            "Select runs in the table above to compare."
                        ).classes("field-hint")

                    with ui.element("div").classes("history-chart-toolbar"):
                        with ui.element("div").classes("command-buttons-group"):
                            chart_lat_btn = ui.button("Latency & Stages", icon="bar_chart").props("color=primary")
                            chart_soak_btn = ui.button("Soak & Thermals", icon="thermostat").props("outline")
                            chart_pareto_btn = ui.button(
                                "Accuracy vs. Perf (Pareto)", icon="scatter_plot"
                            ).props("outline")

                        with ui.element("div").classes("field-stack").style("min-width: 210px;") as pareto_controls_wrap:
                            ui.html('<label for="pareto-x-select" class="field-label">Pareto X-Axis</label>')
                            pareto_x_select = (
                                ui.select(
                                    options={
                                        "latency_p50_ms": "Latency p50 (ms)",
                                        "model_fps": "Model FPS",
                                        "postprocess_fps": "Postprocess FPS",
                                        "combined_fps": "Combined FPS",
                                        "soak_fps": "Soak FPS",
                                        "latency_fps": "Latency FPS",
                                        "fps_per_watt": "FPS / Watt",
                                    },
                                    value="latency_p50_ms",
                                    with_input=False,
                                )
                                .props('outlined dense input-id="pareto-x-select"')
                                .classes("w-full")
                            )
                        pareto_controls_wrap.set_visibility(False)

                    with ui.element("div").classes("history-chart-box"):
                        history_echart = ui.echart(
                            build_latency_breakdown_chart([])
                        ).classes("history-echart")

            def _round_table_row(row: dict[str, Any]) -> dict[str, Any]:
                out = dict(row)
                for key, digits in (
                    ("latency_p50_ms", 2),
                    ("latency_p95_ms", 2),
                    ("latency_p99_ms", 2),
                    ("latency_fps", 2),
                    ("model_fps", 2),
                    ("postprocess_fps", 2),
                    ("combined_fps", 2),
                    ("soak_fps", 2),
                    ("peak_temp_c", 1),
                    ("avg_power_w", 2),
                    ("fps_per_watt", 2),
                    ("primary_accuracy_value", 4),
                ):
                    val = out.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        out[key] = round(float(val), digits)
                return out

            def _active_comparison_rows() -> list[dict[str, Any]]:
                selected = list(history_table.selected or [])
                if selected:
                    sel_ids = {str(r.get("run_id") or "") for r in selected}
                    return [r for r in history_state["filtered_rows"] if r["run_id"] in sel_ids]
                return list(history_state["filtered_rows"][:4])

            def _update_history_charts() -> None:
                comp_rows = _active_comparison_rows()
                selected_count = len(history_table.selected or [])
                if selected_count > 0:
                    hist_compare_caption.set_text(f"Comparing {len(comp_rows)} selected run(s).")
                elif comp_rows:
                    hist_compare_caption.set_text(
                        f"Comparing {len(comp_rows)} most recent filtered run(s) — check rows above to customize."
                    )
                else:
                    hist_compare_caption.set_text("No runs available to plot.")

                reports_by_id: dict[str, dict[str, Any]] = history_state["reports_by_id"]
                comp_reports = [
                    reports_by_id[r["run_id"]]
                    for r in comp_rows
                    if r["run_id"] in reports_by_id
                ]

                active_tab = str(history_state["chart_tab"])
                if active_tab == "soak":
                    new_opts = build_soak_timeseries_chart(comp_reports)
                elif active_tab == "pareto":
                    # If user hasn't manually checked rows, plot all filtered runs on Pareto for full frontier view
                    pareto_rows = comp_rows if selected_count > 0 else list(history_state["filtered_rows"])
                    new_opts = build_pareto_chart(
                        pareto_rows,
                        x_metric=str(history_state["pareto_x"]),
                        y_metric="primary_accuracy_value",
                    )
                else:
                    new_opts = build_latency_breakdown_chart(comp_reports)

                history_echart.options.clear()
                history_echart.options.update(new_opts)
                history_echart.update()

            def _set_history_chart_tab(tab_key: str) -> None:
                history_state["chart_tab"] = tab_key
                for k, btn in (
                    ("latency", chart_lat_btn),
                    ("soak", chart_soak_btn),
                    ("pareto", chart_pareto_btn),
                ):
                    if k == tab_key:
                        btn.props(remove="outline", add="color=primary")
                    else:
                        btn.props("outline")
                pareto_controls_wrap.set_visibility(tab_key == "pareto")
                _update_history_charts()

            def _apply_history_filters() -> None:
                if history_state["suppress_filter"]:
                    return
                query = str(hist_search_input.value or "").strip().lower()
                board_f = str(hist_board_select.value or "All Boards")
                backend_f = str(hist_backend_select.value or "All Backends")
                task_f = str(hist_task_select.value or "All Tasks")

                all_rows: list[dict[str, Any]] = history_state["all_rows"]
                filtered: list[dict[str, Any]] = []
                for row in all_rows:
                    if board_f != "All Boards" and row["board"] != board_f:
                        continue
                    if backend_f != "All Backends" and row["backend"] != backend_f:
                        continue
                    if task_f != "All Tasks" and row["task"] != task_f:
                        continue
                    if query:
                        haystack = " ".join(
                            (
                                str(row.get("run_name") or ""),
                                str(row.get("run_id") or ""),
                                str(row.get("model") or ""),
                                str(row.get("board") or ""),
                                str(row.get("backend") or ""),
                                str(row.get("task") or ""),
                            )
                        ).lower()
                        if query not in haystack:
                            continue
                    filtered.append(row)

                history_state["filtered_rows"] = filtered
                display_rows = [_round_table_row(r) for r in filtered]

                prev_sel_ids = {str(r.get("run_id") or "") for r in (history_table.selected or [])}
                history_table.rows = display_rows
                history_table.selected = [r for r in display_rows if r["run_id"] in prev_sel_ids]
                history_table.update()

                hist_delete_btn.set_enabled(bool(history_table.selected))
                hist_csv_btn.set_enabled(bool(filtered))
                hist_md_btn.set_enabled(bool(filtered))

                if not all_rows:
                    hist_status_lbl.set_text(
                        "No local benchmark reports found in results/*/report.json yet."
                    )
                else:
                    hist_status_lbl.set_text(
                        f"Showing {len(filtered)} of {len(all_rows)} local benchmark run(s)."
                    )
                hist_status_lbl.classes(replace="connection-feedback")
                _update_history_charts()

            def refresh_history_runs() -> None:
                results_root = resolve_repo_root() / "results"
                reports = load_local_reports(results_root)
                reports_by_id = {str(r["run_id"]): r for r in reports}
                rows = [extract_run_row(r, str(r["run_id"])) for r in reports]

                history_state["reports_by_id"] = reports_by_id
                history_state["all_rows"] = rows

                boards = ["All Boards"] + sorted({r["board"] for r in rows if r.get("board")})
                backends = ["All Backends"] + sorted({r["backend"] for r in rows if r.get("backend")})
                tasks = ["All Tasks"] + sorted({r["task"] for r in rows if r.get("task")})

                history_state["suppress_filter"] = True
                try:
                    hist_board_select.options = boards
                    if hist_board_select.value not in boards:
                        hist_board_select.value = "All Boards"
                    hist_board_select.update()

                    hist_backend_select.options = backends
                    if hist_backend_select.value not in backends:
                        hist_backend_select.value = "All Backends"
                    hist_backend_select.update()

                    hist_task_select.options = tasks
                    if hist_task_select.value not in tasks:
                        hist_task_select.value = "All Tasks"
                    hist_task_select.update()
                finally:
                    history_state["suppress_filter"] = False

                _apply_history_filters()

            def _on_history_selection_change() -> None:
                hist_delete_btn.set_enabled(bool(history_table.selected))
                _update_history_charts()

            def _rows_for_export() -> list[dict[str, Any]]:
                selected = list(history_table.selected or [])
                if selected:
                    sel_ids = {str(r.get("run_id") or "") for r in selected}
                    return [r for r in history_state["filtered_rows"] if r["run_id"] in sel_ids]
                return list(history_state["filtered_rows"])

            def _handle_export_csv() -> None:
                rows_out = _rows_for_export()
                if not rows_out:
                    return
                csv_content = export_rows_csv(rows_out)
                ui.download.content(csv_content, filename="onedge_comparison.csv", media_type="text/csv")
                hist_status_lbl.set_text(f"Exported {len(rows_out)} run(s) to onedge_comparison.csv.")
                hist_status_lbl.classes(replace="connection-feedback positive")

            def _handle_export_markdown() -> None:
                rows_out = _rows_for_export()
                if not rows_out:
                    return
                md_content = export_rows_markdown(rows_out)
                try:
                    ui.clipboard.write(md_content)
                except Exception:
                    pass
                ui.download.content(md_content, filename="onedge_comparison.md", media_type="text/markdown")
                hist_status_lbl.set_text(
                    f"Exported {len(rows_out)} run(s) to onedge_comparison.md (and copied to clipboard)."
                )
                hist_status_lbl.classes(replace="connection-feedback positive")

            def _open_delete_runs_dialog() -> None:
                selected = list(history_table.selected or [])
                if not selected:
                    return
                hist_delete_prompt.set_text(
                    f"Delete {len(selected)} selected benchmark run(s) from local results/?"
                )
                hist_delete_dialog.open()

            def _confirm_delete_selected_runs() -> None:
                selected = list(history_table.selected or [])
                results_root = resolve_repo_root() / "results"
                deleted = 0
                for item in selected:
                    rid = str(item.get("run_id") or "").strip()
                    if not rid:
                        continue
                    try:
                        run_dir = _safe_run_dir(results_root, rid)
                        if run_dir.is_dir():
                            shutil.rmtree(run_dir)
                            deleted += 1
                    except (ValueError, OSError):
                        continue
                history_table.selected = []
                hist_delete_dialog.close()
                refresh_history_runs()
                hist_status_lbl.set_text(f"Deleted {deleted} local run folder(s).")
                hist_status_lbl.classes(replace="connection-feedback")

            hist_refresh_btn.on("click", refresh_history_runs)
            hist_csv_btn.on("click", _handle_export_csv)
            hist_md_btn.on("click", _handle_export_markdown)
            hist_delete_btn.on("click", _open_delete_runs_dialog)
            hist_cancel_del_btn.on("click", hist_delete_dialog.close)
            hist_confirm_del_btn.on("click", _confirm_delete_selected_runs)

            hist_search_input.on_value_change(lambda _e: _apply_history_filters())
            hist_board_select.on_value_change(lambda _e: _apply_history_filters())
            hist_backend_select.on_value_change(lambda _e: _apply_history_filters())
            hist_task_select.on_value_change(lambda _e: _apply_history_filters())
            history_table.on(
                "inspect_run",
                lambda e: _switch_main_tab("inspector", inspect_run_id=str(e.args or "")),
            )

            chart_lat_btn.on("click", lambda: _set_history_chart_tab("latency"))
            chart_soak_btn.on("click", lambda: _set_history_chart_tab("soak"))
            chart_pareto_btn.on("click", lambda: _set_history_chart_tab("pareto"))

            def _on_pareto_x_change(e: Any) -> None:
                val = getattr(e, "value", None) or pareto_x_select.value or "latency_p50_ms"
                history_state["pareto_x"] = str(val)
                _update_history_charts()

            pareto_x_select.on_value_change(_on_pareto_x_change)
            refresh_history_runs()

            # ── Failure Inspector View (accessible online & offline) ─
            inspector_state: dict[str, Any] = {
                "runs": [],
                "selected_run": None,
                "doc": None,
                "filter": "all",
                "filtered_samples": [],
                "sample_idx": 0,
                "show_gt": True,
                "show_errors": True,
                "show_tp": False,
                "min_score": 0.20,
                "highlight": None,  # ("gt" | "pred", index)
            }

            with inspector_view:
                with ui.element("section").classes("tactile-card"):
                    with ui.element("div").classes("card-header-row"):
                        insp_header_html = ui.html(
                            '<h2 class="config-section-title">'
                            '<span class="material-icons" aria-hidden="true">biotech</span>'
                            "Failure Inspector"
                            "</h2>"
                        )
                        with ui.element("div").classes("command-buttons-group"):
                            insp_refresh_btn = ui.button("Refresh", icon="refresh").props("outline")
                            insp_prev_btn = ui.button("Prev", icon="chevron_left").props("outline")
                            insp_next_btn = ui.button("Next", icon="chevron_right").props("outline")

                    with ui.element("div").classes("benchmark-toolbar"):
                        with ui.element("div").classes("field-stack benchmark-preset-wrap"):
                            ui.html('<label for="insp-run-select" class="field-label">Local Run (results/&lt;run_id&gt;/failures.json)</label>')
                            insp_run_select = (
                                ui.select(options=[], value=None, with_input=False)
                                .props('outlined dense input-id="insp-run-select"')
                                .classes("w-full")
                            )
                        insp_count_label = ui.label("No failure runs loaded.").classes("connection-feedback")

                    insp_summary_strip = ui.element("div").classes("inspector-summary-strip")

                    insp_filter_bar = ui.element("div").classes("command-buttons-group").style("margin-bottom: 12px;")
                    filter_buttons: dict[str, Any] = {}

                    with ui.element("div").classes("inspector-controls-row") as inspector_controls_row:
                        with ui.element("div").classes("command-buttons-group"):
                            chk_gt = ui.checkbox("Ground Truth", value=True)
                            chk_err = ui.checkbox("Errors", value=True)
                            chk_tp = ui.checkbox("Correct (TP)", value=False)
                        with ui.element("div").classes("field-stack").style("min-width: 210px; flex: 0 1 260px;"):
                            insp_score_lbl = ui.label("Min Score: 0.20").classes("field-label")
                            insp_score_slider = ui.slider(min=0.0, max=0.95, step=0.05, value=0.20)

                    with ui.element("div").classes("inspector-workspace"):
                        with ui.element("div"):
                            insp_canvas_html = ui.html(
                                '<div style="padding:32px; color:var(--text-secondary);">'
                                "Select a run with failure samples to inspect predictions."
                                "</div>"
                            )
                            insp_thumb_strip = ui.element("div").classes("inspector-thumb-strip")
                        with ui.element("div"):
                            insp_details_title_html = ui.html(
                                '<div class="config-section-title" style="margin-bottom:8px;">'
                                '<span class="material-icons" aria-hidden="true">list_alt</span>'
                                "Detections &amp; Errors"
                                "</div>"
                            )
                            insp_details_container = ui.element("div").classes("inspector-details-list")

            def _rebuild_filter_buttons(is_reid: bool) -> None:
                specs = (
                    (
                        ("all", "All"),
                        ("rank1_miss", "Rank-1 Miss"),
                        ("low_ap", "Low AP"),
                        ("distractor_hit", "Distractor Hit"),
                    )
                    if is_reid
                    else (
                        ("all", "All"),
                        ("cls", "Wrong Class"),
                        ("loc", "Bad BBox"),
                        ("fn", "Missed"),
                        ("fp", "False Positives"),
                    )
                )
                valid_keys = {k for k, _ in specs}
                if inspector_state["filter"] not in valid_keys:
                    inspector_state["filter"] = "all"
                active_key = str(inspector_state["filter"])

                insp_filter_bar.clear()
                filter_buttons.clear()
                with insp_filter_bar:
                    for fkey, flabel in specs:
                        btn = ui.button(flabel).props(
                            "color=primary" if fkey == active_key else "outline"
                        )
                        btn.on("click", lambda _e, key=fkey: _apply_inspector_filter(key))
                        filter_buttons[fkey] = btn

            _rebuild_filter_buttons(False)

            def _render_inspector_svg() -> None:
                samples = inspector_state["filtered_samples"]
                idx = int(inspector_state["sample_idx"])
                if not samples or idx < 0 or idx >= len(samples):
                    insp_canvas_html.set_content(
                        '<div style="padding:32px; color:var(--text-secondary);">'
                        "No samples match the active filter."
                        "</div>"
                    )
                    insp_details_container.clear()
                    insp_prev_btn.set_enabled(False)
                    insp_next_btn.set_enabled(False)
                    return

                insp_prev_btn.set_enabled(idx > 0)
                insp_next_btn.set_enabled(idx < len(samples) - 1)

                sample = samples[idx]
                run_id = str(inspector_state["selected_run"] or "")
                fname = str(sample.get("file_name") or "")
                img_url = f"/api/runs/{quote(run_id, safe='')}/samples/{quote(fname, safe='')}"
                doc = inspector_state.get("doc") or {}
                is_reid = doc.get("task") == "market_reid"

                if is_reid:
                    insp_canvas_html.set_content(
                        f'<div class="inspector-canvas-box">'
                        f'<img src="{html.escape(img_url)}" alt="{html.escape(fname)}" />'
                        f"</div>"
                    )
                    insp_details_container.clear()
                    q_info = sample.get("query") or {}
                    q_ap = float(sample.get("ap", 0.0))
                    with insp_details_container:
                        ui.label(
                            f"Query: {q_info.get('file_name', fname)} — "
                            f"ID:{q_info.get('pid', '?')} C{q_info.get('cam_id', '?')} | AP {q_ap:.3f}"
                        ).classes("inspector-detail-item").style(
                            "cursor:default; border-left:3px solid var(--accent);"
                        )
                        for entry in sample.get("top_k") or []:
                            rank = int(entry.get("rank", 0))
                            score = float(entry.get("score", 0.0))
                            pid = entry.get("pid", "?")
                            cam = entry.get("cam_id", "?")
                            g_fname = str(entry.get("file_name") or "")
                            if entry.get("match"):
                                tag = "MATCH"
                                border_col = "#34d399"
                            elif entry.get("is_distractor"):
                                tag = "DISTRACTOR"
                                border_col = "#e879f9"
                            else:
                                tag = "MISS"
                                border_col = "#f87171"
                            ui.label(
                                f"#{rank} ID:{pid} C{cam} — sim {score:.3f} [{tag}] ({g_fname})"
                            ).classes("inspector-detail-item").style(
                                f"cursor:default; border-left:3px solid {border_col};"
                            )
                    return

                w = max(1, int(sample.get("width") or 640))
                h = max(1, int(sample.get("height") or 480))
                min_score = float(inspector_state["min_score"])
                highlight = inspector_state["highlight"]

                stroke_base = max(2.0, min(w, h) / 260.0)
                font_px = max(11, int(round(min(w, h) / 42)))

                svg_parts: list[str] = []

                def _draw_box(
                    bbox: list[float],
                    color: str,
                    label_txt: str,
                    *,
                    dashed: bool = False,
                    is_hl: bool = False,
                ) -> None:
                    x1, y1, x2, y2 = [float(v) for v in bbox]
                    bw = max(1.0, x2 - x1)
                    bh = max(1.0, y2 - y1)
                    sw = stroke_base * (2.2 if is_hl else 1.0)
                    dash_attr = ' stroke-dasharray="6 4"' if dashed else ""
                    fill_op = "0.18" if is_hl else "0.04"
                    svg_parts.append(
                        f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                        f'fill="{color}" fill-opacity="{fill_op}" stroke="{color}" '
                        f'stroke-width="{sw:.1f}"{dash_attr} />'
                    )
                    lbl_y = max(font_px + 4, y1 - 3)
                    safe_lbl = html.escape(label_txt)
                    rect_w = max(44.0, len(label_txt) * (font_px * 0.58) + 8.0)
                    svg_parts.append(
                        f'<rect x="{x1:.1f}" y="{lbl_y - font_px - 2:.1f}" '
                        f'width="{rect_w:.1f}" height="{font_px + 5:.1f}" '
                        f'fill="{color}" fill-opacity="0.88" rx="3" />'
                    )
                    svg_parts.append(
                        f'<text x="{x1 + 4:.1f}" y="{lbl_y:.1f}" fill="#0b0d12" '
                        f'font-size="{font_px}" font-weight="700" '
                        f'font-family="ui-monospace, Menlo, monospace">{safe_lbl}</text>'
                    )

                if inspector_state["show_gt"]:
                    for g_idx, gt in enumerate(sample.get("ground_truth") or []):
                        missed = bool(gt.get("missed"))
                        cname = str(gt.get("class_name", gt.get("class_id", "")))
                        lbl = f"GT: {cname}" + (" [MISSED]" if missed else "")
                        _draw_box(
                            gt["bbox"],
                            "#34d399",
                            lbl,
                            dashed=missed,
                            is_hl=(highlight == ("gt", g_idx)),
                        )

                color_map = {
                    "cls": "#e879f9",
                    "loc": "#fbbf24",
                    "fp": "#f87171",
                    "tp": "#38bdf8",
                }
                preds = sample.get("predictions") or []
                for p_idx, pred in enumerate(preds):
                    score = float(pred.get("score", 0.0))
                    if score < min_score:
                        continue
                    etype = str(pred.get("error_type", "fp"))
                    if etype == "tp" and not inspector_state["show_tp"]:
                        continue
                    if etype != "tp" and not inspector_state["show_errors"]:
                        continue
                    cname = str(pred.get("class_name", pred.get("class_id", "")))
                    lbl = f"{cname} {score:.2f} [{etype.upper()}]"
                    _draw_box(
                        pred["bbox"],
                        color_map.get(etype, "#f87171"),
                        lbl,
                        is_hl=(highlight == ("pred", p_idx)),
                    )

                insp_canvas_html.set_content(
                    f'<div class="inspector-canvas-box">'
                    f'<img src="{html.escape(img_url)}" alt="{html.escape(fname)}" />'
                    f'<svg class="inspector-svg-overlay" viewBox="0 0 {w} {h}" '
                    f'preserveAspectRatio="xMidYMid meet">{"".join(svg_parts)}</svg>'
                    f"</div>"
                )

                # Side details list
                insp_details_container.clear()
                with insp_details_container:
                    for p_idx, pred in enumerate(preds):
                        score = float(pred.get("score", 0.0))
                        if score < min_score:
                            continue
                        etype = str(pred.get("error_type", "fp"))
                        if etype == "tp" and not inspector_state["show_tp"]:
                            continue
                        if etype != "tp" and not inspector_state["show_errors"]:
                            continue
                        cname = str(pred.get("class_name", pred.get("class_id", "")))
                        iou = float(pred.get("iou", 0.0))
                        if etype == "cls":
                            desc = (
                                f"Pred: {cname} ({score:.2f}) vs GT: "
                                f"{pred.get('matched_gt_class', '?')} — IoU {iou:.2f} [Wrong Class]"
                            )
                        elif etype == "loc":
                            desc = f"Pred: {cname} ({score:.2f}) — IoU {iou:.2f} [Bad BBox]"
                        elif etype == "fp":
                            desc = f"Pred: {cname} ({score:.2f}) — IoU {iou:.2f} [False Positive]"
                        else:
                            desc = f"Pred: {cname} ({score:.2f}) — IoU {iou:.2f} [TP]"
                        hl_cls = (
                            "inspector-detail-item active"
                            if highlight == ("pred", p_idx)
                            else "inspector-detail-item"
                        )
                        ui.button(
                            desc,
                            on_click=lambda _e, target=("pred", p_idx): _set_inspector_highlight(target),
                        ).props("flat no-caps").classes(hl_cls)

                    for g_idx, gt in enumerate(sample.get("ground_truth") or []):
                        if not gt.get("missed"):
                            continue
                        cname = str(gt.get("class_name", gt.get("class_id", "")))
                        hl_cls = (
                            "inspector-detail-item active"
                            if highlight == ("gt", g_idx)
                            else "inspector-detail-item"
                        )
                        ui.button(
                            f"Missed GT: {cname} [FN]",
                            on_click=lambda _e, target=("gt", g_idx): _set_inspector_highlight(target),
                        ).props("flat no-caps").classes(hl_cls)

            def _set_inspector_highlight(target: tuple[str, int]) -> None:
                inspector_state["highlight"] = (
                    None if inspector_state["highlight"] == target else target
                )
                _render_inspector_svg()

            def _render_inspector_thumbs() -> None:
                insp_thumb_strip.clear()
                samples = inspector_state["filtered_samples"]
                run_id = str(inspector_state["selected_run"] or "")
                active_idx = int(inspector_state["sample_idx"])
                is_reid = (inspector_state.get("doc") or {}).get("task") == "market_reid"
                img_style = ' style="object-position: left center;"' if is_reid else ""
                with insp_thumb_strip:
                    for s_idx, s in enumerate(samples):
                        fname = str(s.get("file_name") or "")
                        img_url = f"/api/runs/{quote(run_id, safe='')}/samples/{quote(fname, safe='')}"
                        errs = ",".join(s.get("primary_errors") or []) or "ok"
                        if is_reid:
                            q_info = s.get("query") or {}
                            thumb_lbl = f"Q#{s.get('image_id')} ID:{q_info.get('pid', '?')} ({errs})"
                        else:
                            thumb_lbl = f"#{s.get('image_id')} ({errs})"
                        cls_name = "inspector-thumb-btn active" if s_idx == active_idx else "inspector-thumb-btn"
                        with ui.element("button").classes(cls_name).on(
                            "click", lambda _e, i=s_idx: _select_inspector_sample(i)
                        ):
                            ui.html(f'<img src="{html.escape(img_url)}" alt="{html.escape(fname)}"{img_style} />')
                            ui.label(thumb_lbl).style(
                                "font-size:0.68rem; color:var(--text-secondary);"
                            )

            def _select_inspector_sample(idx: int) -> None:
                inspector_state["sample_idx"] = idx
                inspector_state["highlight"] = None
                _render_inspector_thumbs()
                _render_inspector_svg()

            def _apply_inspector_filter(fkey: str | None = None) -> None:
                if fkey is not None:
                    inspector_state["filter"] = fkey
                active_filter = str(inspector_state["filter"])
                for k, b in filter_buttons.items():
                    if k == active_filter:
                        b.props(remove="outline", add="color=primary")
                    else:
                        b.props("outline")
                doc = inspector_state["doc"] or {}
                all_samples = list(doc.get("samples") or [])
                if active_filter == "all":
                    filtered = all_samples
                else:
                    filtered = [
                        s
                        for s in all_samples
                        if int((s.get("counts") or {}).get(active_filter, 0)) > 0
                    ]
                inspector_state["filtered_samples"] = filtered
                inspector_state["sample_idx"] = 0
                inspector_state["highlight"] = None
                insp_count_label.set_text(
                    f"Showing {len(filtered)} of {len(all_samples)} failure sample(s)."
                )
                _render_inspector_thumbs()
                _render_inspector_svg()

            def _load_inspector_run(run_id: str | None) -> None:
                inspector_state["selected_run"] = run_id
                insp_summary_strip.clear()
                if not run_id:
                    inspector_state["doc"] = None
                    _rebuild_filter_buttons(False)
                    inspector_controls_row.set_visibility(True)
                    insp_header_html.set_content(
                        '<h2 class="config-section-title">'
                        '<span class="material-icons" aria-hidden="true">biotech</span>'
                        "Failure Inspector"
                        "</h2>"
                    )
                    insp_details_title_html.set_content(
                        '<div class="config-section-title" style="margin-bottom:8px;">'
                        '<span class="material-icons" aria-hidden="true">list_alt</span>'
                        "Detections &amp; Errors"
                        "</div>"
                    )
                    _apply_inspector_filter()
                    return
                results_root = resolve_repo_root() / "results"
                try:
                    run_dir = _safe_run_dir(results_root, run_id)
                    doc = json.loads((run_dir / "failures.json").read_text(encoding="utf-8"))
                except Exception:
                    inspector_state["doc"] = None
                    _rebuild_filter_buttons(False)
                    inspector_controls_row.set_visibility(True)
                    _apply_inspector_filter()
                    return

                inspector_state["doc"] = doc
                is_reid = doc.get("task") == "market_reid"
                _rebuild_filter_buttons(is_reid)
                inspector_controls_row.set_visibility(not is_reid)

                header_title = "Re-ID Failure Inspector" if is_reid else "COCO Failure Inspector"
                insp_header_html.set_content(
                    '<h2 class="config-section-title">'
                    '<span class="material-icons" aria-hidden="true">biotech</span>'
                    f"{header_title}"
                    "</h2>"
                )
                details_title = "Top-K Ranking &amp; Matches" if is_reid else "Detections &amp; Errors"
                insp_details_title_html.set_content(
                    '<div class="config-section-title" style="margin-bottom:8px;">'
                    '<span class="material-icons" aria-hidden="true">list_alt</span>'
                    f"{details_title}"
                    "</div>"
                )

                if not is_reid and doc.get("score_threshold") is not None:
                    val = float(doc["score_threshold"])
                    inspector_state["min_score"] = val
                    insp_score_slider.set_value(val)
                    insp_score_lbl.set_text(f"Min Score: {val:.2f}")

                summary = doc.get("summary") or {}
                with insp_summary_strip:
                    if is_reid:
                        ui.label(f"Rank-1 Miss: {summary.get('total_rank1_miss', 0)}").classes("err-pill err-pill--fp")
                        ui.label(f"Low AP: {summary.get('total_low_ap', 0)}").classes("err-pill err-pill--loc")
                        ui.label(f"Distractor Hit: {summary.get('total_distractor_hit', 0)}").classes("err-pill err-pill--cls")
                    else:
                        ui.label(f"Wrong Class (cls): {summary.get('total_cls', 0)}").classes("err-pill err-pill--cls")
                        ui.label(f"Bad BBox (loc): {summary.get('total_loc', 0)}").classes("err-pill err-pill--loc")
                        ui.label(f"Missed (fn): {summary.get('total_fn', 0)}").classes("err-pill err-pill--fn")
                        ui.label(f"False Positive (fp): {summary.get('total_fp', 0)}").classes("err-pill err-pill--fp")
                _apply_inspector_filter()

            def refresh_inspector_runs(preferred_run_id: str | None = None) -> None:
                runs = list_local_failure_runs(resolve_repo_root() / "results")
                inspector_state["runs"] = runs
                run_ids = [r["run_id"] for r in runs]
                insp_run_select.options = run_ids
                chosen = preferred_run_id if (preferred_run_id in run_ids) else (run_ids[0] if run_ids else None)
                insp_run_select.value = chosen
                insp_run_select.update()
                _load_inspector_run(chosen)

            insp_refresh_btn.on("click", lambda: refresh_inspector_runs(inspector_state["selected_run"]))
            insp_run_select.on_value_change(
                lambda e: _load_inspector_run(getattr(e, "value", None) or insp_run_select.value)
            )
            insp_prev_btn.on(
                "click",
                lambda: _select_inspector_sample(max(0, int(inspector_state["sample_idx"]) - 1)),
            )
            insp_next_btn.on(
                "click",
                lambda: _select_inspector_sample(
                    min(
                        max(0, len(inspector_state["filtered_samples"]) - 1),
                        int(inspector_state["sample_idx"]) + 1,
                    )
                ),
            )

            def _on_overlay_toggle() -> None:
                inspector_state["show_gt"] = bool(chk_gt.value)
                inspector_state["show_errors"] = bool(chk_err.value)
                inspector_state["show_tp"] = bool(chk_tp.value)
                _render_inspector_svg()

            chk_gt.on_value_change(lambda _e: _on_overlay_toggle())
            chk_err.on_value_change(lambda _e: _on_overlay_toggle())
            chk_tp.on_value_change(lambda _e: _on_overlay_toggle())

            def _on_score_change(e: Any) -> None:
                val = float(getattr(e, "value", None) if getattr(e, "value", None) is not None else insp_score_slider.value)
                inspector_state["min_score"] = val
                insp_score_lbl.set_text(f"Min Score: {val:.2f}")
                _render_inspector_svg()

            insp_score_slider.on_value_change(_on_score_change)

        def flush_terminal_log() -> None:
            with buffer_lock:
                if not stream_state["dirty"]:
                    return
                text = log_buffer.getvalue()
                force_bottom = bool(stream_state["force_bottom"])
                stream_state["dirty"] = False
                stream_state["force_bottom"] = False
            autoscroll_log_textarea(ui, terminal_output, text, force_bottom=force_bottom)

        def flush_runtime_status() -> None:
            with buffer_lock:
                if not runtime_state.dirty:
                    return
                status_text = runtime_state.status_text
                status_cls = runtime_state.status_cls
                exit_text = runtime_state.exit_text
                exit_cls = runtime_state.exit_cls
                model_text = runtime_state.model_text
                model_cls = runtime_state.model_cls
                stages_snapshot = dict(runtime_state.stages)
                fallback_warn = runtime_state.fallback_warning
                result_text = runtime_state.result_text
                result_cls = runtime_state.result_cls
                runtime_state.dirty = False

            exec_status_pill.set_text(status_text)
            exec_status_pill.classes(replace=status_cls)
            exit_code_pill.set_text(exit_text)
            exit_code_pill.classes(replace=exit_cls)
            model_status_pill.set_text(model_text)
            model_status_pill.classes(replace=model_cls)

            stage_cls_map = {
                "pending": "save-indicator",
                "active": "save-indicator saving",
                "done": "save-indicator saved",
                "error": "save-indicator missing",
                "skipped": "save-indicator skipped",
            }
            stage_prefix_map = {
                "pending": "",
                "active": "● ",
                "done": "✓ ",
                "error": "▲ ",
                "skipped": "",
            }
            for st_key, pill in stage_milestone_pills.items():
                st_state = stages_snapshot.get(st_key, "pending")
                prefix = stage_prefix_map.get(st_state, "")
                pill.set_text(f"{prefix}{st_key.capitalize()}")
                pill.classes(replace=stage_cls_map.get(st_state, "save-indicator"))

            if fallback_warn:
                fallback_warning_lbl.set_text(f"▲ Delegate / CPU fallback: {fallback_warn}")
                fallback_warning_lbl.set_visibility(True)
            else:
                fallback_warning_lbl.set_visibility(False)

            if result_text:
                runtime_result_lbl.set_text(result_text)
                runtime_result_lbl.classes(replace=result_cls)
                runtime_result_lbl.set_visibility(True)
            else:
                runtime_result_lbl.set_visibility(False)

        def flush_benchmark_ui() -> None:
            with buffer_lock:
                if not stream_state["bench_dirty"]:
                    return
                stage_text = str(stream_state["bench_stage"])
                stage_cls = str(stream_state["bench_stage_cls"])
                pct = float(stream_state["bench_pct"])
                fps_txt = str(stream_state["bench_fps"])
                temp_txt = str(stream_state["bench_temp"])
                power_txt = str(stream_state["bench_power"])
                stream_state["bench_dirty"] = False

            bench_stage_pill.set_text(stage_text)
            bench_stage_pill.classes(replace=stage_cls)
            bench_progress_bar.set_value(max(0.0, min(1.0, pct / 100.0)))
            bench_pct_label.set_text(f"{pct:.0f}%")
            live_fps_val.set_text(fps_txt)
            live_temp_val.set_text(temp_txt)
            live_power_val.set_text(power_txt)

        def _update_sync_badge_from_result(sync_info: dict[str, Any] | None) -> None:
            if not sync_info:
                stream_state["sync_text"] = "Not synced"
                stream_state["sync_cls"] = "save-indicator"
                stream_state["env_text"] = "env: —"
                stream_state["env_cls"] = "save-indicator"
                return
            short_hash = str(sync_info.get("hash") or "")[:7]
            if sync_info.get("synced"):
                stream_state["sync_text"] = f"Synced: {short_hash}"
                stream_state["sync_cls"] = "save-indicator saved"
            else:
                stream_state["sync_text"] = f"Up to date ({short_hash})"
                stream_state["sync_cls"] = "save-indicator saved"

            if "venv_active" in sync_info:
                if sync_info.get("venv_active"):
                    stream_state["env_text"] = "env: .venv"
                    stream_state["env_cls"] = "save-indicator saved"
                else:
                    stream_state["env_text"] = "env: python3"
                    stream_state["env_cls"] = "save-indicator warning"

        def sync_ui_state() -> None:
            connected = session.is_connected
            running = session.is_running
            connecting = bool(stream_state["connecting"])
            syncing = bool(stream_state["syncing"])
            bootstrapping = bool(stream_state["bootstrapping"])
            benchmarking = bool(stream_state["benchmarking"])
            busy = connecting or syncing or bootstrapping or benchmarking or running

            if connecting:
                badge_text = "● Connecting…"
                badge_cls = "save-indicator saving"
            elif syncing:
                badge_text = "● Syncing…"
                badge_cls = "save-indicator saving"
            elif connected:
                badge_text = f"● {session.target_label}"
                badge_cls = "save-indicator saved"
            else:
                badge_text = "● Disconnected"
                badge_cls = "save-indicator"

            header_conn_badge.set_text(badge_text)
            header_conn_badge.classes(replace=badge_cls)
            card_conn_pill.set_text("● Connected" if (connected and not syncing) else badge_text)
            card_conn_pill.classes(replace=badge_cls)
            env_badge.set_text(str(stream_state["env_text"]))
            env_badge.classes(replace=str(stream_state["env_cls"]))
            sync_badge.set_text(str(stream_state["sync_text"]))
            sync_badge.classes(replace=str(stream_state["sync_cls"]))
            cwd_pill.set_text(f"cwd: {session.repo_path}")

            connect_btn.set_enabled(not busy)
            connect_btn.set_text("Reconnect" if connected else "Connect")
            disconnect_btn.set_enabled(connected and not connecting and not syncing)
            resync_btn.set_enabled(connected and not busy)
            setup_env_btn.set_enabled(connected and not busy)

            device_select.set_enabled(not busy)
            save_device_btn.set_enabled(not busy)
            delete_device_btn.set_enabled(bool(device_select.value) and not busy)

            host_input.set_enabled(not busy)
            port_input.set_enabled(not busy)
            user_input.set_enabled(not busy)
            password_input.set_enabled(not busy)
            key_input.set_enabled(not busy)
            remote_dir_input.set_enabled(not busy)

            run_bench_btn.set_enabled(connected and not busy)
            stop_bench_btn.set_visibility(benchmarking or running)
            stop_bench_btn.set_enabled(benchmarking or running)
            preset_select.set_enabled(not busy)
            upload_yaml_btn.set_enabled(not busy)

        def sync_remote_dir_from_field() -> bool:
            raw_dir = str(remote_dir_input.value or "").strip() or DEFAULT_REMOTE_REPO_PATH
            try:
                session.set_remote_dir(raw_dir)
                cwd_pill.set_text(f"cwd: {session.repo_path}")
                return True
            except ValueError as exc:
                conn_feedback.set_text(f"Invalid Remote Path: {exc}")
                conn_feedback.classes(replace="connection-feedback error")
                return False

        remote_dir_input.on("blur", lambda _e: sync_remote_dir_from_field())

        def _refresh_device_options(selected_id: str | None = None) -> None:
            devices = device_store.list_devices()
            device_state["devices"] = {d.id: d for d in devices}
            device_select.options = {d.id: d.label for d in devices}
            chosen = selected_id if (selected_id and selected_id in device_state["devices"]) else None
            device_state["suppress_select"] = True
            try:
                device_select.value = chosen
                device_select.update()
            finally:
                device_state["suppress_select"] = False

        def _parse_current_board_fields() -> tuple[str, str, int, str, str]:
            raw_host = str(host_input.value or "").strip()
            if not raw_host:
                raise ValueError("Enter the target board SSH host or user@host before saving.")
            try:
                default_p = int(port_input.value or 22)
            except (TypeError, ValueError) as exc:
                raise ValueError("SSH Port must be a valid integer between 1 and 65535.") from exc
            if not (1 <= default_p <= 65535):
                raise ValueError("SSH Port must be between 1 and 65535.")

            default_u = str(user_input.value or "").strip() or "root"
            username, host, port = parse_ssh_target(
                raw_host,
                default_username=default_u,
                default_port=default_p,
            )
            key_path = str(key_input.value or "").strip()
            remote_dir = str(remote_dir_input.value or "").strip() or DEFAULT_REMOTE_REPO_PATH
            format_remote_dir_expr(remote_dir)
            return username, host, port, key_path, remote_dir

        def handle_open_save_device_dialog() -> None:
            try:
                username, host, _port, _key, _rdir = _parse_current_board_fields()
            except ValueError as exc:
                conn_feedback.set_text(str(exc))
                conn_feedback.classes(replace="connection-feedback error")
                host_input.run_method("focus")
                return

            selected_id = str(device_select.value or "").strip()
            existing_dev = device_state["devices"].get(selected_id)
            suggested_name = existing_dev.name if existing_dev is not None else f"{username}@{host}"

            device_name_input.set_value(suggested_name)
            save_device_error.set_text("")
            save_device_error.set_visibility(False)
            save_device_dialog.open()

        def handle_confirm_save_device() -> None:
            dev_name = str(device_name_input.value or "").strip()
            if not dev_name:
                save_device_error.set_text("Enter a display name for this device.")
                save_device_error.set_visibility(True)
                device_name_input.run_method("focus")
                return

            try:
                username, host, port, key_path, remote_dir = _parse_current_board_fields()
                saved = device_store.upsert_device(
                    SavedDevice(
                        id="",
                        name=dev_name,
                        host=host,
                        port=port,
                        username=username,
                        key_filename=key_path,
                        remote_dir=remote_dir,
                    )
                )
            except (ValueError, OSError) as exc:
                save_device_error.set_text(str(exc))
                save_device_error.set_visibility(True)
                return

            host_input.set_value(saved.host)
            port_input.set_value(saved.port)
            user_input.set_value(saved.username)
            key_input.set_value(saved.key_filename)
            remote_dir_input.set_value(saved.remote_dir)
            sync_remote_dir_from_field()

            _refresh_device_options(selected_id=saved.id)
            save_device_dialog.close()
            sync_ui_state()
            conn_feedback.set_text(
                f"Saved device '{saved.name}' ({saved.username}@{saved.host})."
            )
            conn_feedback.classes(replace="connection-feedback positive")

        def handle_select_device(e: Any) -> None:
            if device_state["suppress_select"]:
                return
            selected_id = e.value if hasattr(e, "value") else device_select.value
            sync_ui_state()
            if not selected_id or selected_id not in device_state["devices"]:
                return

            dev: SavedDevice = device_state["devices"][selected_id]
            host_input.set_value(dev.host)
            port_input.set_value(dev.port)
            user_input.set_value(dev.username)
            password_input.set_value("")
            key_input.set_value(dev.key_filename)
            remote_dir_input.set_value(dev.remote_dir)
            sync_remote_dir_from_field()
            conn_feedback.set_text(
                f"Loaded saved device '{dev.name}' ({dev.username}@{dev.host})."
            )
            conn_feedback.classes(replace="connection-feedback")

        def handle_delete_device() -> None:
            selected_id = str(device_select.value or "").strip()
            if not selected_id:
                return
            dev = device_state["devices"].get(selected_id)
            removed = device_store.delete_device(selected_id)
            _refresh_device_options(selected_id=None)
            sync_ui_state()
            if removed:
                dev_label = dev.name if dev is not None else selected_id
                conn_feedback.set_text(f"Deleted saved device '{dev_label}'.")
                conn_feedback.classes(replace="connection-feedback")

        _refresh_device_options(selected_id=None)
        device_select.on_value_change(handle_select_device)
        save_device_btn.on("click", handle_open_save_device_dialog)
        delete_device_btn.on("click", handle_delete_device)
        cancel_save_device_btn.on("click", save_device_dialog.close)
        confirm_save_device_btn.on("click", handle_confirm_save_device)
        device_name_input.on("keydown.enter", lambda _e: handle_confirm_save_device())
        device_name_input.on(
            "input",
            lambda _e: save_device_error.set_visibility(False),
        )

        def _emit_sync_status(msg: str) -> None:
            append_log_line(f"[sync] {msg}", force_bottom=True)

        async def handle_connect() -> None:
            if stream_state["connecting"] or stream_state["syncing"] or session.is_running:
                return
            raw_host = str(host_input.value or "").strip()
            if not raw_host:
                conn_feedback.set_text("Enter the target board SSH host or user@host to connect.")
                conn_feedback.classes(replace="connection-feedback error")
                host_input.run_method("focus")
                return

            try:
                default_p = int(port_input.value or 22)
            except (TypeError, ValueError):
                conn_feedback.set_text("SSH Port must be a valid integer between 1 and 65535.")
                conn_feedback.classes(replace="connection-feedback error")
                port_input.run_method("focus")
                return

            default_u = str(user_input.value or "").strip() or "root"
            try:
                username, host, port = parse_ssh_target(
                    raw_host,
                    default_username=default_u,
                    default_port=default_p,
                )
            except ValueError as exc:
                conn_feedback.set_text(str(exc))
                conn_feedback.classes(replace="connection-feedback error")
                host_input.run_method("focus")
                return

            password = str(password_input.value or "")
            key_path = str(key_input.value or "").strip() or None
            remote_dir = str(remote_dir_input.value or "").strip() or DEFAULT_REMOTE_REPO_PATH

            stream_state["connecting"] = True
            stream_state["sync_text"] = "Syncing…"
            stream_state["sync_cls"] = "save-indicator saving"
            conn_feedback.set_text(f"Connecting to {username}@{host}:{port} and syncing runtime…")
            conn_feedback.classes(replace="connection-feedback")
            sync_ui_state()

            try:
                cfg = SSHConnectionConfig(
                    host=host,
                    port=port,
                    username=username,
                    password=password if password else None,
                    key_filename=key_path,
                    remote_dir=remote_dir,
                )
                sync_info = await run.io_bound(
                    lambda: session.connect(cfg, auto_sync=True, on_status=_emit_sync_status)
                )
                _update_sync_badge_from_result(sync_info)
                remote_dir_input.set_value(session.repo_path)
                conn_feedback.set_text(
                    f"Connected to {session.target_label} — workspace {session.repo_path}."
                )
                conn_feedback.classes(replace="connection-feedback positive")
                append_log_line(
                    f"[ssh] Connected to {session.target_label} (repo_path={session.repo_path})",
                    force_bottom=True,
                )
                flush_terminal_log()
            except (SSHError, ValueError, OSError) as exc:
                stream_state["sync_text"] = "Sync failed" if session.is_connected else "Not synced"
                stream_state["sync_cls"] = "save-indicator missing" if session.is_connected else "save-indicator"
                conn_feedback.set_text(str(exc))
                conn_feedback.classes(replace="connection-feedback error")
                append_log_line(f"[ssh] Connection error: {exc}", force_bottom=True)
                flush_terminal_log()
            finally:
                stream_state["connecting"] = False
                sync_ui_state()

        async def handle_resync() -> None:
            if not session.is_connected or stream_state["syncing"] or session.is_running:
                return
            if not sync_remote_dir_from_field():
                return
            stream_state["syncing"] = True
            stream_state["sync_text"] = "Syncing…"
            stream_state["sync_cls"] = "save-indicator saving"
            sync_ui_state()
            try:
                sync_info = await run.io_bound(
                    lambda: session.sync_runtime(force=True, on_status=_emit_sync_status)
                )
                _update_sync_badge_from_result(sync_info)
                conn_feedback.set_text(
                    f"Re-synced runtime ({str(sync_info.get('hash', ''))[:7]}) to {session.repo_path}."
                )
                conn_feedback.classes(replace="connection-feedback positive")
            except (SSHError, ValueError, OSError) as exc:
                stream_state["sync_text"] = "Sync failed"
                stream_state["sync_cls"] = "save-indicator missing"
                conn_feedback.set_text(f"Re-sync failed: {exc}")
                conn_feedback.classes(replace="connection-feedback error")
                append_log_line(f"[sync] Error: {exc}", force_bottom=True)
            finally:
                stream_state["syncing"] = False
                flush_terminal_log()
                sync_ui_state()

        async def handle_setup_env() -> None:
            if not session.is_connected or stream_state["bootstrapping"] or session.is_running:
                return
            stream_state["bootstrapping"] = True
            with buffer_lock:
                runtime_state.reset_idle()
                runtime_state.status_text = "● Setting up env…"
                runtime_state.status_cls = "save-indicator saving"
                runtime_state.dirty = True
            flush_runtime_status()
            append_log_line(f"\n[env] Bootstrapping .venv in {session.repo_path}...", force_bottom=True)
            flush_terminal_log()
            sync_ui_state()
            try:
                code = await run.io_bound(
                    lambda: session.bootstrap_env(on_line=lambda _s, chunk: append_log_chunk(chunk))
                )
                flush_terminal_log()
                if code == 0:
                    stream_state["env_text"] = "env: .venv"
                    stream_state["env_cls"] = "save-indicator saved"
                    with buffer_lock:
                        runtime_state.status_text = "● Env ready"
                        runtime_state.status_cls = "save-indicator saved"
                        runtime_state.exit_code = 0
                        runtime_state.exit_text = "exit: 0"
                        runtime_state.exit_cls = "save-indicator saved"
                        runtime_state.dirty = True
                    append_log_line("[env] Remote .venv setup complete.", force_bottom=True)
                else:
                    stream_state["env_text"] = "env: python3"
                    stream_state["env_cls"] = "save-indicator warning"
                    with buffer_lock:
                        runtime_state.status_text = f"▲ Env exit {code}"
                        runtime_state.status_cls = "save-indicator missing"
                        runtime_state.exit_code = code
                        runtime_state.exit_text = f"exit: {code}"
                        runtime_state.exit_cls = "save-indicator missing"
                        runtime_state.dirty = True
                    append_log_line(
                        f"[env] Setup exited with status {code}. "
                        "On air-gapped boards, ensure system Python has required packages.",
                        force_bottom=True,
                    )
            except (SSHError, ValueError, OSError) as exc:
                with buffer_lock:
                    runtime_state.status_text = "▲ Env error"
                    runtime_state.status_cls = "save-indicator missing"
                    runtime_state.dirty = True
                append_log_line(f"[env] Error: {exc}", force_bottom=True)
            finally:
                stream_state["bootstrapping"] = False
                flush_runtime_status()
                flush_terminal_log()
                sync_ui_state()

        def handle_preset_change(event: Any) -> None:
            selected = getattr(event, "value", None) or preset_select.value
            if not selected:
                return
            cfg_path = resolve_repo_root() / "configs" / str(selected)
            if cfg_path.is_file():
                yaml_editor.set_value(cfg_path.read_text(encoding="utf-8"))
                bench_feedback.set_text(f"Loaded preset: configs/{selected}")
                bench_feedback.classes(replace="connection-feedback")

        preset_select.on_value_change(handle_preset_change)

        async def handle_run_benchmark() -> None:
            if not session.is_connected:
                bench_feedback.set_text("Connect to a remote board before running a benchmark.")
                bench_feedback.classes(replace="connection-feedback error")
                return
            if session.is_running or stream_state["benchmarking"]:
                return

            yaml_text = str(yaml_editor.value or "")
            if not yaml_text.strip():
                bench_feedback.set_text("YAML config editor is empty. Select or upload a config first.")
                bench_feedback.classes(replace="connection-feedback error")
                return

            stream_state["benchmarking"] = True
            stream_state["complete_event"] = None
            stream_state["bench_error"] = None
            with buffer_lock:
                runtime_state.reset_for_run()
                stream_state["bench_stage"] = "● Starting…"
                stream_state["bench_stage_cls"] = "save-indicator saving"
                stream_state["bench_pct"] = 0.0
                stream_state["bench_fps"] = "—"
                stream_state["bench_temp"] = "—"
                stream_state["bench_power"] = "—"
                stream_state["bench_dirty"] = True
            summary_card.set_visibility(False)
            bench_feedback.set_text("Uploading config and starting remote benchmark…")
            bench_feedback.classes(replace="connection-feedback")
            flush_runtime_status()
            flush_benchmark_ui()
            sync_ui_state()

            line_buffer = {"rem": ""}

            def _on_bench_chunk(chunk: str) -> None:
                text = line_buffer["rem"] + chunk.replace("\r\n", "\n")
                parts = text.split("\n")
                line_buffer["rem"] = parts.pop()
                for line in parts:
                    _process_bench_line(line)

            def _process_bench_line(line: str) -> None:
                evt = parse_event_line(line)
                if evt is None:
                    with buffer_lock:
                        runtime_state.inspect_log_line(line)
                    append_log_line(line, force_bottom=True)
                    return

                etype = evt.get("type")
                with buffer_lock:
                    runtime_state.apply_event(evt)
                    if etype == "start":
                        stream_state["bench_stage"] = "● Running"
                        stream_state["bench_stage_cls"] = "save-indicator saving"
                    elif etype == "stage":
                        st = str(evt.get("stage") or "").capitalize()
                        status = evt.get("status")
                        if status == "started":
                            stream_state["bench_stage"] = f"● {st}"
                            stream_state["bench_stage_cls"] = "save-indicator saving"
                            stream_state["bench_pct"] = 0.0
                        elif status == "done":
                            stream_state["bench_pct"] = 100.0
                    elif etype == "progress":
                        st = str(evt.get("stage") or "").capitalize()
                        stream_state["bench_stage"] = f"● {st}"
                        stream_state["bench_stage_cls"] = "save-indicator saving"
                        stream_state["bench_pct"] = float(evt.get("pct") or 0.0)
                        fps_v = evt.get("fps")
                        temp_v = evt.get("temp_c")
                        power_v = evt.get("power_w")
                        stream_state["bench_fps"] = f"{float(fps_v):.1f}" if fps_v is not None else "—"
                        stream_state["bench_temp"] = f"{float(temp_v):.1f}" if temp_v is not None else "—"
                        stream_state["bench_power"] = f"{float(power_v):.2f}" if power_v is not None else "—"
                    elif etype == "complete":
                        stream_state["complete_event"] = evt
                        stream_state["bench_stage"] = "● Done"
                        stream_state["bench_stage_cls"] = "save-indicator saved"
                        stream_state["bench_pct"] = 100.0
                    elif etype == "error":
                        stream_state["bench_error"] = str(evt.get("message") or "Benchmark failed")
                        stream_state["bench_stage"] = "▲ Error"
                        stream_state["bench_stage_cls"] = "save-indicator missing"
                    stream_state["bench_dirty"] = True

            try:
                await run.io_bound(
                    lambda: session.upload_text(yaml_text, ".onedge_active_config.yaml")
                )
                with buffer_lock:
                    stream_state["bench_stage"] = "● Preparing Env"
                    stream_state["bench_stage_cls"] = "save-indicator saving"
                    stream_state["bench_dirty"] = True
                flush_benchmark_ui()
                bench_feedback.set_text("Checking and preparing remote dependencies…")
                bench_feedback.classes(replace="connection-feedback")

                deps_ok = await run.io_bound(
                    lambda: session.ensure_config_deps(
                        yaml_text,
                        on_line=lambda _s, chunk: append_log_chunk(chunk),
                    )
                )
                flush_terminal_log()
                python_bin = await run.io_bound(session.detect_python_bin)
                if python_bin == ".venv/bin/python":
                    stream_state["env_text"] = "env: .venv"
                    stream_state["env_cls"] = "save-indicator saved"
                else:
                    stream_state["env_text"] = "env: python3"
                    stream_state["env_cls"] = "save-indicator warning"
                sync_ui_state()

                if not deps_ok:
                    err_msg = (
                        "Failed to install required dependencies on the remote board. "
                        "Check the console log for details."
                    )
                    with buffer_lock:
                        runtime_state.finish_process(1, error_message=err_msg)
                        stream_state["bench_stage"] = "▲ Error"
                        stream_state["bench_stage_cls"] = "save-indicator missing"
                        stream_state["bench_dirty"] = True
                    flush_runtime_status()
                    flush_benchmark_ui()
                    bench_feedback.set_text(err_msg)
                    bench_feedback.classes(replace="connection-feedback error")
                    append_log_line(f"[env] {err_msg}", force_bottom=True)
                    return

                cmd = f"{python_bin} main.py --config .onedge_active_config.yaml --stream-json"
                append_log_line(f"\n[{session.target_label} {session.repo_path}]$ {cmd}", force_bottom=True)
                flush_terminal_log()

                result = await run.io_bound(
                    lambda: session.stream_command(
                        cmd,
                        remote_dir=session.repo_path,
                        on_output=_on_bench_chunk,
                    )
                )
                if line_buffer["rem"].strip():
                    _process_bench_line(line_buffer["rem"])
                    line_buffer["rem"] = ""
                flush_terminal_log()
                flush_benchmark_ui()

                comp = stream_state["complete_event"]
                if result.cancelled:
                    with buffer_lock:
                        runtime_state.finish_process(result.exit_code, cancelled=True)
                        stream_state["bench_stage"] = "▲ Cancelled"
                        stream_state["bench_stage_cls"] = "save-indicator warning"
                        stream_state["bench_dirty"] = True
                    flush_runtime_status()
                    flush_benchmark_ui()
                    bench_feedback.set_text("Benchmark cancelled by user.")
                    bench_feedback.classes(replace="connection-feedback")
                    append_log_line("[bench] Cancelled by user.", force_bottom=True)
                elif comp is not None:
                    with buffer_lock:
                        runtime_state.finish_process(result.exit_code)
                    flush_runtime_status()
                    run_id = str(comp.get("run_id") or "")
                    remote_report = str(comp.get("report_path") or "")
                    local_dir = resolve_repo_root() / "results" / run_id
                    saved_local: Path | None = None
                    if remote_report:
                        saved_local = await run.io_bound(
                            lambda: session.download_file(remote_report, local_dir / "report.json")
                        )
                        remote_run_dir = str(PurePosixPath(remote_report).parent)
                        remote_cfg = f"{remote_run_dir}/resolved_config.yaml"
                        try:
                            await run.io_bound(
                                lambda: session.download_file(remote_cfg, local_dir / "resolved_config.yaml")
                            )
                        except Exception:
                            pass
                        pulled_failures = await run.io_bound(
                            lambda: session.pull_failure_artifacts(
                                remote_run_dir,
                                local_dir,
                                on_status=_emit_sync_status,
                            )
                        )
                        if pulled_failures is not None:
                            refresh_inspector_runs(preferred_run_id=run_id)
                        refresh_history_runs()

                    summary = comp.get("summary") or {}
                    p50 = summary.get("latency_p50_ms")
                    p95 = summary.get("latency_p95_ms")
                    p99 = summary.get("latency_p99_ms")
                    if p50 is not None:
                        sum_latency_val.set_text(f"{p50:.2f} / {p95:.2f} / {p99:.2f} ms")
                    else:
                        sum_latency_val.set_text("—")

                    m_fps = summary.get("model_fps")
                    p_fps = summary.get("postprocess_fps")
                    c_fps = summary.get("combined_fps")
                    if m_fps is not None or p_fps is not None or c_fps is not None:
                        sum_stage_fps_val.set_text(
                            f"{f'{m_fps:.2f}' if m_fps is not None else 'N/A'} / "
                            f"{f'{p_fps:.2f}' if p_fps is not None else 'N/A'} / "
                            f"{f'{c_fps:.2f}' if c_fps is not None else 'N/A'}"
                        )
                    else:
                        sum_stage_fps_val.set_text("—")

                    soak_fps = summary.get("soak_fps")
                    sum_soak_val.set_text(f"{soak_fps:.2f} FPS" if soak_fps is not None else "—")

                    acc = summary.get("accuracy")
                    if isinstance(acc, dict) and acc:
                        metric_items = [
                            (k, v) for k, v in acc.items() if not str(k).startswith("num_")
                        ] or list(acc.items())
                        acc_parts = [f"{k}={v:.3f}" for k, v in metric_items[:4]]
                        sum_accuracy_val.set_text(", ".join(acc_parts))
                    else:
                        sum_accuracy_val.set_text("—")

                    if saved_local is not None:
                        sum_saved_path_lbl.set_text(f"Saved locally: results/{run_id}/report.json")
                        append_log_line(
                            f"[sftp] Downloaded report to results/{run_id}/report.json",
                            force_bottom=True,
                        )
                    else:
                        sum_saved_path_lbl.set_text(f"Completed run: {run_id}")

                    summary_card.set_visibility(True)
                    bench_feedback.set_text(f"Benchmark complete ({run_id}).")
                    bench_feedback.classes(replace="connection-feedback positive")
                else:
                    err_msg = stream_state["bench_error"] or f"Benchmark exited with status {result.exit_code}."
                    with buffer_lock:
                        runtime_state.finish_process(result.exit_code, error_message=err_msg)
                        stream_state["bench_stage"] = "▲ Error"
                        stream_state["bench_stage_cls"] = "save-indicator missing"
                        stream_state["bench_dirty"] = True
                    flush_runtime_status()
                    flush_benchmark_ui()
                    bench_feedback.set_text(err_msg)
                    bench_feedback.classes(replace="connection-feedback error")
            except (SSHError, ValueError, OSError) as exc:
                with buffer_lock:
                    runtime_state.finish_process(None, error_message=str(exc))
                    stream_state["bench_stage"] = "▲ Error"
                    stream_state["bench_stage_cls"] = "save-indicator missing"
                    stream_state["bench_dirty"] = True
                flush_runtime_status()
                flush_benchmark_ui()
                bench_feedback.set_text(str(exc))
                bench_feedback.classes(replace="connection-feedback error")
                append_log_line(f"[bench] Error: {exc}", force_bottom=True)
            finally:
                stream_state["benchmarking"] = False
                flush_runtime_status()
                flush_terminal_log()
                sync_ui_state()

        async def handle_disconnect() -> None:
            target = session.target_label
            await run.io_bound(session.disconnect)
            stream_state["sync_text"] = "Not synced"
            stream_state["sync_cls"] = "save-indicator"
            stream_state["env_text"] = "env: —"
            stream_state["env_cls"] = "save-indicator"
            conn_feedback.set_text("Disconnected from remote board.")
            conn_feedback.classes(replace="connection-feedback")
            with buffer_lock:
                runtime_state.reset_idle()
            flush_runtime_status()
            append_log_line(f"[ssh] Disconnected ({target})", force_bottom=True)
            flush_terminal_log()
            sync_ui_state()

        async def handle_cancel_command() -> None:
            cancelled = await run.io_bound(session.cancel_command)
            if cancelled:
                with buffer_lock:
                    runtime_state.status_text = "▲ Cancelling…"
                    runtime_state.status_cls = "save-indicator warning"
                    runtime_state.dirty = True
                flush_runtime_status()

        def handle_clear_log() -> None:
            with buffer_lock:
                log_buffer.clear()
                stream_state["dirty"] = False
                stream_state["force_bottom"] = False
                runtime_state.fallback_warning = None
                runtime_state.dirty = True
            terminal_output.set_value("")
            flush_runtime_status()

        def _is_ime_composing(event: Any) -> bool:
            args = getattr(event, "args", None)
            if isinstance(args, dict):
                return bool(args.get("isComposing"))
            if isinstance(args, (list, tuple)) and args:
                return bool(args[0])
            return False

        async def handle_connect_enter(event: Any) -> None:
            if not _is_ime_composing(event):
                await handle_connect()

        connect_btn.on("click", handle_connect)
        resync_btn.on("click", handle_resync)
        setup_env_btn.on("click", handle_setup_env)
        disconnect_btn.on("click", handle_disconnect)
        run_bench_btn.on("click", handle_run_benchmark)
        stop_bench_btn.on("click", handle_cancel_command)
        clear_btn.on("click", handle_clear_log)

        for conn_field in (host_input, user_input, password_input, key_input, remote_dir_input):
            conn_field.on("keydown.enter", handle_connect_enter, ["isComposing"])

        def _tick_ui() -> None:
            flush_terminal_log()
            flush_benchmark_ui()
            flush_runtime_status()

        sync_ui_state()
        ui.timer(0.08, _tick_ui)
        ui.timer(2.0, sync_ui_state)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ui.app",
        description="OnEdge local workstation Web UI for remote NPU benchmarking over SSH.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host address (default: 127.0.0.1 or ONEDGE_HOST).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind TCP port (default: 8080 or ONEDGE_PORT).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable NiceGUI auto-reload during development.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    listen_host, port = resolve_runtime_bind_config(
        host_override=args.host,
        port_override=args.port,
    )
    app, run, ui, _Request, PlainTextResponse = _import_nicegui()
    register_routes(app, run, ui, PlainTextResponse)
    atexit.register(shutdown_all_sessions)
    if hasattr(app, "on_shutdown"):
        app.on_shutdown(shutdown_all_sessions)

    ui.run(
        title="OnEdge — Remote NPU Console",
        host=listen_host,
        port=port,
        reload=bool(args.reload),
        show=False,
        favicon="⚡",
    )


if __name__ == "__main__":
    main()
