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
import os
from pathlib import Path, PurePosixPath
import secrets
import threading
from typing import Any

from ui.components import autoscroll_log_textarea, inject_theme, render_header
from ui.ssh_client import (
    DEFAULT_REMOTE_REPO_PATH,
    SSHConnectionConfig,
    SSHError,
    SSHSession,
    TerminalStreamBuffer,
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


def register_routes(app: Any, run: Any, ui: Any, PlainTextResponse: Any) -> None:
    """Register optional auth middleware and the main OnEdge remote console page."""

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

        log_buffer = TerminalStreamBuffer()
        buffer_lock = threading.Lock()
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
            "history": [],
            "history_idx": -1,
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
                            ui.label("Soak FPS").classes("summary-metric-label")
                            sum_soak_val = ui.label("—").classes("summary-metric-value")
                        with ui.element("div").classes("summary-metric"):
                            ui.label("Accuracy").classes("summary-metric-label")
                            sum_accuracy_val = ui.label("—").classes("summary-metric-value")
                    sum_saved_path_lbl = ui.label("").classes("summary-saved-path")
                summary_card.set_visibility(False)

            # ── Card 3: Live Command Bar & Streaming Terminal Log ─────
            with ui.element("section").classes("tactile-card"):
                with ui.element("div").classes("card-header-row"):
                    ui.html(
                        '<h2 class="config-section-title">'
                        '<span class="material-icons" aria-hidden="true">terminal</span>'
                        "Remote Execution &amp; Terminal Log"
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

                with ui.element("div").classes("field-stack"):
                    ui.html(
                        '<label for="remote-command-input" class="field-label">'
                        "Command (runs inside Remote OnEdge Directory)"
                        "</label>"
                    )
                    with ui.element("div").classes("command-bar-row"):
                        with ui.element("div").classes("command-input-wrap"):
                            cmd_input = (
                                ui.input(placeholder="onedge --config configs/yolov8_coco.yaml…")
                                .props(
                                    'outlined dense input-id="remote-command-input" name="remote_command" '
                                    'autocomplete="off" autocorrect="off" autocapitalize="none" '
                                    'spellcheck="false" enterkeyhint="send"'
                                )
                                .classes("w-full")
                            )
                            with cmd_input.add_slot("prepend"):
                                ui.label("$").classes("command-prompt-prefix")
                        with ui.element("div").classes("command-buttons-group"):
                            run_btn = ui.button("Run", icon="play_arrow").props("color=primary")
                            cancel_btn = ui.button("Cancel", icon="stop").props(
                                "outline color=negative"
                            )
                            clear_btn = ui.button("Clear Log", icon="delete_sweep").props("outline")

                terminal_output = (
                    ui.textarea(value="")
                    .props('readonly outlined aria-label="Remote terminal log output"')
                    .classes("w-full terminal-log-textarea")
                )

        def flush_terminal_log() -> None:
            with buffer_lock:
                if not stream_state["dirty"]:
                    return
                text = log_buffer.getvalue()
                force_bottom = bool(stream_state["force_bottom"])
                stream_state["dirty"] = False
                stream_state["force_bottom"] = False
            autoscroll_log_textarea(ui, terminal_output, text, force_bottom=force_bottom)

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

            run_btn.set_enabled(connected and not busy)
            cancel_btn.set_visibility(running)
            cancel_btn.set_enabled(running)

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
                cmd_input.run_method("focus")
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
            exec_status_pill.set_text("● Setting up env…")
            exec_status_pill.classes(replace="save-indicator saving")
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
                    exec_status_pill.set_text("● Env ready")
                    exec_status_pill.classes(replace="save-indicator saved")
                    append_log_line("[env] Remote .venv setup complete.", force_bottom=True)
                else:
                    stream_state["env_text"] = "env: python3"
                    stream_state["env_cls"] = "save-indicator warning"
                    exec_status_pill.set_text(f"▲ Env exit {code}")
                    exec_status_pill.classes(replace="save-indicator missing")
                    append_log_line(
                        f"[env] Setup exited with status {code}. "
                        "On air-gapped boards, ensure system Python has required packages.",
                        force_bottom=True,
                    )
            except (SSHError, ValueError, OSError) as exc:
                exec_status_pill.set_text("▲ Env error")
                exec_status_pill.classes(replace="save-indicator missing")
                append_log_line(f"[env] Error: {exc}", force_bottom=True)
            finally:
                stream_state["bootstrapping"] = False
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
                    append_log_line(line, force_bottom=True)
                    return

                etype = evt.get("type")
                with buffer_lock:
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
                        stream_state["bench_stage"] = "▲ Error"
                        stream_state["bench_stage_cls"] = "save-indicator missing"
                        stream_state["bench_dirty"] = True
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
                        stream_state["bench_stage"] = "▲ Cancelled"
                        stream_state["bench_stage_cls"] = "save-indicator warning"
                        stream_state["bench_dirty"] = True
                    flush_benchmark_ui()
                    bench_feedback.set_text("Benchmark cancelled by user.")
                    bench_feedback.classes(replace="connection-feedback")
                    append_log_line("[bench] Cancelled by user.", force_bottom=True)
                elif comp is not None:
                    run_id = str(comp.get("run_id") or "")
                    remote_report = str(comp.get("report_path") or "")
                    local_dir = resolve_repo_root() / "results" / run_id
                    saved_local: Path | None = None
                    if remote_report:
                        saved_local = await run.io_bound(
                            lambda: session.download_file(remote_report, local_dir / "report.json")
                        )
                        remote_cfg = str(PurePosixPath(remote_report).parent / "resolved_config.yaml")
                        try:
                            await run.io_bound(
                                lambda: session.download_file(remote_cfg, local_dir / "resolved_config.yaml")
                            )
                        except Exception:
                            pass

                    summary = comp.get("summary") or {}
                    p50 = summary.get("latency_p50_ms")
                    p95 = summary.get("latency_p95_ms")
                    p99 = summary.get("latency_p99_ms")
                    if p50 is not None:
                        sum_latency_val.set_text(f"{p50:.2f} / {p95:.2f} / {p99:.2f} ms")
                    else:
                        sum_latency_val.set_text("—")

                    soak_fps = summary.get("soak_fps")
                    sum_soak_val.set_text(f"{soak_fps:.2f} FPS" if soak_fps is not None else "—")

                    acc = summary.get("accuracy")
                    if isinstance(acc, dict) and acc:
                        acc_parts = [f"{k}={v:.3f}" for k, v in list(acc.items())[:3]]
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
                        stream_state["bench_stage"] = "▲ Error"
                        stream_state["bench_stage_cls"] = "save-indicator missing"
                        stream_state["bench_dirty"] = True
                    flush_benchmark_ui()
                    bench_feedback.set_text(err_msg)
                    bench_feedback.classes(replace="connection-feedback error")
            except (SSHError, ValueError, OSError) as exc:
                with buffer_lock:
                    stream_state["bench_stage"] = "▲ Error"
                    stream_state["bench_stage_cls"] = "save-indicator missing"
                    stream_state["bench_dirty"] = True
                flush_benchmark_ui()
                bench_feedback.set_text(str(exc))
                bench_feedback.classes(replace="connection-feedback error")
                append_log_line(f"[bench] Error: {exc}", force_bottom=True)
            finally:
                stream_state["benchmarking"] = False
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
            exec_status_pill.set_text("● Idle")
            exec_status_pill.classes(replace="save-indicator")
            append_log_line(f"[ssh] Disconnected ({target})", force_bottom=True)
            flush_terminal_log()
            sync_ui_state()

        async def handle_run_command() -> None:
            if not session.is_connected:
                conn_feedback.set_text("Connect to a remote board before running commands.")
                conn_feedback.classes(replace="connection-feedback error")
                return
            if session.is_running:
                return
            if not sync_remote_dir_from_field():
                return

            command_str = str(cmd_input.value or "").strip()
            if not command_str:
                cmd_input.run_method("focus")
                return

            history: list[str] = stream_state["history"]
            if not history or history[-1] != command_str:
                history.append(command_str)
            stream_state["history_idx"] = len(history)
            cmd_input.set_value("")

            active_dir = session.remote_dir
            append_log_line(f"\n[{session.target_label} {active_dir}]$ {command_str}", force_bottom=True)
            flush_terminal_log()

            exec_status_pill.set_text("● Running…")
            exec_status_pill.classes(replace="save-indicator saving")
            run_btn.disable()
            cancel_btn.set_visibility(True)
            cancel_btn.enable()
            connect_btn.disable()

            try:
                result = await run.io_bound(
                    lambda: session.stream_command(
                        command_str,
                        remote_dir=active_dir,
                        on_output=append_log_chunk,
                    )
                )
                flush_terminal_log()
                if result.cancelled:
                    exec_status_pill.set_text("▲ Cancelled")
                    exec_status_pill.classes(replace="save-indicator warning")
                    append_log_line("[ssh] Command cancelled by user.", force_bottom=True)
                elif result.exit_code == 0:
                    exec_status_pill.set_text("● Exit 0")
                    exec_status_pill.classes(replace="save-indicator saved")
                else:
                    code_txt = result.exit_code if result.exit_code is not None else "?"
                    exec_status_pill.set_text(f"▲ Exit {code_txt}")
                    exec_status_pill.classes(replace="save-indicator missing")
                    append_log_line(f"[ssh] Command exited with status {code_txt}.", force_bottom=True)
                flush_terminal_log()
            except (SSHError, ValueError, OSError) as exc:
                exec_status_pill.set_text("▲ Error")
                exec_status_pill.classes(replace="save-indicator missing")
                append_log_line(f"[ssh] Execution error: {exc}", force_bottom=True)
                flush_terminal_log()
            finally:
                sync_ui_state()
                cmd_input.run_method("focus")

        async def handle_cancel_command() -> None:
            cancelled = await run.io_bound(session.cancel_command)
            if cancelled:
                exec_status_pill.set_text("▲ Cancelling…")
                exec_status_pill.classes(replace="save-indicator warning")

        def handle_clear_log() -> None:
            with buffer_lock:
                log_buffer.clear()
                stream_state["dirty"] = False
                stream_state["force_bottom"] = False
            terminal_output.set_value("")

        def handle_history_up() -> None:
            history: list[str] = stream_state["history"]
            if not history:
                return
            idx = max(0, int(stream_state["history_idx"]) - 1)
            stream_state["history_idx"] = idx
            cmd_input.set_value(history[idx])

        def handle_history_down() -> None:
            history: list[str] = stream_state["history"]
            if not history:
                return
            idx = min(len(history), int(stream_state["history_idx"]) + 1)
            stream_state["history_idx"] = idx
            cmd_input.set_value("" if idx >= len(history) else history[idx])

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

        async def handle_command_enter(event: Any) -> None:
            if not _is_ime_composing(event):
                await handle_run_command()

        connect_btn.on("click", handle_connect)
        resync_btn.on("click", handle_resync)
        setup_env_btn.on("click", handle_setup_env)
        disconnect_btn.on("click", handle_disconnect)
        run_bench_btn.on("click", handle_run_benchmark)
        stop_bench_btn.on("click", handle_cancel_command)
        run_btn.on("click", handle_run_command)
        cancel_btn.on("click", handle_cancel_command)
        clear_btn.on("click", handle_clear_log)

        for conn_field in (host_input, user_input, password_input, key_input, remote_dir_input):
            conn_field.on("keydown.enter", handle_connect_enter, ["isComposing"])

        cmd_input.on("keydown.enter", handle_command_enter, ["isComposing"])
        cmd_input.on("keydown.up.prevent", handle_history_up)
        cmd_input.on("keydown.down.prevent", handle_history_down)

        def _tick_ui() -> None:
            flush_terminal_log()
            flush_benchmark_ui()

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
