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
from pathlib import Path
import secrets
import threading
from typing import Any

from ui.components import autoscroll_log_textarea, inject_theme, render_header
from ui.ssh_client import (
    SSHConnectionConfig,
    SSHError,
    SSHSession,
    TerminalStreamBuffer,
)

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
            "history": [],
            "history_idx": -1,
        }

        default_host = os.environ.get("ONEDGE_SSH_HOST", "")
        default_port = int(os.environ.get("ONEDGE_SSH_PORT", "22") or "22")
        default_user = os.environ.get("ONEDGE_SSH_USER", "root")
        default_key = os.environ.get("ONEDGE_SSH_KEY", "")
        default_remote_dir = os.environ.get("ONEDGE_REMOTE_DIR", "~/OnEdge")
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
                    card_conn_pill = ui.label("● Disconnected").classes("save-indicator")

                with ui.element("div").classes("connection-grid"):
                    with ui.element("div").classes("field-stack"):
                        ui.html('<label for="ssh-host" class="field-label">Host / IP Address</label>')
                        host_input = (
                            ui.input(value=default_host, placeholder="192.168.1.50…")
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
                            '<label for="ssh-remote-dir" class="field-label">Remote OnEdge Directory</label>'
                        )
                        remote_dir_input = (
                            ui.input(value=default_remote_dir, placeholder="~/OnEdge…")
                            .props(
                                'outlined dense input-id="ssh-remote-dir" name="remote_dir" '
                                'autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false"'
                            )
                            .classes("w-full")
                        )

                with ui.element("div").classes("connection-actions-row"):
                    conn_feedback = (
                        ui.label("Enter board SSH details and click Connect.")
                        .classes("connection-feedback")
                        .props('role="status" aria-live="polite"')
                    )
                    with ui.element("div").classes("command-buttons-group"):
                        disconnect_btn = ui.button("Disconnect", icon="link_off").props(
                            "outline color=negative"
                        )
                        connect_btn = ui.button("Connect", icon="link").props("color=primary")

            # ── Card 2: Live Command Bar & Streaming Terminal Log ─────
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

        def sync_ui_state() -> None:
            connected = session.is_connected
            running = session.is_running
            connecting = bool(stream_state["connecting"])

            if connecting:
                badge_text = "● Connecting…"
                badge_cls = "save-indicator saving"
            elif connected:
                badge_text = f"● {session.target_label}"
                badge_cls = "save-indicator saved"
            else:
                badge_text = "● Disconnected"
                badge_cls = "save-indicator"

            header_conn_badge.set_text(badge_text)
            header_conn_badge.classes(replace=badge_cls)
            card_conn_pill.set_text("● Connected" if connected else badge_text)
            card_conn_pill.classes(replace=badge_cls)
            cwd_pill.set_text(f"cwd: {session.remote_dir}")

            connect_btn.set_enabled(not connecting and not running)
            connect_btn.set_text("Reconnect" if connected else "Connect")
            disconnect_btn.set_enabled(connected and not connecting)

            host_input.set_enabled(not connecting and not running)
            port_input.set_enabled(not connecting and not running)
            user_input.set_enabled(not connecting and not running)
            password_input.set_enabled(not connecting and not running)
            key_input.set_enabled(not connecting and not running)
            remote_dir_input.set_enabled(not connecting and not running)

            run_btn.set_enabled(connected and not running and not connecting)
            cancel_btn.set_visibility(running)
            cancel_btn.set_enabled(running)

        def sync_remote_dir_from_field() -> bool:
            raw_dir = str(remote_dir_input.value or "").strip() or "~/OnEdge"
            try:
                session.set_remote_dir(raw_dir)
                cwd_pill.set_text(f"cwd: {session.remote_dir}")
                return True
            except ValueError as exc:
                conn_feedback.set_text(f"Invalid Remote OnEdge Directory: {exc}")
                conn_feedback.classes(replace="connection-feedback error")
                return False

        remote_dir_input.on("blur", lambda _e: sync_remote_dir_from_field())

        async def handle_connect() -> None:
            if stream_state["connecting"] or session.is_running:
                return
            host = str(host_input.value or "").strip()
            if not host:
                conn_feedback.set_text("Enter the target board Host / IP address to connect.")
                conn_feedback.classes(replace="connection-feedback error")
                host_input.run_method("focus")
                return

            try:
                port = int(port_input.value or 22)
            except (TypeError, ValueError):
                conn_feedback.set_text("SSH Port must be a valid integer between 1 and 65535.")
                conn_feedback.classes(replace="connection-feedback error")
                port_input.run_method("focus")
                return

            username = str(user_input.value or "").strip() or "root"
            password = str(password_input.value or "")
            key_path = str(key_input.value or "").strip() or None
            remote_dir = str(remote_dir_input.value or "").strip() or "~/OnEdge"

            stream_state["connecting"] = True
            conn_feedback.set_text(f"Connecting to {username}@{host}:{port}…")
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
                await run.io_bound(session.connect, cfg)
                conn_feedback.set_text(
                    f"Connected to {session.target_label} — ready in {session.remote_dir}."
                )
                conn_feedback.classes(replace="connection-feedback positive")
                append_log_line(
                    f"[ssh] Connected to {session.target_label} (remote_dir={session.remote_dir})",
                    force_bottom=True,
                )
                flush_terminal_log()
                cmd_input.run_method("focus")
            except (SSHError, ValueError, OSError) as exc:
                conn_feedback.set_text(str(exc))
                conn_feedback.classes(replace="connection-feedback error")
                append_log_line(f"[ssh] Connection error: {exc}", force_bottom=True)
                flush_terminal_log()
            finally:
                stream_state["connecting"] = False
                sync_ui_state()

        async def handle_disconnect() -> None:
            target = session.target_label
            await run.io_bound(session.disconnect)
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
        disconnect_btn.on("click", handle_disconnect)
        run_btn.on("click", handle_run_command)
        cancel_btn.on("click", handle_cancel_command)
        clear_btn.on("click", handle_clear_log)

        for conn_field in (host_input, user_input, password_input, key_input, remote_dir_input):
            conn_field.on("keydown.enter", handle_connect_enter, ["isComposing"])

        cmd_input.on("keydown.enter", handle_command_enter, ["isComposing"])
        cmd_input.on("keydown.up.prevent", handle_history_up)
        cmd_input.on("keydown.down.prevent", handle_history_down)

        sync_ui_state()
        ui.timer(0.08, flush_terminal_log)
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
