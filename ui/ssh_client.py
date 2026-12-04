"""Reusable Paramiko SSH session for executing streaming commands on remote NPU boards.

Designed for broad compatibility with embedded Linux / Yocto (Dropbear) and
standard OpenSSH servers, with zero dependencies on any web/UI framework.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import threading
import time
from typing import Any

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


class SSHError(RuntimeError):
    """Base exception for SSH session errors."""


class SSHConnectionError(SSHError):
    """Raised when connecting fails or an active SSH connection is required."""


class SSHCommandRunningError(SSHError):
    """Raised when attempting to run a command while another command is active."""


@dataclass(frozen=True)
class SSHConnectionConfig:
    """Connection parameters for a remote edge/NPU target board."""

    host: str
    port: int = 22
    username: str = "root"
    password: str | None = None
    key_filename: str | None = None
    remote_dir: str = "~/OnEdge"
    timeout: float = 10.0
    allow_agent: bool = True
    look_for_keys: bool = True
    keepalive_s: int = 15


@dataclass(frozen=True)
class CommandResult:
    """Final result of a remotely executed shell command."""

    command: str
    remote_dir: str
    exit_code: int | None
    output: str
    cancelled: bool = False


def _import_paramiko() -> Any:
    try:
        import paramiko
    except ImportError as exc:
        raise ImportError(
            "paramiko is required for SSH board connections. "
            "Install UI dependencies with: pip install -e '.[ui]'"
        ) from exc
    return paramiko


def _validate_remote_dir(remote_dir: str) -> str:
    if not isinstance(remote_dir, str) or not remote_dir.strip():
        raise ValueError("remote_dir must be a non-empty path string")
    cleaned = remote_dir.strip()
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        raise ValueError("remote_dir must not contain newline or NUL characters")
    return cleaned


def format_remote_dir_expr(remote_dir: str) -> str:
    """Format a remote directory path for POSIX `sh` while preserving `~` expansion."""
    cleaned = _validate_remote_dir(remote_dir)
    if cleaned == "~":
        return "~"
    if cleaned.startswith("~/"):
        subpath = cleaned[2:]
        return f"~/{shlex.quote(subpath)}" if subpath else "~"
    return shlex.quote(cleaned)


def build_remote_shell_command(command: str, remote_dir: str | None = None) -> str:
    """Wrap a user command so it runs unbuffered inside `remote_dir` under POSIX `sh`."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    if "\x00" in command:
        raise ValueError("command must not contain NUL bytes")

    lines = ["export PYTHONUNBUFFERED=1"]
    if remote_dir is not None and remote_dir.strip():
        dir_expr = format_remote_dir_expr(remote_dir)
        lines.append(f"cd {dir_expr} || exit 1")
    lines.append(command)
    return "\n".join(lines)


class TerminalStreamBuffer:
    """Incremental terminal text buffer supporting ANSI stripping and `\\r` progress updates."""

    def __init__(self, *, max_chars: int = 250_000, strip_ansi: bool = True) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self._max_chars = max_chars
        self._strip_ansi = strip_ansi
        self._lines: list[str] = [""]
        self._pending_cr = False

    def clear(self) -> None:
        self._lines = [""]
        self._pending_cr = False

    def append(self, chunk: str) -> str:
        """Append a streamed chunk and return the current rendered text."""
        if not chunk:
            return self.getvalue()

        cleaned = _ANSI_ESCAPE_RE.sub("", chunk) if self._strip_ansi else chunk
        for ch in cleaned:
            if self._pending_cr:
                self._pending_cr = False
                if ch == "\n":
                    self._lines.append("")
                    continue
                if ch == "\r":
                    self._pending_cr = True
                    continue
                # Bare carriage return rewrites the active line (e.g. tqdm progress bars)
                self._lines[-1] = ch
                continue

            if ch == "\r":
                self._pending_cr = True
            elif ch == "\n":
                self._lines.append("")
            else:
                self._lines[-1] += ch

        rendered = "\n".join(self._lines)
        if len(rendered) > self._max_chars:
            trimmed = rendered[-self._max_chars :]
            newline_idx = trimmed.find("\n")
            if newline_idx != -1 and newline_idx < len(trimmed) - 1:
                trimmed = trimmed[newline_idx + 1 :]
            self._lines = trimmed.split("\n")
            rendered = "\n".join(self._lines)
        return rendered

    def append_line(self, line: str) -> str:
        """Append a standalone status/header line cleanly on its own line."""
        if self._pending_cr:
            self._pending_cr = False
        if self._lines[-1]:
            self._lines.append("")
        return self.append(f"{line}\n")

    def getvalue(self) -> str:
        return "\n".join(self._lines)


class SSHSession:
    """Thread-safe SSH session wrapper around Paramiko for remote NPU command streaming."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], Any] | None = None,
        poll_interval_s: float = 0.03,
    ) -> None:
        self._client_factory = client_factory
        self._poll_interval_s = max(0.001, float(poll_interval_s))
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._client: Any = None
        self._config: SSHConnectionConfig | None = None
        self._default_remote_dir: str = "~/OnEdge"
        self._active_channel: Any = None
        self._running: bool = False

    def __enter__(self) -> SSHSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disconnect()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._is_connected_unlocked()

    def _is_connected_unlocked(self) -> bool:
        if self._client is None:
            return False
        get_transport = getattr(self._client, "get_transport", None)
        if not callable(get_transport):
            return False
        transport = get_transport()
        return bool(transport is not None and transport.is_active())

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def config(self) -> SSHConnectionConfig | None:
        with self._lock:
            return self._config

    @property
    def remote_dir(self) -> str:
        with self._lock:
            if self._config is not None:
                return self._config.remote_dir
            return self._default_remote_dir

    @property
    def target_label(self) -> str:
        with self._lock:
            if self._config is None or not self._is_connected_unlocked():
                return "Disconnected"
            return f"{self._config.username}@{self._config.host}:{self._config.port}"

    def set_remote_dir(self, remote_dir: str) -> None:
        """Update the remote working directory used for subsequent commands."""
        cleaned = _validate_remote_dir(remote_dir)
        with self._lock:
            self._default_remote_dir = cleaned
            if self._config is not None:
                self._config = SSHConnectionConfig(
                    host=self._config.host,
                    port=self._config.port,
                    username=self._config.username,
                    password=self._config.password,
                    key_filename=self._config.key_filename,
                    remote_dir=cleaned,
                    timeout=self._config.timeout,
                    allow_agent=self._config.allow_agent,
                    look_for_keys=self._config.look_for_keys,
                    keepalive_s=self._config.keepalive_s,
                )

    def _normalize_config(
        self,
        config: SSHConnectionConfig | None,
        kwargs: dict[str, Any],
    ) -> SSHConnectionConfig:
        if config is not None and kwargs:
            raise ValueError("Pass either an SSHConnectionConfig or keyword arguments, not both")
        raw = config if config is not None else SSHConnectionConfig(**kwargs)

        host = str(raw.host or "").strip()
        if not host or any(ch.isspace() for ch in host):
            raise ValueError("SSH host must be a non-empty hostname or IP address")

        if isinstance(raw.port, bool) or not isinstance(raw.port, int) or not (1 <= raw.port <= 65535):
            raise ValueError(f"SSH port must be an integer between 1 and 65535, got {raw.port!r}")

        username = str(raw.username or "").strip()
        if not username:
            raise ValueError("SSH username must be non-empty")

        key_path: str | None = None
        if raw.key_filename is not None and str(raw.key_filename).strip():
            expanded = Path(str(raw.key_filename).strip()).expanduser()
            key_path = str(expanded)

        password = raw.password
        if password == "":
            # Normalize blank UI password field to None unless explicitly needed
            password = None

        remote_dir = _validate_remote_dir(raw.remote_dir)
        timeout = float(raw.timeout)
        if timeout <= 0:
            raise ValueError("SSH timeout must be positive")

        return SSHConnectionConfig(
            host=host,
            port=raw.port,
            username=username,
            password=password,
            key_filename=key_path,
            remote_dir=remote_dir,
            timeout=timeout,
            allow_agent=bool(raw.allow_agent),
            look_for_keys=bool(raw.look_for_keys),
            keepalive_s=max(0, int(raw.keepalive_s)),
        )

    def _build_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        paramiko = _import_paramiko()
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        return client

    def connect(self, config: SSHConnectionConfig | None = None, **kwargs: Any) -> None:
        """Open an SSH connection to the target board."""
        cfg = self._normalize_config(config, kwargs)
        self.disconnect()

        client = self._build_client()
        connect_kwargs: dict[str, Any] = {
            "hostname": cfg.host,
            "port": cfg.port,
            "username": cfg.username,
            "timeout": cfg.timeout,
            "banner_timeout": cfg.timeout,
            "auth_timeout": cfg.timeout,
            "allow_agent": cfg.allow_agent,
            "look_for_keys": cfg.look_for_keys,
        }
        if cfg.password is not None:
            connect_kwargs["password"] = cfg.password
        if cfg.key_filename is not None:
            connect_kwargs["key_filename"] = cfg.key_filename

        try:
            client.connect(**connect_kwargs)
        except Exception as exc:
            # Embedded Yocto / Dropbear boards often allow passwordless `root` via auth_none
            # or empty-password auth when no SSH keys/passwords are configured.
            if cfg.password is None and cfg.key_filename is None:
                if self._try_passwordless_fallback(client, cfg):
                    exc = None  # type: ignore[assignment]
            if exc is not None:
                try:
                    client.close()
                except Exception:
                    pass
                raise SSHConnectionError(
                    f"Failed to connect to {cfg.username}@{cfg.host}:{cfg.port}: {exc}"
                ) from exc

        transport = client.get_transport() if hasattr(client, "get_transport") else None
        if transport is None or not transport.is_active():
            try:
                client.close()
            except Exception:
                pass
            raise SSHConnectionError(
                f"SSH transport to {cfg.username}@{cfg.host}:{cfg.port} did not become active."
            )

        if cfg.keepalive_s > 0 and hasattr(transport, "set_keepalive"):
            transport.set_keepalive(cfg.keepalive_s)

        with self._lock:
            self._client = client
            self._config = cfg
            self._default_remote_dir = cfg.remote_dir

    @staticmethod
    def _try_passwordless_fallback(client: Any, cfg: SSHConnectionConfig) -> bool:
        """Attempt `auth_none` or empty-password fallback for embedded Dropbear boards."""
        get_transport = getattr(client, "get_transport", None)
        transport = get_transport() if callable(get_transport) else None
        if transport is not None and transport.is_active():
            auth_none = getattr(transport, "auth_none", None)
            if callable(auth_none):
                try:
                    auth_none(cfg.username)
                    if transport.is_authenticated():
                        return True
                except Exception:
                    pass
        try:
            client.connect(
                hostname=cfg.host,
                port=cfg.port,
                username=cfg.username,
                password="",
                timeout=cfg.timeout,
                banner_timeout=cfg.timeout,
                auth_timeout=cfg.timeout,
                allow_agent=False,
                look_for_keys=False,
            )
            return True
        except Exception:
            return False

    def disconnect(self) -> None:
        """Cancel any active command and close the SSH connection."""
        self.cancel_command()
        with self._lock:
            client = self._client
            self._client = None
            self._config = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def open_sftp(self) -> Any:
        """Open and return an SFTPClient on the active connection (for config/report transfers)."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Cannot open SFTP: SSH session is not connected.")
            client = self._client
        try:
            return client.open_sftp()
        except Exception as exc:
            raise SSHConnectionError(f"Failed to open SFTP session: {exc}") from exc

    def cancel_command(self) -> bool:
        """Interrupt and close the currently running remote command, if any."""
        with self._lock:
            if not self._running or self._active_channel is None:
                return False
            self._cancel_event.set()
            channel = self._active_channel

        # Send Ctrl-C first (effective when PTY is active), then INT signal, then close channel
        # so Dropbear and OpenSSH processes terminate and blocking reads wake up immediately.
        for action in (
            lambda: channel.send(b"\x03"),
            lambda: channel.send_signal("INT"),
            lambda: channel.shutdown_write(),
            lambda: channel.close(),
        ):
            try:
                action()
            except Exception:
                pass
        return True

    def iter_command(
        self,
        command: str,
        *,
        remote_dir: str | None = None,
        combine_stderr: bool = True,
        get_pty: bool = False,
        chunk_size: int = 4096,
    ) -> Iterator[str]:
        """Execute `command` in `remote_dir` and yield decoded UTF-8 output chunks live."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            if self._running:
                raise SSHCommandRunningError(
                    "Another command is already running on this SSH session."
                )
            effective_dir = (
                _validate_remote_dir(remote_dir)
                if remote_dir is not None
                else (self._config.remote_dir if self._config is not None else self._default_remote_dir)
            )
            full_cmd = build_remote_shell_command(command, effective_dir)
            transport = self._client.get_transport()
            if transport is None or not transport.is_active():
                raise SSHConnectionError("SSH transport is no longer active.")
            self._running = True
            self._cancel_event.clear()

        channel: Any = None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            channel = transport.open_session()
            with self._lock:
                self._active_channel = channel
                cancelled_early = self._cancel_event.is_set()
            if cancelled_early:
                return

            channel.set_combine_stderr(bool(combine_stderr))
            if get_pty and hasattr(channel, "get_pty"):
                channel.get_pty(term="xterm-256color", width=120, height=36)
            channel.exec_command(full_cmd)

            while True:
                emitted = False
                while channel.recv_ready():
                    raw = channel.recv(chunk_size)
                    if not raw:
                        break
                    text = decoder.decode(raw, final=False)
                    if text:
                        emitted = True
                        yield text

                if not combine_stderr and hasattr(channel, "recv_stderr_ready"):
                    while channel.recv_stderr_ready():
                        raw_err = channel.recv_stderr(chunk_size)
                        if not raw_err:
                            break
                        text_err = decoder.decode(raw_err, final=False)
                        if text_err:
                            emitted = True
                            yield text_err

                if self._cancel_event.is_set():
                    break

                if channel.exit_status_ready():
                    # Drain any trailing bytes still queued in the channel buffers
                    while channel.recv_ready():
                        raw = channel.recv(chunk_size)
                        if not raw:
                            break
                        text = decoder.decode(raw, final=False)
                        if text:
                            yield text
                    if not combine_stderr and hasattr(channel, "recv_stderr_ready"):
                        while channel.recv_stderr_ready():
                            raw_err = channel.recv_stderr(chunk_size)
                            if not raw_err:
                                break
                            text_err = decoder.decode(raw_err, final=False)
                            if text_err:
                                yield text_err
                    break

                if getattr(channel, "closed", False):
                    break

                if not emitted:
                    time.sleep(self._poll_interval_s)

            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
        finally:
            if channel is not None:
                try:
                    channel.close()
                except Exception:
                    pass
            with self._lock:
                self._active_channel = None
                self._running = False

    def stream_command(
        self,
        command: str,
        *,
        remote_dir: str | None = None,
        on_output: Callable[[str], None] | None = None,
        combine_stderr: bool = True,
        get_pty: bool = False,
        chunk_size: int = 4096,
    ) -> CommandResult:
        """Execute `command` inside `remote_dir`, invoking `on_output` per chunk and returning `CommandResult`."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            if self._running:
                raise SSHCommandRunningError(
                    "Another command is already running on this SSH session."
                )
            effective_dir = (
                _validate_remote_dir(remote_dir)
                if remote_dir is not None
                else (self._config.remote_dir if self._config is not None else self._default_remote_dir)
            )
            full_cmd = build_remote_shell_command(command, effective_dir)
            transport = self._client.get_transport()
            if transport is None or not transport.is_active():
                raise SSHConnectionError("SSH transport is no longer active.")
            self._running = True
            self._cancel_event.clear()

        chunks: list[str] = []
        exit_code: int | None = None
        channel: Any = None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def _emit(raw_bytes: bytes, *, final: bool = False) -> None:
            text = decoder.decode(raw_bytes, final=final)
            if text:
                chunks.append(text)
                if on_output is not None:
                    on_output(text)

        try:
            channel = transport.open_session()
            with self._lock:
                self._active_channel = channel
                cancelled_early = self._cancel_event.is_set()

            if not cancelled_early:
                channel.set_combine_stderr(bool(combine_stderr))
                if get_pty and hasattr(channel, "get_pty"):
                    channel.get_pty(term="xterm-256color", width=120, height=36)
                channel.exec_command(full_cmd)

                while True:
                    emitted = False
                    while channel.recv_ready():
                        raw = channel.recv(chunk_size)
                        if not raw:
                            break
                        emitted = True
                        _emit(raw)

                    if not combine_stderr and hasattr(channel, "recv_stderr_ready"):
                        while channel.recv_stderr_ready():
                            raw_err = channel.recv_stderr(chunk_size)
                            if not raw_err:
                                break
                            emitted = True
                            _emit(raw_err)

                    if self._cancel_event.is_set():
                        break

                    if channel.exit_status_ready():
                        while channel.recv_ready():
                            raw = channel.recv(chunk_size)
                            if not raw:
                                break
                            _emit(raw)
                        if not combine_stderr and hasattr(channel, "recv_stderr_ready"):
                            while channel.recv_stderr_ready():
                                raw_err = channel.recv_stderr(chunk_size)
                                if not raw_err:
                                    break
                                _emit(raw_err)
                        exit_code = int(channel.recv_exit_status())
                        break

                    if getattr(channel, "closed", False):
                        if channel.exit_status_ready():
                            exit_code = int(channel.recv_exit_status())
                        break

                    if not emitted:
                        time.sleep(self._poll_interval_s)

                _emit(b"", final=True)
        finally:
            cancelled = self._cancel_event.is_set()
            if channel is not None:
                try:
                    channel.close()
                except Exception:
                    pass
            with self._lock:
                self._active_channel = None
                self._running = False

        return CommandResult(
            command=command,
            remote_dir=effective_dir,
            exit_code=None if cancelled else exit_code,
            output="".join(chunks),
            cancelled=cancelled,
        )


__all__ = [
    "CommandResult",
    "SSHCommandRunningError",
    "SSHConnectionConfig",
    "SSHConnectionError",
    "SSHError",
    "SSHSession",
    "TerminalStreamBuffer",
    "build_remote_shell_command",
    "format_remote_dir_expr",
]
