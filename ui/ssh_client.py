"""Reusable Paramiko SSH session for executing streaming commands on remote NPU boards.

Designed for broad compatibility with embedded Linux / Yocto (Dropbear) and
standard OpenSSH servers, with zero dependencies on any web/UI framework.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import io
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import threading
import time
from typing import Any

from ui.deps import resolve_required_deps
from ui.sync import build_runtime_archive, compute_runtime_hash, resolve_repo_root

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
DEFAULT_REMOTE_REPO_PATH = "~/.onedge_runner"
EVENT_PREFIX = "@@ONEDGE_EVENT@@"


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
    remote_dir: str = DEFAULT_REMOTE_REPO_PATH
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


def parse_ssh_target(
    target: str,
    *,
    default_username: str = "root",
    default_port: int = 22,
) -> tuple[str, str, int]:
    """Parse `host`, `user@host`, or `user@host:port` into `(username, host, port)`."""
    raw = str(target or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError("SSH target must be a non-empty hostname, IP, or user@host[:port]")

    username = default_username
    host_port = raw
    if "@" in raw:
        user_part, host_port = raw.split("@", 1)
        if not user_part.strip():
            raise ValueError(f"Invalid SSH target {target!r}: empty username")
        username = user_part.strip()

    port = default_port
    host = host_port
    if ":" in host_port and not host_port.startswith("["):
        host_part, port_part = host_port.rsplit(":", 1)
        if not host_part.strip():
            raise ValueError(f"Invalid SSH target {target!r}: empty host")
        try:
            port = int(port_part)
        except ValueError as exc:
            raise ValueError(f"Invalid SSH port in target {target!r}") from exc
        host = host_part.strip()
    elif host_port.startswith("[") and "]:" in host_port:
        host_part, port_part = host_port[1:].split("]:", 1)
        host = host_part.strip()
        port = int(port_part)

    if not host:
        raise ValueError(f"Invalid SSH target {target!r}: empty host")
    return username, host, port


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


def parse_event_line(line: str) -> dict[str, Any] | None:
    """Parse a `@@ONEDGE_EVENT@@{...}` stdout line into a dict, or return None."""
    if not isinstance(line, str):
        return None
    stripped = line.strip()
    if not stripped.startswith(EVENT_PREFIX):
        return None
    raw_json = stripped[len(EVENT_PREFIX) :].strip()
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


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
        self._default_remote_dir: str = DEFAULT_REMOTE_REPO_PATH
        self._resolved_repo_path: str = DEFAULT_REMOTE_REPO_PATH
        self._last_sync_info: dict[str, Any] | None = None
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
    def repo_path(self) -> str:
        """Resolved remote workspace path on the board."""
        with self._lock:
            return self._resolved_repo_path

    @property
    def remote_dir(self) -> str:
        """Alias for `repo_path`."""
        return self.repo_path

    @property
    def last_sync_info(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_sync_info) if self._last_sync_info is not None else None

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
            self._resolved_repo_path = cleaned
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
        config: SSHConnectionConfig | str | None,
        kwargs: dict[str, Any],
    ) -> SSHConnectionConfig:
        if isinstance(config, SSHConnectionConfig):
            if kwargs:
                raise ValueError("Pass either an SSHConnectionConfig or keyword arguments, not both")
            raw = config
        elif isinstance(config, str):
            username_default = str(kwargs.pop("username", "root") or "root")
            port_default = int(kwargs.pop("port", 22) or 22)
            username, host, port = parse_ssh_target(
                config,
                default_username=username_default,
                default_port=port_default,
            )
            if "repo_path" in kwargs and "remote_dir" not in kwargs:
                kwargs["remote_dir"] = kwargs.pop("repo_path")
            else:
                kwargs.pop("repo_path", None)
            raw = SSHConnectionConfig(host=host, port=port, username=username, **kwargs)
        else:
            if "repo_path" in kwargs and "remote_dir" not in kwargs:
                kwargs["remote_dir"] = kwargs.pop("repo_path")
            else:
                kwargs.pop("repo_path", None)
            raw = SSHConnectionConfig(**kwargs)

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

    def _exec_simple(self, client: Any, command: str) -> tuple[int | None, str]:
        """Execute a short housekeeping command directly on the SSH transport."""
        transport = client.get_transport() if hasattr(client, "get_transport") else None
        if transport is None or not transport.is_active():
            raise SSHConnectionError("SSH transport is not active.")
        channel = transport.open_session()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        chunks: list[str] = []
        exit_code: int | None = None
        try:
            channel.set_combine_stderr(True)
            channel.exec_command(command)
            while True:
                emitted = False
                while channel.recv_ready():
                    raw = channel.recv(4096)
                    if not raw:
                        break
                    emitted = True
                    text = decoder.decode(raw, final=False)
                    if text:
                        chunks.append(text)
                if channel.exit_status_ready():
                    while channel.recv_ready():
                        raw = channel.recv(4096)
                        if not raw:
                            break
                        text = decoder.decode(raw, final=False)
                        if text:
                            chunks.append(text)
                    exit_code = int(channel.recv_exit_status())
                    break
                if getattr(channel, "closed", False):
                    break
                if not emitted:
                    time.sleep(self._poll_interval_s)
            tail = decoder.decode(b"", final=True)
            if tail:
                chunks.append(tail)
        finally:
            try:
                channel.close()
            except Exception:
                pass
        return exit_code, "".join(chunks)

    def _resolve_and_prepare_remote_dir(
        self,
        client: Any,
        requested_dir: str,
        on_status: Callable[[str], None] | None = None,
    ) -> str:
        """Expand leading `~` against remote `$HOME` and ensure the directory exists."""
        resolved = requested_dir
        if requested_dir == "~" or requested_dir.startswith("~/"):
            code, out = self._exec_simple(client, 'printf "%s\\n" "$HOME"')
            remote_home = out.strip().splitlines()[-1].strip() if out.strip() else ""
            if code in (0, None) and remote_home.startswith("/"):
                remote_home = remote_home.rstrip("/") or "/"
                if requested_dir == "~":
                    resolved = remote_home
                else:
                    subpath = requested_dir[2:].lstrip("/")
                    resolved = f"{remote_home}/{subpath}" if subpath else remote_home

        dir_expr = format_remote_dir_expr(resolved)
        code, out = self._exec_simple(client, f"mkdir -p {dir_expr}")
        if code not in (0, None):
            raise SSHConnectionError(
                f"Failed to prepare remote workspace '{resolved}': {out.strip() or f'exit {code}'}"
            )
        if on_status is not None:
            on_status(f"Workspace ready at {resolved}")
        return resolved

    def connect(
        self,
        config: SSHConnectionConfig | str | None = None,
        *,
        auto_sync: bool = True,
        repo_root: Path | str | None = None,
        on_status: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Open an SSH connection, prepare `repo_path`, and optionally auto-sync runtime."""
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

        try:
            resolved_dir = self._resolve_and_prepare_remote_dir(
                client,
                cfg.remote_dir,
                on_status=on_status,
            )
        except Exception:
            try:
                client.close()
            except Exception:
                pass
            raise

        resolved_cfg = SSHConnectionConfig(
            host=cfg.host,
            port=cfg.port,
            username=cfg.username,
            password=cfg.password,
            key_filename=cfg.key_filename,
            remote_dir=resolved_dir,
            timeout=cfg.timeout,
            allow_agent=cfg.allow_agent,
            look_for_keys=cfg.look_for_keys,
            keepalive_s=cfg.keepalive_s,
        )

        with self._lock:
            self._client = client
            self._config = resolved_cfg
            self._default_remote_dir = resolved_dir
            self._resolved_repo_path = resolved_dir
            self._last_sync_info = None

        if auto_sync:
            sync_info = self.sync_runtime(repo_root=repo_root, force=False, on_status=on_status)

            def _venv_line(_stream: str, text: str) -> None:
                if on_status is not None:
                    for line in text.splitlines():
                        if line.strip():
                            on_status(line.strip())

            venv_ok = self.ensure_venv(on_line=_venv_line if on_status is not None else None)
            if isinstance(sync_info, dict):
                sync_info["venv_active"] = venv_ok
                sync_info["python_bin"] = ".venv/bin/python" if venv_ok else "python3"
                with self._lock:
                    self._last_sync_info = dict(sync_info)
            return sync_info
        return None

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
            self._last_sync_info = None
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

    def sync_runtime(
        self,
        repo_root: Path | str | None = None,
        *,
        force: bool = False,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Sync lightweight runtime files to `self.repo_path` over SFTP when missing or changed."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            if self._running:
                raise SSHCommandRunningError(
                    "Cannot sync while a remote command is running."
                )
            client = self._client
            remote_path = self._resolved_repo_path

        root = resolve_repo_root(repo_root)
        local_hash = compute_runtime_hash(root)
        short_hash = local_hash[:7]

        dir_expr = format_remote_dir_expr(remote_path)
        hash_file_expr = format_remote_dir_expr(f"{remote_path.rstrip('/')}/.onedge_sync_hash")
        _code, out = self._exec_simple(client, f"cat {hash_file_expr} 2>/dev/null || true")
        remote_hash = out.strip().splitlines()[-1].strip() if out.strip() else ""

        if not force and remote_hash == local_hash:
            if on_status is not None:
                on_status(f"Runtime already up to date ({short_hash}) — skipped upload.")
            info = {"synced": False, "hash": local_hash, "remote_path": remote_path}
            with self._lock:
                self._last_sync_info = info
            return info

        if on_status is not None:
            on_status(f"Packing runtime files from {root}...")

        archive_bytes, local_hash, file_count = build_runtime_archive(root)
        size_kb = len(archive_bytes) / 1024.0
        remote_tar_path = f"{remote_path.rstrip('/')}/.onedge_sync.tar.gz"
        tar_expr = format_remote_dir_expr(remote_tar_path)

        if on_status is not None:
            on_status(f"Uploading {file_count} files ({size_kb:.1f} KB) to {remote_path}...")

        sftp = self.open_sftp()
        try:
            if hasattr(sftp, "putfo"):
                sftp.putfo(io.BytesIO(archive_bytes), remote_tar_path)
            else:
                with sftp.open(remote_tar_path, "wb") as remote_file:
                    remote_file.write(archive_bytes)
        finally:
            if hasattr(sftp, "close"):
                try:
                    sftp.close()
                except Exception:
                    pass

        extract_cmd = (
            f"mkdir -p {dir_expr} && "
            f"tar -xzf {tar_expr} -C {dir_expr} && "
            f"rm -f {tar_expr} && "
            f"printf '%s\\n' {shlex.quote(local_hash)} > {hash_file_expr}"
        )
        code, extract_out = self._exec_simple(client, extract_cmd)
        if code not in (0, None):
            raise SSHError(
                f"Failed to extract runtime on board: {extract_out.strip() or f'exit {code}'}"
            )

        if on_status is not None:
            on_status(
                f"Synced {file_count} files ({size_kb:.1f} KB, hash {short_hash}) to {remote_path}."
            )

        info = {
            "synced": True,
            "hash": local_hash,
            "file_count": file_count,
            "bytes": len(archive_bytes),
            "remote_path": remote_path,
        }
        with self._lock:
            self._last_sync_info = info
        return info

    def ensure_venv(
        self,
        on_line: Callable[[str, str], None] | None = None,
    ) -> bool:
        """Ensure `<repo_path>/.venv` exists with `--system-site-packages` and core editable install."""
        if self.detect_python_bin() == ".venv/bin/python":
            return True

        def _emit(stream: str, msg: str) -> None:
            if on_line is not None and msg:
                on_line(stream, msg)

        _emit("stdout", "Creating .venv (--system-site-packages) and installing core dependencies...\n")
        cmd = "python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e ."
        try:
            result = self.stream_command(
                cmd,
                remote_dir=self.repo_path,
                on_output=lambda chunk: _emit("stdout", chunk),
                combine_stderr=True,
            )
            ok = result.exit_code == 0 and not result.cancelled
        except Exception as exc:
            ok = False
            _emit("stderr", f"[env] Warning: .venv setup failed ({exc}); falling back to system python3.\n")

        if not ok:
            _emit(
                "stderr",
                "[env] Warning: Failed to create .venv or install core package; "
                "falling back to system python3.\n",
            )
            with self._lock:
                client = self._client
                remote_path = self._resolved_repo_path
            if client is not None and self._is_connected_unlocked():
                venv_py_expr = format_remote_dir_expr(f"{remote_path.rstrip('/')}/.venv/bin/python")
                venv_dir_expr = format_remote_dir_expr(f"{remote_path.rstrip('/')}/.venv")
                try:
                    self._exec_simple(
                        client,
                        f"if [ ! -x {venv_py_expr} ]; then rm -rf {venv_dir_expr}; fi",
                    )
                except Exception:
                    pass
            return False

        return True

    def ensure_config_deps(
        self,
        yaml_text: str,
        on_line: Callable[[str, str], None] | None = None,
    ) -> bool:
        """Probe required modules on the board and lazily install any missing optional deps."""
        def _emit(stream: str, msg: str) -> None:
            if on_line is not None and msg:
                on_line(stream, msg)

        spec = resolve_required_deps(yaml_text)
        required_imports: list[tuple[str, str | None]] = list(spec.get("imports") or [])
        if not required_imports:
            return True

        python_bin = self.detect_python_bin()
        module_names = [mod for mod, _pkg in required_imports]
        probe_args = " ".join(shlex.quote(m) for m in module_names)
        probe_cmd = (
            f"{python_bin} -c "
            "\"import importlib.util, sys; "
            "print(','.join(m for m in sys.argv[1:] if importlib.util.find_spec(m) is None))\" "
            f"{probe_args}"
        )

        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            client = self._client
            remote_path = self._resolved_repo_path

        dir_expr = format_remote_dir_expr(remote_path)
        code, probe_out = self._exec_simple(client, f"cd {dir_expr} && {probe_cmd}")
        missing_raw = probe_out.strip().splitlines()[-1].strip() if probe_out.strip() else ""
        missing_set = {m.strip() for m in missing_raw.split(",") if m.strip()}

        if code == 0 and not missing_set:
            return True

        if not missing_set and code not in (0, None):
            # Probe itself failed unexpectedly; treat all non-core or all modules as needing check
            missing_set = set(module_names)

        _emit("stdout", f"[env] Missing dependencies detected: {', '.join(sorted(missing_set))}\n")

        if python_bin != ".venv/bin/python":
            self.ensure_venv(on_line=on_line)
            python_bin = self.detect_python_bin()

        pip_bin = ".venv/bin/pip" if python_bin == ".venv/bin/python" else f"{python_bin} -m pip"

        extras: list[str] = []
        standalone_pkgs: list[str] = []
        needs_base_editable = False

        for mod, pip_spec in required_imports:
            if mod not in missing_set:
                continue
            if pip_spec is None:
                needs_base_editable = True
            elif pip_spec.startswith(".[") and pip_spec.endswith("]"):
                for extra in pip_spec[2:-1].split(","):
                    cleaned = extra.strip()
                    if cleaned and cleaned not in extras:
                        extras.append(cleaned)
            elif pip_spec not in standalone_pkgs:
                standalone_pkgs.append(pip_spec)

        install_parts: list[str] = []
        if extras:
            install_parts.append(f'-e ".[{",".join(extras)}]"')
        elif needs_base_editable:
            install_parts.append("-e .")

        for pkg in standalone_pkgs:
            install_parts.append(shlex.quote(pkg))

        if not install_parts:
            return True

        install_cmd = f"{pip_bin} install {' '.join(install_parts)}"
        _emit("stdout", f"[env] Running: {install_cmd}\n")
        result = self.stream_command(
            install_cmd,
            remote_dir=self.repo_path,
            on_output=lambda chunk: _emit("stdout", chunk),
            combine_stderr=True,
        )
        return result.exit_code == 0 and not result.cancelled

    def bootstrap_env(
        self,
        on_line: Callable[[str, str], None] | None = None,
    ) -> int:
        """Create `.venv --system-site-packages` if missing and editable-install OnEdge on the board."""
        return 0 if self.ensure_venv(on_line=on_line) else 1

    def _resolve_remote_subpath(self, remote_path: str) -> str:
        cleaned = _validate_remote_dir(remote_path)
        if cleaned.startswith("/") or cleaned == "~" or cleaned.startswith("~/"):
            return cleaned
        base = self.repo_path.rstrip("/") or "/"
        rel = cleaned.lstrip("/")
        return f"{base}/{rel}" if base != "/" else f"/{rel}"

    def upload_text(self, content: str, remote_rel_path: str) -> str:
        """Upload UTF-8 `content` to `<self.repo_path>/<remote_rel_path>` via SFTP."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            client = self._client

        target_path = self._resolve_remote_subpath(remote_rel_path)
        parent_dir = str(PurePosixPath(target_path).parent)
        if parent_dir and parent_dir != ".":
            parent_expr = format_remote_dir_expr(parent_dir)
            code, out = self._exec_simple(client, f"mkdir -p {parent_expr}")
            if code not in (0, None):
                raise SSHError(
                    f"Failed to create remote directory '{parent_dir}': {out.strip() or f'exit {code}'}"
                )

        payload = content.encode("utf-8")
        sftp = self.open_sftp()
        try:
            if hasattr(sftp, "putfo"):
                sftp.putfo(io.BytesIO(payload), target_path)
            else:
                with sftp.open(target_path, "wb") as remote_file:
                    remote_file.write(payload)
        finally:
            if hasattr(sftp, "close"):
                try:
                    sftp.close()
                except Exception:
                    pass
        return target_path

    def download_file(self, remote_path: str, local_path: Path | str) -> Path:
        """Download `remote_path` (relative to `self.repo_path` if not absolute) to `local_path`."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")

        resolved_remote = self._resolve_remote_subpath(remote_path)
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        sftp = self.open_sftp()
        try:
            if hasattr(sftp, "get"):
                sftp.get(resolved_remote, str(dest))
            elif hasattr(sftp, "getfo"):
                with dest.open("wb") as fh:
                    sftp.getfo(resolved_remote, fh)
            else:
                with sftp.open(resolved_remote, "rb") as remote_file:
                    dest.write_bytes(remote_file.read())
        finally:
            if hasattr(sftp, "close"):
                try:
                    sftp.close()
                except Exception:
                    pass
        return dest

    def pull_failure_artifacts(
        self,
        remote_run_dir: str,
        local_run_dir: Path | str,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        """Download `failures.json` and its `samples/*` images from `remote_run_dir` via SFTP."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")

        resolved_dir = self._resolve_remote_subpath(remote_run_dir).rstrip("/")
        local_dir = Path(local_run_dir)
        local_failures = local_dir / "failures.json"
        remote_failures = f"{resolved_dir}/failures.json"

        try:
            self.download_file(remote_failures, local_failures)
        except Exception:
            if local_failures.exists():
                try:
                    local_failures.unlink()
                except OSError:
                    pass
            return None

        try:
            doc = json.loads(local_failures.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        samples = doc.get("samples") if isinstance(doc, dict) else None
        if not isinstance(samples, list):
            return {"failures_path": str(local_failures), "sample_count": 0}

        local_samples_dir = local_dir / "samples"
        local_samples_dir.mkdir(parents=True, exist_ok=True)
        downloaded = 0

        sftp = self.open_sftp()
        try:
            for item in samples:
                if not isinstance(item, dict):
                    continue
                rel_sample = str(item.get("sample_path") or "").lstrip("/")
                if not rel_sample:
                    fname = str(item.get("file_name") or "").strip()
                    if not fname:
                        continue
                    rel_sample = f"samples/{Path(fname).name}"
                remote_sample = f"{resolved_dir}/{rel_sample}"
                local_sample = local_samples_dir / Path(rel_sample).name
                try:
                    if hasattr(sftp, "get"):
                        sftp.get(remote_sample, str(local_sample))
                    elif hasattr(sftp, "getfo"):
                        with local_sample.open("wb") as fh:
                            sftp.getfo(remote_sample, fh)
                    else:
                        with sftp.open(remote_sample, "rb") as rf:
                            local_sample.write_bytes(rf.read())
                    downloaded += 1
                except Exception:
                    continue
        finally:
            if hasattr(sftp, "close"):
                try:
                    sftp.close()
                except Exception:
                    pass

        if on_status is not None:
            on_status(
                f"Pulled {downloaded} failure sample images to results/{local_dir.name}/samples/"
            )
        return {
            "failures_path": str(local_failures),
            "sample_count": downloaded,
        }

    def detect_python_bin(self) -> str:
        """Return `.venv/bin/python` if present in `self.repo_path`, else `python3`."""
        with self._lock:
            if not self._is_connected_unlocked() or self._client is None:
                raise SSHConnectionError("Not connected to remote board.")
            client = self._client
            remote_path = self._resolved_repo_path

        venv_python = f"{remote_path.rstrip('/')}/.venv/bin/python"
        venv_expr = format_remote_dir_expr(venv_python)
        code, out = self._exec_simple(
            client,
            f"if [ -x {venv_expr} ]; then echo venv; else echo system; fi",
        )
        if code in (0, None) and out.strip().splitlines()[-1:] == ["venv"]:
            return ".venv/bin/python"
        return "python3"

    def cancel_command(self) -> bool:
        """Interrupt and close the currently running remote command, if any."""
        with self._lock:
            if not self._running or self._active_channel is None:
                return False
            self._cancel_event.set()
            channel = self._active_channel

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
                else self._resolved_repo_path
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
                else self._resolved_repo_path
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
    "DEFAULT_REMOTE_REPO_PATH",
    "EVENT_PREFIX",
    "SSHCommandRunningError",
    "SSHConnectionConfig",
    "SSHConnectionError",
    "SSHError",
    "SSHSession",
    "TerminalStreamBuffer",
    "build_remote_shell_command",
    "format_remote_dir_expr",
    "parse_event_line",
    "parse_ssh_target",
]
