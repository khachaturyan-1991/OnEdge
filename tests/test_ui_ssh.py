from __future__ import annotations

import ast
from collections import deque
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest

from ui.app import (
    _safe_run_dir,
    _safe_sample_path,
    is_loopback_address,
    is_request_authorized,
    resolve_runtime_bind_config,
)
from ui.components import load_theme_head_html
from ui.ssh_client import (
    SSHCommandRunningError,
    SSHConnectionConfig,
    SSHConnectionError,
    SSHSession,
    TerminalStreamBuffer,
    build_remote_shell_command,
    format_remote_dir_expr,
    parse_event_line,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeChannel:
    """In-memory mock of a Paramiko Channel supporting streaming, UTF-8 splits, and cancel."""

    def __init__(
        self,
        chunks: list[bytes] | None = None,
        *,
        exit_status: int = 0,
        block_until_closed: bool = False,
    ) -> None:
        self._stdout_queue: deque[bytes] = deque(chunks or [])
        self._stderr_queue: deque[bytes] = deque()
        self._exit_status = exit_status
        self._block_until_closed = block_until_closed
        self.closed = False
        self.combine_stderr: bool | None = None
        self.pty_requested = False
        self.executed_command: str | None = None
        self.sent_bytes: list[bytes] = []
        self.signals: list[str] = []
        self._started = threading.Event()

    def set_combine_stderr(self, combine: bool) -> None:
        self.combine_stderr = combine

    def get_pty(self, **kwargs: object) -> None:
        self.pty_requested = True

    def exec_command(self, command: str) -> None:
        self.executed_command = command
        self._started.set()

    def recv_ready(self) -> bool:
        return bool(self._stdout_queue) and not self.closed

    def recv(self, nbytes: int) -> bytes:
        if not self._stdout_queue or self.closed:
            return b""
        item = self._stdout_queue.popleft()
        if len(item) > nbytes:
            self._stdout_queue.appendleft(item[nbytes:])
            return item[:nbytes]
        return item

    def recv_stderr_ready(self) -> bool:
        return bool(self._stderr_queue) and not self.closed

    def recv_stderr(self, nbytes: int) -> bytes:
        if not self._stderr_queue or self.closed:
            return b""
        return self._stderr_queue.popleft()

    def exit_status_ready(self) -> bool:
        if self.closed:
            return not self._block_until_closed
        if self._block_until_closed:
            return False
        return len(self._stdout_queue) == 0

    def recv_exit_status(self) -> int:
        return self._exit_status

    def send(self, data: bytes) -> int:
        self.sent_bytes.append(data)
        return len(data)

    def send_signal(self, sig: str) -> None:
        self.signals.append(sig)

    def shutdown_write(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeTransport:
    def __init__(self, *, active: bool = True) -> None:
        self.active = active
        self.authenticated = True
        self.keepalive: int | None = None
        self.channels: list[_FakeChannel] = []
        self.next_channel: _FakeChannel | None = None
        self.auth_none_calls: list[str] = []

    def is_active(self) -> bool:
        return self.active

    def is_authenticated(self) -> bool:
        return self.authenticated

    def set_keepalive(self, interval: int) -> None:
        self.keepalive = interval

    def auth_none(self, username: str) -> None:
        self.auth_none_calls.append(username)
        self.authenticated = True

    def open_session(self) -> _FakeChannel:
        ch = self.next_channel if self.next_channel is not None else _FakeChannel()
        self.next_channel = None
        self.channels.append(ch)
        return ch


class _FakeSSHClient:
    def __init__(
        self,
        *,
        fail_first_connect: bool = False,
        fail_all_connects: bool = False,
    ) -> None:
        self.transport = _FakeTransport(active=False)
        self.connect_calls: list[dict[str, object]] = []
        self.closed = False
        self.sftp_opened = 0
        self._fail_first = fail_first_connect
        self._fail_all = fail_all_connects

    def connect(self, **kwargs: object) -> None:
        self.connect_calls.append(dict(kwargs))
        if self._fail_all:
            raise RuntimeError("No route to host")
        if self._fail_first and len(self.connect_calls) == 1:
            # Simulate Dropbear board rejecting key/agent before auth_none fallback
            self.transport.active = True
            self.transport.authenticated = False
            raise RuntimeError("Authentication failed")
        self.transport.active = True
        self.transport.authenticated = True

    def get_transport(self) -> _FakeTransport:
        return self.transport

    def open_sftp(self) -> str:
        self.sftp_opened += 1
        return "mock-sftp-client"

    def close(self) -> None:
        self.closed = True
        self.transport.active = False


class TestSSHHelpersAndBuffer(unittest.TestCase):
    def test_format_remote_dir_preserves_tilde_and_quotes_spaces(self) -> None:
        self.assertEqual(format_remote_dir_expr("~"), "~")
        self.assertEqual(format_remote_dir_expr("~/OnEdge"), "~/OnEdge")
        self.assertEqual(
            format_remote_dir_expr("~/Board Files/OnEdge"),
            "~/'Board Files/OnEdge'",
        )
        self.assertEqual(format_remote_dir_expr("/opt/onedge"), "/opt/onedge")

        with self.assertRaises(ValueError):
            format_remote_dir_expr("")
        with self.assertRaises(ValueError):
            format_remote_dir_expr("~/OnEdge\nrm -rf /")

    def test_build_remote_shell_command_sets_unbuffered_and_cd(self) -> None:
        wrapped = build_remote_shell_command(
            "onedge --config configs/yolov8_coco.yaml",
            "~/OnEdge",
        )
        self.assertEqual(
            wrapped,
            "export PYTHONUNBUFFERED=1\n"
            "cd ~/OnEdge || exit 1\n"
            "onedge --config configs/yolov8_coco.yaml",
        )

    def test_terminal_stream_buffer_handles_cr_progress_and_ansi(self) -> None:
        buf = TerminalStreamBuffer()
        buf.append("\x1b[32mStarting warmup\x1b[0m\r\n")
        buf.append("Latency:  25%|██  | 1/4")
        buf.append("\rLatency: 100%|████| 4/4\nDone\n")
        self.assertEqual(
            buf.getvalue(),
            "Starting warmup\nLatency: 100%|████| 4/4\nDone\n",
        )

    def test_parse_event_line_extracts_events_from_mixed_stdout(self) -> None:
        mixed = [
            "[HailoRT] [info] Device initialized",
            '@@ONEDGE_EVENT@@{"type":"start","run_name":"yolov8","modes":["latency"]}',
            "Random warning without prefix",
            '@@ONEDGE_EVENT@@{"type":"progress","stage":"latency","pct":50.0,"fps":42.5}',
            "@@ONEDGE_EVENT@@{not-valid-json",
            '@@ONEDGE_EVENT@@{"type":"complete","run_id":"r1","report_path":"results/r1/report.json"}',
        ]
        parsed = [evt for line in mixed if (evt := parse_event_line(line)) is not None]
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["type"], "start")
        self.assertEqual(parsed[1]["fps"], 42.5)
        self.assertEqual(parsed[2]["run_id"], "r1")


class TestSSHSession(unittest.TestCase):
    def test_connect_and_disconnect_lifecycle(self) -> None:
        fake_client = _FakeSSHClient()
        with SSHSession(client_factory=lambda: fake_client, poll_interval_s=0.002) as session:
            self.assertFalse(session.is_connected)
            self.assertEqual(session.target_label, "Disconnected")

            session.connect(
                host="192.168.1.42",
                port=2222,
                username="root",
                key_filename="~/.ssh/id_ed25519",
                remote_dir="/opt/OnEdge",
                auto_sync=False,
            )
            self.assertTrue(session.is_connected)
            self.assertEqual(session.target_label, "root@192.168.1.42:2222")
            self.assertEqual(session.remote_dir, "/opt/OnEdge")
            self.assertEqual(fake_client.transport.keepalive, 15)
            self.assertEqual(session.open_sftp(), "mock-sftp-client")
            self.assertEqual(fake_client.sftp_opened, 1)

            call_kwargs = fake_client.connect_calls[0]
            self.assertEqual(call_kwargs["hostname"], "192.168.1.42")
            self.assertEqual(call_kwargs["port"], 2222)
            self.assertNotIn("~", str(call_kwargs["key_filename"]))

        self.assertFalse(session.is_connected)
        self.assertTrue(fake_client.closed)

    def test_dropbear_passwordless_root_fallback(self) -> None:
        fake_client = _FakeSSHClient(fail_first_connect=True)
        session = SSHSession(client_factory=lambda: fake_client)
        session.connect(host="10.0.0.15", username="root", auto_sync=False)
        self.assertTrue(session.is_connected)
        self.assertEqual(fake_client.transport.auth_none_calls, ["root"])
        session.disconnect()

    def test_connection_failure_raises_ssh_connection_error(self) -> None:
        fake_client = _FakeSSHClient(fail_all_connects=True)
        session = SSHSession(client_factory=lambda: fake_client)
        with self.assertRaises(SSHConnectionError):
            session.connect(host="192.168.1.99", username="root", password="bad", auto_sync=False)
        self.assertFalse(session.is_connected)
        self.assertTrue(fake_client.closed)

    def test_validation_rejects_bad_parameters(self) -> None:
        session = SSHSession(client_factory=_FakeSSHClient)
        with self.assertRaises(ValueError):
            session.connect(host="", username="root")
        with self.assertRaises(ValueError):
            session.connect(host="192.168.1.10", port=70000, username="root")
        with self.assertRaises(SSHConnectionError):
            session.stream_command("ls")
        with self.assertRaises(SSHConnectionError):
            session.open_sftp()

    def test_stream_command_handles_split_utf8_and_exit_code(self) -> None:
        fake_client = _FakeSSHClient()
        # Split 3-byte UTF-8 block '█' (\xe2\x96\x88) across two network packets
        block_bytes = "█".encode("utf-8")
        fake_channel = _FakeChannel(
            chunks=[
                b"Line 1\nProgress: " + block_bytes[:1],
                block_bytes[1:] + b" 100%\n",
            ],
            exit_status=0,
        )
        session = SSHSession(client_factory=lambda: fake_client, poll_interval_s=0.001)
        session.connect(host="192.168.1.50", username="root", remote_dir="~/OnEdge", auto_sync=False)
        fake_client.transport.next_channel = fake_channel

        received: list[str] = []
        result = session.stream_command(
            "onedge --config configs/yolov8_coco.yaml",
            on_output=received.append,
        )

        self.assertEqual(result.exit_code, 0)
        self.assertFalse(result.cancelled)
        self.assertEqual(result.remote_dir, "~/OnEdge")
        self.assertEqual(result.output, "Line 1\nProgress: █ 100%\n")
        self.assertEqual("".join(received), "Line 1\nProgress: █ 100%\n")
        self.assertIn("cd ~/OnEdge || exit 1", fake_channel.executed_command or "")
        session.disconnect()

    def test_iter_command_yields_chunks_live(self) -> None:
        fake_client = _FakeSSHClient()
        session = SSHSession(client_factory=lambda: fake_client, poll_interval_s=0.001)
        session.connect(host="192.168.1.50", auto_sync=False)
        fake_client.transport.next_channel = _FakeChannel(
            chunks=[b"alpha\n", b"beta\n"],
            exit_status=0,
        )

        chunks = list(session.iter_command("echo alpha && echo beta"))
        self.assertEqual("".join(chunks), "alpha\nbeta\n")
        session.disconnect()

    def test_cancel_command_interrupts_blocking_execution_and_prevents_overlap(self) -> None:
        fake_client = _FakeSSHClient()
        blocking_channel = _FakeChannel(
            chunks=[b"Soak test running...\n"],
            block_until_closed=True,
        )

        session = SSHSession(client_factory=lambda: fake_client, poll_interval_s=0.005)
        session.connect(host="192.168.1.50", auto_sync=False)
        fake_client.transport.next_channel = blocking_channel

        result_holder: dict[str, object] = {}

        def _worker() -> None:
            result_holder["result"] = session.stream_command("onedge --config soak.yaml")

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        self.assertTrue(blocking_channel._started.wait(timeout=1.0))

        # Starting a second command while one is running must raise SSHCommandRunningError
        with self.assertRaises(SSHCommandRunningError):
            session.stream_command("ls")

        time.sleep(0.02)
        self.assertTrue(session.cancel_command())
        worker.join(timeout=1.0)
        self.assertFalse(worker.is_alive())

        res = result_holder["result"]
        assert hasattr(res, "cancelled")
        self.assertTrue(res.cancelled)
        self.assertIsNone(res.exit_code)
        self.assertIn(b"\x03", blocking_channel.sent_bytes)
        self.assertIn("INT", blocking_channel.signals)
        self.assertFalse(session.cancel_command())
        session.disconnect()

    def test_upload_text_download_file_and_detect_python_bin(self) -> None:
        class _FakeSFTP:
            def __init__(self) -> None:
                self.files: dict[str, bytes] = {
                    "/home/npu/.onedge_runner/results/run1/report.json": b'{"run_id": "run1"}'
                }
                self.closed = False

            def putfo(self, fileobj: io.BytesIO, remotepath: str) -> None:
                self.files[remotepath] = fileobj.read()

            def get(self, remotepath: str, localpath: str) -> None:
                Path(localpath).write_bytes(self.files[remotepath])

            def close(self) -> None:
                self.closed = True

        fake_sftp = _FakeSFTP()

        class _SFTPClient(_FakeSSHClient):
            def __init__(self, has_venv: bool) -> None:
                super().__init__()
                self._has_venv = has_venv
                self.commands: list[str] = []

                outer = self

                class _CustomTransport(_FakeTransport):
                    def open_session(self) -> _FakeChannel:
                        class _CmdCh(_FakeChannel):
                            def exec_command(self, command: str) -> None:
                                outer.commands.append(command)
                                if 'printf "%s\\n" "$HOME"' in command:
                                    self._stdout_queue = deque([b"/home/npu\n"])
                                elif ".venv/bin/python" in command:
                                    out = b"venv\n" if outer._has_venv else b"system\n"
                                    self._stdout_queue = deque([out])

                        return _CmdCh()

                self.transport = _CustomTransport(active=False)

            def open_sftp(self) -> _FakeSFTP:  # type: ignore[override]
                return fake_sftp

        client_with_venv = _SFTPClient(has_venv=True)
        session = SSHSession(client_factory=lambda: client_with_venv, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", repo_path="~/.onedge_runner", auto_sync=False)

        remote_cfg = session.upload_text("run_name: test\n", ".onedge_active_config.yaml")
        self.assertEqual(remote_cfg, "/home/npu/.onedge_runner/.onedge_active_config.yaml")
        self.assertEqual(fake_sftp.files[remote_cfg], b"run_name: test\n")
        self.assertEqual(session.detect_python_bin(), ".venv/bin/python")

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "results" / "run1" / "report.json"
            out_path = session.download_file("results/run1/report.json", dest)
            self.assertTrue(out_path.is_file())
            self.assertEqual(out_path.read_text(encoding="utf-8"), '{"run_id": "run1"}')
        session.disconnect()

        client_no_venv = _SFTPClient(has_venv=False)
        session2 = SSHSession(client_factory=lambda: client_no_venv, poll_interval_s=0.001)
        session2.connect("root@192.168.1.50", repo_path="~/.onedge_runner", auto_sync=False)
        self.assertEqual(session2.detect_python_bin(), "python3")
        session2.disconnect()

    def test_pull_failure_artifacts_downloads_json_and_samples(self) -> None:
        import json as _json

        failures_doc = {
            "run_id": "run1",
            "score_threshold": 0.2,
            "summary": {"evaluated_images": 1, "total_cls": 1, "total_loc": 0, "total_fn": 1, "total_fp": 0},
            "samples": [
                {"image_id": 139, "file_name": "000000000139.jpg", "sample_path": "samples/000000000139.jpg"}
            ],
        }

        class _FailureSFTP:
            def __init__(self) -> None:
                self.files: dict[str, bytes] = {
                    "/home/npu/.onedge_runner/results/run1/failures.json": _json.dumps(failures_doc).encode("utf-8"),
                    "/home/npu/.onedge_runner/results/run1/samples/000000000139.jpg": b"jpeg-bytes",
                }
                self.closed = False

            def get(self, remotepath: str, localpath: str) -> None:
                if remotepath not in self.files:
                    raise FileNotFoundError(remotepath)
                Path(localpath).write_bytes(self.files[remotepath])

            def close(self) -> None:
                self.closed = True

        fake_sftp = _FailureSFTP()

        class _FailureClient(_FakeSSHClient):
            def __init__(self) -> None:
                super().__init__()
                class _CustomTransport(_FakeTransport):
                    def open_session(self) -> _FakeChannel:
                        class _CmdCh(_FakeChannel):
                            def exec_command(self, command: str) -> None:
                                if 'printf "%s\\n" "$HOME"' in command:
                                    self._stdout_queue = deque([b"/home/npu\n"])
                        return _CmdCh()
                self.transport = _CustomTransport(active=False)

            def open_sftp(self) -> _FailureSFTP:  # type: ignore[override]
                return fake_sftp

        session = SSHSession(client_factory=_FailureClient, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", repo_path="~/.onedge_runner", auto_sync=False)
        statuses: list[str] = []

        with tempfile.TemporaryDirectory() as tmp:
            local_run = Path(tmp) / "results" / "run1"
            res = session.pull_failure_artifacts("results/run1", local_run, on_status=statuses.append)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["sample_count"], 1)
            self.assertTrue((local_run / "failures.json").is_file())
            self.assertEqual((local_run / "samples" / "000000000139.jpg").read_bytes(), b"jpeg-bytes")
            self.assertTrue(any("Pulled 1 failure sample images" in s for s in statuses))

            # Path traversal guard checks
            with self.assertRaises(ValueError):
                _safe_run_dir(Path(tmp) / "results", "../etc")
            with self.assertRaises(ValueError):
                _safe_sample_path(local_run, "../../secret")

        session.disconnect()


class TestUISecurityAndIsolation(unittest.TestCase):
    def test_bind_security_and_auth_helpers(self) -> None:
        self.assertTrue(is_loopback_address("127.0.0.1"))
        self.assertTrue(is_loopback_address("localhost"))
        self.assertTrue(is_loopback_address("[::1]"))
        self.assertFalse(is_loopback_address("0.0.0.0"))

        host, port = resolve_runtime_bind_config(environ={}, in_docker=False)
        self.assertEqual((host, port), ("127.0.0.1", 8080))

        docker_host, docker_port = resolve_runtime_bind_config(environ={}, in_docker=True)
        self.assertEqual((docker_host, docker_port), ("0.0.0.0", 8080))

        with self.assertRaises(RuntimeError):
            resolve_runtime_bind_config(
                environ={"ONEDGE_BIND_ADDRESS": "0.0.0.0"},
                in_docker=True,
            )

        with self.assertRaises(RuntimeError):
            resolve_runtime_bind_config(host_override="0.0.0.0", environ={}, in_docker=False)

        host_authed, port_authed = resolve_runtime_bind_config(
            host_override="0.0.0.0",
            port_override=8090,
            environ={"ONEDGE_AUTH_TOKEN": "secret-token"},
        )
        self.assertEqual((host_authed, port_authed), ("0.0.0.0", 8090))
        self.assertTrue(
            is_request_authorized({"Authorization": "Bearer secret-token"}, "secret-token")
        )
        self.assertFalse(
            is_request_authorized({"Authorization": "Bearer wrong"}, "secret-token")
        )

    def test_theme_css_assets_load(self) -> None:
        head_html = load_theme_head_html()
        self.assertIn("--surface-base", head_html)
        self.assertIn(".onedge-header", head_html)

    def test_core_packages_have_zero_ui_imports_and_ssh_client_is_ui_agnostic(self) -> None:
        for pkg in ("loader", "processing", "telemetry", "benchmark"):
            for py_file in (REPO_ROOT / pkg).rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotEqual(
                                top,
                                "ui",
                                f"{py_file} must not import ui",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertNotEqual(
                            top,
                            "ui",
                            f"{py_file} must not import from ui",
                        )

        ssh_tree = ast.parse(
            (REPO_ROOT / "ui" / "ssh_client.py").read_text(encoding="utf-8"),
            filename="ui/ssh_client.py",
        )
        forbidden_ssh_imports = {"nicegui", "fastapi", "uvicorn"}
        for node in ast.walk(ssh_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_ssh_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_ssh_imports)
                self.assertNotEqual(node.module, "ui.app")


if __name__ == "__main__":
    unittest.main()
