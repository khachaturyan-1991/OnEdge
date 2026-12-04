from __future__ import annotations

from collections import deque
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from ui.ssh_client import SSHSession
from ui.sync import build_runtime_archive, compute_runtime_hash


def _create_sample_repo(root: Path) -> None:
    (root / "main.py").write_text("print('onedge')\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'onedge'\n", encoding="utf-8")
    for pkg in ("loader", "processing", "telemetry", "benchmark"):
        (root / pkg).mkdir(parents=True, exist_ok=True)
        (root / pkg / "__init__.py").write_text(f"# {pkg}\n", encoding="utf-8")
    (root / "loader" / "core.py").write_text("x = 1\n", encoding="utf-8")
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "demo.yaml").write_text("run_name: demo\n", encoding="utf-8")

    # Excluded directories and artifacts
    (root / "loader" / "__pycache__").mkdir(parents=True, exist_ok=True)
    (root / "loader" / "__pycache__" / "core.cpython-312.pyc").write_bytes(b"\x00\x01")
    for excluded in ("ui", "tests", ".git", "results", ".venv"):
        (root / excluded).mkdir(parents=True, exist_ok=True)
        (root / excluded / "ignored.py").write_text("ignored = True\n", encoding="utf-8")


class _MockExecChannel:
    def __init__(self, stdout_bytes: bytes = b"", exit_status: int = 0) -> None:
        self._queue: deque[bytes] = deque([stdout_bytes] if stdout_bytes else [])
        self._exit_status = exit_status
        self.closed = False

    def set_combine_stderr(self, combine: bool) -> None:
        pass

    def exec_command(self, command: str) -> None:
        pass

    def recv_ready(self) -> bool:
        return bool(self._queue) and not self.closed

    def recv(self, nbytes: int) -> bytes:
        return self._queue.popleft() if self._queue else b""

    def exit_status_ready(self) -> bool:
        return len(self._queue) == 0

    def recv_exit_status(self) -> int:
        return self._exit_status

    def close(self) -> None:
        self.closed = True


class _MockSFTP:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, bytes]] = []
        self.closed = False

    def putfo(self, fileobj: io.BytesIO, remotepath: str) -> None:
        self.uploads.append((remotepath, fileobj.read()))

    def close(self) -> None:
        self.closed = True


class _MockBoardTransport:
    def __init__(self, *, remote_home: str = "/root", remote_hash: str = "") -> None:
        self.active = False
        self.remote_home = remote_home
        self.remote_hash = remote_hash
        self.executed: list[str] = []

    def is_active(self) -> bool:
        return self.active

    def set_keepalive(self, interval: int) -> None:
        pass

    def open_session(self) -> _MockExecChannel:
        outer = self

        class _DispatchChannel(_MockExecChannel):
            def exec_command(self, command: str) -> None:
                outer.executed.append(command)
                if 'printf "%s\\n" "$HOME"' in command:
                    self._queue = deque([(outer.remote_home + "\n").encode("utf-8")])
                elif ".onedge_sync_hash" in command and command.startswith("cat "):
                    if outer.remote_hash:
                        self._queue = deque([(outer.remote_hash + "\n").encode("utf-8")])
                elif "tar -xzf" in command:
                    # Update stored remote hash from `printf '%s\n' <hash> > ...`
                    marker = "printf '%s\\n' "
                    if marker in command:
                        tail = command.split(marker, 1)[1]
                        outer.remote_hash = tail.split(" ", 1)[0].strip("'\"")

        return _DispatchChannel()


class _MockBoardSSHClient:
    def __init__(self, *, remote_home: str = "/root", remote_hash: str = "") -> None:
        self.transport = _MockBoardTransport(
            remote_home=remote_home,
            remote_hash=remote_hash,
        )
        self.sftp_clients: list[_MockSFTP] = []

    def connect(self, **kwargs: object) -> None:
        self.transport.active = True

    def get_transport(self) -> _MockBoardTransport:
        return self.transport

    def open_sftp(self) -> _MockSFTP:
        sftp = _MockSFTP()
        self.sftp_clients.append(sftp)
        return sftp

    def close(self) -> None:
        self.transport.active = False


class TestRuntimePackagerAndSync(unittest.TestCase):
    def test_build_runtime_archive_includes_only_runtime_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root)

            archive_bytes, content_hash, file_count = build_runtime_archive(root)
            self.assertEqual(len(content_hash), 64)
            self.assertEqual(file_count, 8)

            with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
                names = sorted(tf.getnames())

            self.assertEqual(
                names,
                [
                    "benchmark/__init__.py",
                    "configs/demo.yaml",
                    "loader/__init__.py",
                    "loader/core.py",
                    "main.py",
                    "processing/__init__.py",
                    "pyproject.toml",
                    "telemetry/__init__.py",
                ],
            )
            for excluded_prefix in ("ui/", "tests/", ".git/", "results/", ".venv/"):
                self.assertFalse(any(n.startswith(excluded_prefix) for n in names))
            self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))

    def test_compute_runtime_hash_ignores_ui_and_tests_but_detects_loader_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root)

            h_initial = compute_runtime_hash(root)
            (root / "ui" / "ignored.py").write_text("changed_ui = 123\n", encoding="utf-8")
            (root / "tests" / "ignored.py").write_text("changed_tests = 456\n", encoding="utf-8")
            (root / "results" / "ignored.py").write_text("changed_results = 789\n", encoding="utf-8")
            self.assertEqual(compute_runtime_hash(root), h_initial)

            (root / "loader" / "core.py").write_text("x = 2\n", encoding="utf-8")
            self.assertNotEqual(compute_runtime_hash(root), h_initial)

    def test_connect_creates_remote_dir_and_autosyncs_when_hash_missing_or_mismatched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root)
            expected_hash = compute_runtime_hash(root)

            client = _MockBoardSSHClient(remote_home="/home/npu", remote_hash="stale_hash")
            session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
            statuses: list[str] = []

            sync_info = session.connect(
                "root@172.16.37.233",
                repo_path="~/.onedge_runner",
                auto_sync=True,
                repo_root=root,
                on_status=statuses.append,
            )

            self.assertEqual(session.repo_path, "/home/npu/.onedge_runner")
            self.assertTrue(
                any("mkdir -p /home/npu/.onedge_runner" in cmd for cmd in client.transport.executed)
            )
            self.assertIsNotNone(sync_info)
            assert sync_info is not None
            self.assertTrue(sync_info["synced"])
            self.assertEqual(sync_info["hash"], expected_hash)
            self.assertEqual(len(client.sftp_clients), 1)
            self.assertEqual(
                client.sftp_clients[0].uploads[0][0],
                "/home/npu/.onedge_runner/.onedge_sync.tar.gz",
            )
            self.assertTrue(any("Synced 8 files" in s for s in statuses))
            session.disconnect()

    def test_sync_runtime_skips_upload_when_hash_matches_and_uploads_on_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root)
            expected_hash = compute_runtime_hash(root)

            client = _MockBoardSSHClient(remote_home="/root", remote_hash=expected_hash)
            session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
            statuses: list[str] = []

            sync_info = session.connect(
                "root@172.16.37.233",
                repo_path="~/.onedge_runner",
                auto_sync=True,
                repo_root=root,
                on_status=statuses.append,
            )

            assert sync_info is not None
            self.assertFalse(sync_info["synced"])
            self.assertEqual(sync_info["hash"], expected_hash)
            self.assertEqual(len(client.sftp_clients), 0)
            self.assertTrue(any("already up to date" in s for s in statuses))

            forced = session.sync_runtime(repo_root=root, force=True, on_status=statuses.append)
            self.assertTrue(forced["synced"])
            self.assertEqual(len(client.sftp_clients), 1)
            session.disconnect()


if __name__ == "__main__":
    unittest.main()
