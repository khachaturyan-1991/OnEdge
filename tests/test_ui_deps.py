from __future__ import annotations

from collections import deque
import unittest

from ui.deps import resolve_required_deps
from ui.ssh_client import SSHSession


class _FakeChannel:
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


class _EnvBoardTransport:
    def __init__(
        self,
        *,
        has_venv: bool = True,
        venv_create_exit: int = 0,
        missing_modules: str = "",
        pip_exit: int = 0,
    ) -> None:
        self.active = False
        self.has_venv = has_venv
        self.venv_create_exit = venv_create_exit
        self.missing_modules = missing_modules
        self.pip_exit = pip_exit
        self.executed: list[str] = []

    def is_active(self) -> bool:
        return self.active

    def set_keepalive(self, interval: int) -> None:
        pass

    def open_session(self) -> _FakeChannel:
        outer = self

        class _Dispatch(_FakeChannel):
            def exec_command(self, command: str) -> None:
                outer.executed.append(command)
                if 'printf "%s\\n" "$HOME"' in command:
                    self._queue = deque([b"/home/npu\n"])
                    self._exit_status = 0
                elif "if [ -x " in command and "then echo venv" in command:
                    self._queue = deque([b"venv\n" if outer.has_venv else b"system\n"])
                    self._exit_status = 0
                elif "python3 -m venv --system-site-packages .venv" in command:
                    if outer.venv_create_exit == 0:
                        outer.has_venv = True
                        self._queue = deque([b"Successfully installed onedge\n"])
                    else:
                        self._queue = deque([b"Error: python3-venv not installed\n"])
                    self._exit_status = outer.venv_create_exit
                elif "importlib.util.find_spec" in command:
                    out = (outer.missing_modules + "\n").encode("utf-8") if outer.missing_modules else b"\n"
                    self._queue = deque([out])
                    self._exit_status = 0
                elif "pip install" in command:
                    self._queue = deque([b"Successfully installed\n"])
                    self._exit_status = outer.pip_exit

        return _Dispatch()


class _EnvBoardSSHClient:
    def __init__(self, **transport_kwargs: object) -> None:
        self.transport = _EnvBoardTransport(**transport_kwargs)  # type: ignore[arg-type]

    def connect(self, **kwargs: object) -> None:
        self.transport.active = True

    def get_transport(self) -> _EnvBoardTransport:
        return self.transport

    def close(self) -> None:
        self.transport.active = False


class TestResolveRequiredDeps(unittest.TestCase):
    def test_synthetic_none_requires_core_only(self) -> None:
        yaml_text = """
run_name: sanity
model:
  path: models/net.hef
processing:
  name: none
dataset:
  format: synthetic
"""
        spec = resolve_required_deps(yaml_text)
        self.assertEqual(
            spec["imports"],
            [("yaml", None), ("numpy", None), ("tqdm", None)],
        )
        self.assertEqual(spec["extras"], [])
        self.assertEqual(spec["packages"], [])

    def test_coco_detection_and_hailo_nms(self) -> None:
        yaml_text = """
run_name: hailo_coco
model:
  path: models/yolov7_tiny.hef
processing:
  name: hailo_nms
dataset:
  format: coco_detection
"""
        spec = resolve_required_deps(yaml_text)
        self.assertEqual(
            spec["imports"],
            [
                ("yaml", None),
                ("numpy", None),
                ("tqdm", None),
                ("pycocotools", ".[coco]"),
                ("cv2", "opencv-python-headless"),
            ],
        )
        self.assertEqual(spec["extras"], ["coco"])
        self.assertEqual(spec["packages"], ["opencv-python-headless"])

    def test_market_reid_adds_opencv(self) -> None:
        yaml_text = """
run_name: hailo_reid
model:
  path: models/repvgg_reid.hef
processing:
  name: none
dataset:
  format: market_reid
"""
        spec = resolve_required_deps(yaml_text)
        self.assertEqual(
            spec["imports"],
            [
                ("yaml", None),
                ("numpy", None),
                ("tqdm", None),
                ("cv2", "opencv-python-headless"),
            ],
        )
        self.assertEqual(spec["extras"], [])
        self.assertEqual(spec["packages"], ["opencv-python-headless"])

    def test_onnx_model_adds_onnxruntime(self) -> None:
        yaml_text = """
run_name: onnx_test
model:
  path: models/yolov8n.onnx
processing:
  name: yolov8
dataset:
  format: synthetic
"""
        spec = resolve_required_deps(yaml_text)
        self.assertIn(("cv2", "opencv-python-headless"), spec["imports"])
        self.assertIn(("onnxruntime", ".[onnx]"), spec["imports"])
        self.assertEqual(spec["extras"], ["onnx"])


class TestEnsureVenvAndConfigDeps(unittest.TestCase):
    def test_ensure_venv_skips_when_present(self) -> None:
        client = _EnvBoardSSHClient(has_venv=True)
        session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", auto_sync=False)

        self.assertTrue(session.ensure_venv())
        self.assertFalse(
            any("python3 -m venv" in cmd for cmd in client.transport.executed)
        )
        session.disconnect()

    def test_ensure_venv_creates_with_system_site_packages_when_missing(self) -> None:
        client = _EnvBoardSSHClient(has_venv=False, venv_create_exit=0)
        session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", auto_sync=False)

        lines: list[str] = []
        ok = session.ensure_venv(on_line=lambda _s, text: lines.append(text))
        self.assertTrue(ok)
        self.assertTrue(
            any(
                "python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e ." in cmd
                for cmd in client.transport.executed
            )
        )
        self.assertTrue(any("Creating .venv (--system-site-packages)" in ln for ln in lines))
        session.disconnect()

    def test_ensure_venv_falls_back_gracefully_on_failure(self) -> None:
        client = _EnvBoardSSHClient(has_venv=False, venv_create_exit=1)
        session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", auto_sync=False)

        lines: list[str] = []
        ok = session.ensure_venv(on_line=lambda _s, text: lines.append(text))
        self.assertFalse(ok)
        self.assertTrue(any("rm -rf" in cmd for cmd in client.transport.executed))
        self.assertTrue(any("falling back to system python3" in ln for ln in lines))
        session.disconnect()

    def test_ensure_config_deps_skips_pip_when_all_present(self) -> None:
        client = _EnvBoardSSHClient(has_venv=True, missing_modules="")
        session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", auto_sync=False)

        yaml_text = "model:\n  path: m.hef\nprocessing:\n  name: hailo_nms\ndataset:\n  format: coco_detection\n"
        self.assertTrue(session.ensure_config_deps(yaml_text))
        self.assertFalse(any("pip install" in cmd for cmd in client.transport.executed))
        session.disconnect()

    def test_ensure_config_deps_installs_missing_coco_and_cv2(self) -> None:
        client = _EnvBoardSSHClient(has_venv=True, missing_modules="pycocotools,cv2", pip_exit=0)
        session = SSHSession(client_factory=lambda: client, poll_interval_s=0.001)
        session.connect("root@192.168.1.50", auto_sync=False)

        yaml_text = "model:\n  path: m.hef\nprocessing:\n  name: hailo_nms\ndataset:\n  format: coco_detection\n"
        lines: list[str] = []
        ok = session.ensure_config_deps(yaml_text, on_line=lambda _s, text: lines.append(text))
        self.assertTrue(ok)
        self.assertTrue(
            any(
                '.venv/bin/pip install -e ".[coco]" opencv-python-headless' in cmd
                for cmd in client.transport.executed
            )
        )
        session.disconnect()


if __name__ == "__main__":
    unittest.main()
