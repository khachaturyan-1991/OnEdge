from __future__ import annotations

import ast
from dataclasses import fields
import json
from pathlib import Path
import tempfile
import unittest

from ui import DeviceStore, SavedDevice, SSHSession, parse_ssh_target
from ui.devices import slugify_device_id


class TestSavedDeviceAndStore(unittest.TestCase):
    def test_slugify_and_label_format(self) -> None:
        self.assertEqual(slugify_device_id("RPi5 Hailo-8L!"), "rpi5-hailo-8l")
        self.assertEqual(slugify_device_id("   "), "device")

        dev = SavedDevice(
            id="",
            name="RPi5 Hailo-8L",
            host="192.168.178.94",
            port=22,
            username="ruben",
            remote_dir="/home/ruben/.onedge_runner",
        )
        self.assertEqual(dev.id, "rpi5-hailo-8l")
        self.assertEqual(dev.label, "RPi5 Hailo-8L — ruben@192.168.178.94")

    def test_password_is_never_stored_or_serialized(self) -> None:
        field_names = {f.name for f in fields(SavedDevice)}
        self.assertNotIn("password", field_names)

        dev = SavedDevice.from_dict(
            {
                "name": "Board 1",
                "host": "10.0.0.10",
                "username": "ruben",
                "password": "secret-should-be-dropped",
            }
        )
        serialized = dev.to_dict()
        self.assertNotIn("password", serialized)

        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "results" / ".onedge_devices.json"
            store = DeviceStore(store_path)
            store.upsert_device(dev)
            raw_text = store_path.read_text(encoding="utf-8")
            self.assertNotIn("password", raw_text)
            self.assertNotIn("secret-should-be-dropped", raw_text)

    def test_missing_empty_and_corrupt_files_return_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "nested" / ".onedge_devices.json"
            store = DeviceStore(store_path)
            self.assertEqual(store.list_devices(), [])

            store_path.parent.mkdir(parents=True, exist_ok=True)
            store_path.write_text("", encoding="utf-8")
            self.assertEqual(store.list_devices(), [])

            store_path.write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(store.list_devices(), [])

            store_path.write_text(json.dumps({"devices": "not-a-list"}), encoding="utf-8")
            self.assertEqual(store.list_devices(), [])

    def test_upsert_sorting_case_insensitive_update_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "results" / ".onedge_devices.json"
            store = DeviceStore(store_path)

            b_dev = store.upsert_device(
                SavedDevice(id="", name="Zeta Board", host="192.168.1.20", username="root")
            )
            a_dev = store.upsert_device(
                SavedDevice(
                    id="",
                    name="Alpha RPi5",
                    host="192.168.178.94",
                    port=2222,
                    username="ruben",
                    remote_dir="/home/ruben/.onedge_runner",
                )
            )

            listed = store.list_devices()
            self.assertEqual([d.name for d in listed], ["Alpha RPi5", "Zeta Board"])
            self.assertEqual(listed[0].id, a_dev.id)
            self.assertEqual(listed[1].id, b_dev.id)

            # Case-insensitive name match updates in place and preserves id
            updated_alpha = store.upsert_device(
                SavedDevice(
                    id="",
                    name="alpha rpi5",
                    host="192.168.178.99",
                    port=22,
                    username="ruben",
                    key_filename="~/.ssh/id_ed25519",
                )
            )
            self.assertEqual(updated_alpha.id, a_dev.id)
            listed_after = store.list_devices()
            self.assertEqual(len(listed_after), 2)
            self.assertEqual(listed_after[0].host, "192.168.178.99")
            self.assertEqual(listed_after[0].port, 22)
            self.assertEqual(listed_after[0].key_filename, "~/.ssh/id_ed25519")

            # No leftover temp files next to store_path
            leftover_tmps = list(store_path.parent.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

            # Delete by id
            self.assertTrue(store.delete_device(a_dev.id))
            self.assertFalse(store.delete_device(a_dev.id))
            self.assertEqual([d.id for d in store.list_devices()], [b_dev.id])

    def test_validation_and_stdlib_only_imports(self) -> None:
        with self.assertRaises(ValueError):
            SavedDevice(id="", name="", host="192.168.1.2")
        with self.assertRaises(ValueError):
            SavedDevice(id="", name="Board", host="")
        with self.assertRaises(ValueError):
            SavedDevice(id="", name="Board", host="192.168.1.2", port=70000)

        repo_root = Path(__file__).resolve().parent.parent
        tree = ast.parse((repo_root / "ui" / "devices.py").read_text(encoding="utf-8"))
        forbidden = {"nicegui", "fastapi", "paramiko", "yaml"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_ssh_target_parsing_and_session_remote_dir_sync(self) -> None:
        username, host, port = parse_ssh_target(
            "ruben@192.168.178.94:2222",
            default_username="root",
            default_port=22,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = DeviceStore(Path(tmp) / "results" / ".onedge_devices.json")
            saved = store.upsert_device(
                SavedDevice(
                    id="",
                    name="RPi5 Hailo",
                    host=host,
                    port=port,
                    username=username,
                    remote_dir="/home/ruben/.onedge_runner",
                )
            )
            self.assertEqual(saved.host, "192.168.178.94")
            self.assertEqual(saved.port, 2222)
            self.assertEqual(saved.username, "ruben")
            self.assertEqual(saved.label, "RPi5 Hailo — ruben@192.168.178.94")

            session = SSHSession()
            session.set_remote_dir(saved.remote_dir)
            self.assertEqual(session.repo_path, "/home/ruben/.onedge_runner")


if __name__ == "__main__":
    unittest.main()
