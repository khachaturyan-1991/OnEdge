"""Persistent local storage for saved NPU board SSH connection profiles.

Passwords are never stored in `SavedDevice` or persisted on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from ui.ssh_client import DEFAULT_REMOTE_REPO_PATH
from ui.sync import resolve_repo_root

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_ALLOWED_DEVICE_KEYS = (
    "id",
    "name",
    "host",
    "port",
    "username",
    "key_filename",
    "remote_dir",
)


def slugify_device_id(text: str) -> str:
    """Convert a display name into a clean lowercase slug identifier."""
    slug = _SLUG_CLEAN_RE.sub("-", str(text or "").strip().lower()).strip("-")
    return slug or "device"


@dataclass(frozen=True)
class SavedDevice:
    """Saved SSH target profile (excluding passwords)."""

    id: str
    name: str
    host: str
    port: int = 22
    username: str = "root"
    key_filename: str = ""
    remote_dir: str = DEFAULT_REMOTE_REPO_PATH

    def __post_init__(self) -> None:
        cleaned_name = str(self.name or "").strip()
        cleaned_host = str(self.host or "").strip()
        if not cleaned_name:
            raise ValueError("Device name must not be empty.")
        if not cleaned_host:
            raise ValueError("Device host must not be empty.")

        port_num = int(self.port)
        if isinstance(self.port, bool) or not (1 <= port_num <= 65535):
            raise ValueError(f"SSH port must be between 1 and 65535, got {self.port!r}")

        cleaned_id = slugify_device_id(self.id) if str(self.id or "").strip() else slugify_device_id(cleaned_name)
        cleaned_user = str(self.username or "").strip() or "root"
        cleaned_key = str(self.key_filename or "").strip()
        cleaned_dir = str(self.remote_dir or "").strip() or DEFAULT_REMOTE_REPO_PATH

        object.__setattr__(self, "id", cleaned_id)
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "host", cleaned_host)
        object.__setattr__(self, "port", port_num)
        object.__setattr__(self, "username", cleaned_user)
        object.__setattr__(self, "key_filename", cleaned_key)
        object.__setattr__(self, "remote_dir", cleaned_dir)

    @property
    def label(self) -> str:
        """Dropdown display label: `<name> — <username>@<host>`."""
        return f"{self.name} — {self.username}@{self.host}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize only safe non-secret profile fields."""
        data = {
            "id": self.id,
            "name": self.name,
            "host": self.host,
            "port": self.port,
            "username": self.username,
            "key_filename": self.key_filename,
            "remote_dir": self.remote_dir,
        }
        return {k: data[k] for k in _ALLOWED_DEVICE_KEYS}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SavedDevice:
        """Deserialize a `SavedDevice` from a JSON object, ignoring any unknown/secret keys."""
        if not isinstance(raw, dict):
            raise ValueError("Device entry must be a JSON object.")
        name = str(raw.get("name") or "").strip()
        host = str(raw.get("host") or "").strip()
        raw_id = str(raw.get("id") or "").strip() or slugify_device_id(name)
        port = raw.get("port", 22)
        if port is None or port == "":
            port = 22
        username = str(raw.get("username") or "root").strip() or "root"
        key_filename = str(raw.get("key_filename") or "").strip()
        remote_dir = str(raw.get("remote_dir") or DEFAULT_REMOTE_REPO_PATH).strip() or DEFAULT_REMOTE_REPO_PATH
        return cls(
            id=raw_id,
            name=name,
            host=host,
            port=int(port),
            username=username,
            key_filename=key_filename,
            remote_dir=remote_dir,
        )


class DeviceStore:
    """Atomic JSON file store for `SavedDevice` records."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            self.path = resolve_repo_root() / "results" / ".onedge_devices.json"
        else:
            self.path = Path(path)

    def list_devices(self) -> list[SavedDevice]:
        """Return saved devices sorted by name, or `[]` if missing, empty, or corrupt."""
        if not self.path.is_file():
            return []
        try:
            content = self.path.read_text(encoding="utf-8").strip()
            if not content:
                return []
            parsed = json.loads(content)
        except (OSError, json.JSONDecodeError):
            return []

        if isinstance(parsed, dict):
            raw_items = parsed.get("devices")
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            return []

        if not isinstance(raw_items, list):
            return []

        devices: list[SavedDevice] = []
        seen_ids: set[str] = set()
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            try:
                dev = SavedDevice.from_dict(entry)
            except (TypeError, ValueError):
                continue
            if dev.id in seen_ids:
                continue
            seen_ids.add(dev.id)
            devices.append(dev)

        devices.sort(key=lambda d: (d.name.lower(), d.name, d.id))
        return devices

    def _write_devices(self, devices: list[SavedDevice]) -> None:
        sorted_devices = sorted(devices, key=lambda d: (d.name.lower(), d.name, d.id))
        payload = {"devices": [d.to_dict() for d in sorted_devices]}
        self.path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=".onedge_devices_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, indent=2)
                tmp_file.write("\n")
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(str(tmp_path), str(self.path))
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def upsert_device(self, device: SavedDevice) -> SavedDevice:
        """Insert or update a device by case-insensitive `name` or matching `id`."""
        existing = self.list_devices()
        target_name_lower = device.name.lower()

        match_idx: int | None = None
        for idx, item in enumerate(existing):
            if item.name.lower() == target_name_lower or item.id == device.id:
                match_idx = idx
                break

        if match_idx is not None:
            preserved_id = existing[match_idx].id
            updated = SavedDevice(
                id=preserved_id,
                name=device.name,
                host=device.host,
                port=device.port,
                username=device.username,
                key_filename=device.key_filename,
                remote_dir=device.remote_dir,
            )
            # Remove any secondary entry if both id and case-insensitive name matched separate rows
            remaining = [
                item
                for i, item in enumerate(existing)
                if i != match_idx and item.name.lower() != target_name_lower and item.id != preserved_id
            ]
            remaining.append(updated)
            self._write_devices(remaining)
            return updated

        used_ids = {item.id for item in existing}
        base_id = slugify_device_id(device.id or device.name)
        unique_id = base_id
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{base_id}-{suffix}"
            suffix += 1

        inserted = SavedDevice(
            id=unique_id,
            name=device.name,
            host=device.host,
            port=device.port,
            username=device.username,
            key_filename=device.key_filename,
            remote_dir=device.remote_dir,
        )
        existing.append(inserted)
        self._write_devices(existing)
        return inserted

    def delete_device(self, device_id: str) -> bool:
        """Delete a saved device by `id`; returns `True` if a device was removed."""
        cleaned = str(device_id or "").strip()
        if not cleaned:
            return False
        existing = self.list_devices()
        kept = [item for item in existing if item.id != cleaned]
        if len(kept) == len(existing):
            return False
        self._write_devices(kept)
        return True


__all__ = ["DeviceStore", "SavedDevice", "slugify_device_id"]
