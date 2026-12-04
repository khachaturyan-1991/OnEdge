"""Stdlib-only runtime packager and content hash detector for OnEdge auto-sync."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import tarfile

RUNTIME_INCLUDE: tuple[str, ...] = (
    "main.py",
    "pyproject.toml",
    "loader",
    "processing",
    "telemetry",
    "benchmark",
    "configs",
)

EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        "build",
        "dist",
        "results",
        "ui",
        "tests",
        "node_modules",
    }
)

EXCLUDE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".egg-info"})


def resolve_repo_root(repo_root: Path | str | None = None) -> Path:
    """Resolve the local OnEdge repository root containing runtime packages."""
    if repo_root is not None:
        return Path(repo_root).expanduser().resolve()
    env_root = str(os.environ.get("ONEDGE_REPO_ROOT") or "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def _is_excluded_part(part: str) -> bool:
    if part in EXCLUDE_DIRS:
        return True
    return any(part.endswith(suffix) for suffix in EXCLUDE_SUFFIXES)


def _iter_runtime_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Collect `(abs_path, rel_posix_path)` pairs for included runtime files in sorted order."""
    root = Path(repo_root).resolve()
    collected: list[tuple[Path, str]] = []

    for entry_name in RUNTIME_INCLUDE:
        target = root / entry_name
        if not target.exists():
            continue

        if target.is_file():
            if not _is_excluded_part(target.name):
                collected.append((target, target.relative_to(root).as_posix()))
            continue

        if target.is_dir():
            for current_root, dirnames, filenames in os.walk(target):
                # Prune excluded directories in-place so os.walk never descends into them
                dirnames[:] = sorted(
                    d for d in dirnames if not _is_excluded_part(d)
                )
                for fname in sorted(filenames):
                    if _is_excluded_part(fname):
                        continue
                    file_path = Path(current_root) / fname
                    if file_path.is_file():
                        rel = file_path.relative_to(root).as_posix()
                        collected.append((file_path, rel))

    collected.sort(key=lambda item: item[1])
    return collected


def compute_runtime_hash(repo_root: Path | str) -> str:
    """Compute a deterministic SHA-256 hex digest over all included runtime files."""
    root = Path(repo_root).resolve()
    hasher = hashlib.sha256()
    for abs_path, rel_posix in _iter_runtime_files(root):
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\x00")
        data = abs_path.read_bytes()
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(data)
        hasher.update(b"\x00")
    return hasher.hexdigest()


def build_runtime_archive(repo_root: Path | str) -> tuple[bytes, str, int]:
    """Pack included runtime files into an in-memory `.tar.gz` archive.

    Returns `(archive_bytes, content_hash, file_count)`.
    """
    root = Path(repo_root).resolve()
    files = _iter_runtime_files(root)
    content_hash = compute_runtime_hash(root)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for abs_path, rel_posix in files:
            info = tarfile.TarInfo(name=rel_posix)
            data = abs_path.read_bytes()
            info.size = len(data)
            info.mode = 0o755 if os.access(abs_path, os.X_OK) else 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))

    return buf.getvalue(), content_hash, len(files)


__all__ = [
    "EXCLUDE_DIRS",
    "EXCLUDE_SUFFIXES",
    "RUNTIME_INCLUDE",
    "build_runtime_archive",
    "compute_runtime_hash",
    "resolve_repo_root",
]
