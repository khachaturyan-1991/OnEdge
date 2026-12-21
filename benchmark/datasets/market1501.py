"""Market-1501 person re-identification dataset adapter."""

from __future__ import annotations

from collections.abc import Iterator
import logging
from pathlib import Path
import re
from typing import Any

from benchmark.datasets.base import DatasetAdapter

logger = logging.getLogger(__name__)

_MARKET_FILENAME_RE = re.compile(r"^(-?\d+)_c(\d+)")
_IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python (cv2) is required to load Market-1501 images. "
            "Install with: pip install opencv-python-headless"
        ) from exc
    return cv2


def parse_market1501_filename(file_name: str) -> tuple[int, int] | None:
    """Parse `<pid>_c<cam>...` Market-1501 filenames into `(person_id, camera_id)`."""
    stem = Path(file_name).name
    match = _MARKET_FILENAME_RE.match(stem)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _validate_optional_limit(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return value


def _scan_split_dir(
    split_dir: Path,
    split_name: str,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Market-1501 {split_name} directory does not exist: {split_dir}"
        )
    entries = sorted(
        p
        for p in split_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    )
    samples: list[dict[str, Any]] = []
    for img_path in entries:
        parsed = parse_market1501_filename(img_path.name)
        if parsed is None:
            continue
        pid, cam_id = parsed
        samples.append(
            {
                "path": img_path,
                "file_name": img_path.name,
                "pid": pid,
                "cam_id": cam_id,
                "split": split_name,
            }
        )
        if max_items is not None and len(samples) >= max_items:
            break
    return samples


class Market1501Dataset(DatasetAdapter):
    """Adapter for Market-1501 `query/` and `bounding_box_test/` image directories."""

    def __init__(
        self,
        *,
        root_dir: str | Path | None = None,
        query_dir: str | Path | None = None,
        gallery_dir: str | Path | None = None,
        max_queries: int | None = None,
        max_gallery: int | None = None,
    ) -> None:
        max_q = _validate_optional_limit(max_queries, "max_queries")
        max_g = _validate_optional_limit(max_gallery, "max_gallery")

        root_path = (
            Path(str(root_dir).strip()).expanduser()
            if root_dir is not None and str(root_dir).strip()
            else None
        )
        q_path = (
            Path(str(query_dir).strip()).expanduser()
            if query_dir is not None and str(query_dir).strip()
            else (root_path / "query" if root_path is not None else None)
        )
        g_path = (
            Path(str(gallery_dir).strip()).expanduser()
            if gallery_dir is not None and str(gallery_dir).strip()
            else (root_path / "bounding_box_test" if root_path is not None else None)
        )

        if q_path is None or g_path is None:
            raise ValueError(
                "Market1501Dataset requires either 'root_dir' or both 'query_dir' and 'gallery_dir'"
            )

        self.query_dir: Path = q_path
        self.gallery_dir: Path = g_path
        self.query_samples: list[dict[str, Any]] = _scan_split_dir(
            q_path, "query", max_items=max_q
        )
        self.gallery_samples: list[dict[str, Any]] = _scan_split_dir(
            g_path, "gallery", max_items=max_g
        )
        if not self.query_samples:
            raise ValueError(f"Loaded 0 query images from {q_path}")
        if not self.gallery_samples:
            raise ValueError(f"Loaded 0 gallery images from {g_path}")
        logger.info(
            "Loaded %d images from %s (queries=%d, gallery=%d)",
            len(self.query_samples) + len(self.gallery_samples),
            root_path or q_path,
            len(self.query_samples),
            len(self.gallery_samples),
        )

    @property
    def name(self) -> str:
        return "market1501"

    def __len__(self) -> int:
        return len(self.query_samples) + len(self.gallery_samples)

    def read_image(self, sample_meta: dict[str, Any]) -> Any:
        cv2 = _import_cv2()
        img_path = Path(sample_meta["path"])
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read Market-1501 image: {img_path}")
        return img

    def __iter__(self) -> Iterator[tuple[Any, dict[str, Any]]]:
        for meta in self.query_samples:
            yield self.read_image(meta), dict(meta)
        for meta in self.gallery_samples:
            yield self.read_image(meta), dict(meta)


__all__ = ["Market1501Dataset", "parse_market1501_filename"]
