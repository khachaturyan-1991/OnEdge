from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


class _NoopProgress:
    """Fallback progress wrapper when tqdm is unavailable."""

    def __init__(self, iterable: Iterable[Any] | None = None) -> None:
        self._iterable = iterable

    def __iter__(self) -> Iterator[Any]:
        if self._iterable is None:
            return iter(())
        return iter(self._iterable)

    def __enter__(self) -> _NoopProgress:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def update(self, n: float = 1) -> None:
        pass

    def close(self) -> None:
        pass


def progress_iter(
    iterable: Iterable[Any] | None = None,
    *,
    total: float | None = None,
    desc: str | None = None,
    unit: str = "it",
    disable: bool = False,
    leave: bool = True,
) -> Any:
    """Wrap an iterable or manual counter with tqdm, falling back gracefully if missing."""
    try:
        from tqdm import tqdm
    except ImportError:
        return _NoopProgress(iterable)

    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        disable=disable,
        leave=leave,
    )


__all__ = ["progress_iter"]
