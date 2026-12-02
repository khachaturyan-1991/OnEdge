from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from benchmark.datasets.base import DatasetAdapter


class SyntheticDataset(DatasetAdapter):
    """Synthetic dataset stub generating deterministic dummy tensors for smoke/latency runs."""

    def __init__(
        self,
        num_samples: int = 10,
        shape: tuple[int, ...] = (224, 224, 3),
        dtype: np.dtype[Any] | type[Any] = np.uint8,
        seed: int = 0,
    ) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self._num_samples = num_samples
        self._shape = tuple(shape)
        self._dtype = np.dtype(dtype)
        self._seed = seed

    @property
    def name(self) -> str:
        return "synthetic"

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self) -> Iterator[tuple[np.ndarray, None]]:
        rng = np.random.default_rng(self._seed)
        for _ in range(self._num_samples):
            if np.issubdtype(self._dtype, np.integer):
                info = np.iinfo(self._dtype)
                sample = rng.integers(
                    info.min, info.max + 1, size=self._shape, dtype=self._dtype
                )
            else:
                sample = rng.random(size=self._shape).astype(self._dtype)
            yield sample, None
