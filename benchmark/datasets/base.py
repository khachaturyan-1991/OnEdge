from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any


class DatasetAdapter(ABC):
    """Abstract base class for benchmark dataset adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable dataset identifier."""

    @abstractmethod
    def __len__(self) -> int:
        """Total number of samples in the dataset."""

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        """Yield (input_sample, target_ground_truth) pairs."""
