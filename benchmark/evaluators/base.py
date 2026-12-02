from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Evaluator(ABC):
    """Abstract base class for accuracy and task-specific evaluators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Evaluator identifier."""

    @abstractmethod
    def update(self, prediction: Any, target: Any) -> None:
        """Accumulate a single prediction/target pair."""

    @abstractmethod
    def compute(self) -> dict[str, float]:
        """Compute and return aggregate metrics."""

    @abstractmethod
    def reset(self) -> None:
        """Reset accumulated evaluator state."""
