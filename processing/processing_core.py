from abc import ABC, abstractmethod
from typing import Any, Final, Optional


class ProcessingCore(ABC):
    """Defines preprocessing and postprocessing stages."""

    @abstractmethod
    def preprocess(self, x: Any) -> Any:
        pass

    @abstractmethod
    def postprocess(self, x: Any) -> Any:
        pass


class EmptyProcessing(ProcessingCore):
    """No-op processing stage."""

    def preprocess(self, x: Any) -> Any:
        return x

    def postprocess(self, x: Any) -> Any:
        return x
