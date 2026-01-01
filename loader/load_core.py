from __future__ import annotations

from typing_extensions import final
from typing import Any, Final, Optional
from abc import ABC, abstractmethod
from enum import Enum, auto
import json

from processing.processing_core import ProcessingCore, EmptyProcessing


class ModelState(Enum):
    CREATED = auto()
    LOADED = auto()
    CLOSED = auto()


class LoadCore(ABC):
    """
    Abstract base class for AI model execution with explicit lifecycle.

    Lifecycle:
        CREATED -> LOADED -> CLOSED
    """

    def __init__(
        self,
        config_path: str = "config.json",
        processing: Optional[ProcessingCore] = None,
    ) -> None:
        self.config: dict[str, Any] = self._load_config(config_path)
        if processing is None:
            self.processing: ProcessingCore = EmptyProcessing()
        else:
            self.processing: ProcessingCore = processing(self.config) or EmptyProcessing()
        self._state: ModelState = ModelState.CREATED

    @final
    def _load_config(self, path: str) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @final
    def load(self) -> None:
        if self._state is not ModelState.CREATED:
            raise RuntimeError(
                f"load() not allowed in state {self._state.name}"
            )

        self._load_model()
        self._load_io_details()
        self._state = ModelState.LOADED

    @final
    def close(self) -> None:
        if self._state is ModelState.CLOSED:
            return  # idempotent close is intentional

        if self._state is not ModelState.LOADED:
            raise RuntimeError(
                f"close() not allowed in state {self._state.name}"
            )

        self._release_resources()
        self._state = ModelState.CLOSED

    @final
    def run(self, x: Any) -> Any:
        if self._state is not ModelState.LOADED:
            raise RuntimeError(
                f"run() not allowed in state {self._state.name}"
            )

        x = self.processing.preprocess(x)
        x = self._infer(x)
        x = self.processing.postprocess(x)
        return x

    # ----- backend hooks -----

    @abstractmethod
    def _load_model(self) -> None:
        pass

    @abstractmethod
    def _load_io_details(self) -> None:
        pass

    @abstractmethod
    def _infer(self, x: Any) -> Any:
        pass

    @abstractmethod
    def _release_resources(self) -> None:
        pass
