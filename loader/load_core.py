from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
import json
import logging
import time
from typing import Any, Optional

import numpy as np
from typing_extensions import Self, final

from processing.processing_core import EmptyProcessing, ProcessingCore

logger = logging.getLogger(__name__)

_VALID_LAYOUTS = ("NCHW", "NHWC")
_CHANNEL_DIMS = (1, 3, 4)


def _infer_layout_from_shape(shape: Any) -> str | None:
    """Infer 'NCHW' or 'NHWC' from a 3D or 4D tensor shape, or return None if ambiguous."""
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        return None
    if len(shape) == 4:
        dims = (shape[1], shape[2], shape[3])
    elif len(shape) == 3:
        dims = (shape[0], shape[1], shape[2])
    else:
        return None

    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            return None

    d0, _d1, d2 = dims
    if d0 in _CHANNEL_DIMS and d2 not in _CHANNEL_DIMS:
        return "NCHW"
    if d2 in _CHANNEL_DIMS and d0 not in _CHANNEL_DIMS:
        return "NHWC"
    return None


def _validate_layout(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid {field_name} {value!r}: expected 'NCHW' or 'NHWC'"
        )
    normalized = value.strip().upper()
    if normalized not in _VALID_LAYOUTS:
        raise ValueError(
            f"Unsupported {field_name} {value!r}: expected 'NCHW' or 'NHWC'"
        )
    return normalized


def _validate_output_order(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(
            "Invalid output_order: expected a non-empty list or tuple of unique strings"
        )
    for item in value:
        if not isinstance(item, str):
            raise ValueError(
                f"Invalid output_order entry {item!r}: expected string"
            )
    if len(set(value)) != len(value):
        raise ValueError(
            "Invalid output_order: duplicate output names are not allowed"
        )
    return tuple(value)


class ModelState(Enum):
    CREATED = auto()
    LOADED = auto()
    CLOSED = auto()


@dataclass(frozen=True)
class InferenceResult:
    output: Any
    raw_outputs: Any
    timings: dict[str, float]


class LoadCore(ABC):
    """
    Abstract base class for AI model execution with explicit lifecycle.

    Lifecycle:
        CREATED -> LOADED -> CLOSED
    """

    default_input_layout: str | None = None
    expects_batch_dim: bool = True

    def __init__(
        self,
        config_path: str = "config.json",
        processing: Optional[ProcessingCore] = None,
    ) -> None:
        self.config: dict[str, Any] = self._load_config(config_path)
        self.input_details: dict[str, Any] = {}
        self.output_details: dict[str, Any] = {}
        self._config_input_layout: str | None = _validate_layout(
            self.config.get("input_layout"), "input_layout"
        )
        self._config_target_input_layout: str | None = _validate_layout(
            self.config.get("target_input_layout"), "target_input_layout"
        )
        default_target = _validate_layout(
            self.default_input_layout, "default_input_layout"
        )
        self._target_input_layout: str | None = (
            self._config_target_input_layout
            if self._config_target_input_layout is not None
            else default_target
        )
        self._output_order: tuple[str, ...] | None = _validate_output_order(
            self.config.get("output_order")
        )
        self._output_permutation: list[int] | None = None
        if processing is None:
            self.processing: ProcessingCore = EmptyProcessing()
        else:
            self.processing: ProcessingCore = processing(self.config) or EmptyProcessing()
        if self._config_input_layout is not None:
            self._source_input_layout: str | None = self._config_input_layout
        else:
            self._source_input_layout = _validate_layout(
                getattr(self.processing, "output_layout", None),
                "processing.output_layout",
            )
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

        model_path = getattr(self, "_model_path", None) or self.config.get(
            "model_path", "<unknown>"
        )
        try:
            self._load_model()
            self._load_io_details()
            self._resolve_input_layout()
            self._prepare_output_order()
            self.processing.configure_io(
                input_details=dict(self.input_details),
                output_details=dict(self.output_details),
                input_dtypes=self._collect_input_dtypes(),
                target_input_layout=self._target_input_layout,
            )
        except Exception as exc:
            try:
                self._release_resources()
            except Exception:
                logger.exception(
                    "Failed to release resources after load error in %s",
                    type(self).__name__,
                )
            logger.error(
                "Failed to load model (%s, path=%s): %s",
                type(self).__name__,
                model_path,
                exc,
            )
            raise

        self._state = ModelState.LOADED
        logger.info(
            "Model successfully loaded (backend=%s, path=%s, inputs=%s, outputs=%s, layout=%s)",
            type(self).__name__,
            model_path,
            dict(self.input_details),
            dict(self.output_details),
            self._target_input_layout,
        )

    def _collect_input_dtypes(self) -> dict[str, Any]:
        input_dtypes = getattr(self, "input_dtypes", None)
        if isinstance(input_dtypes, dict) and input_dtypes:
            return dict(input_dtypes)
        input_dtype = getattr(self, "input_dtype", None)
        if input_dtype is not None:
            first_name = (
                next(iter(self.input_details))
                if self.input_details
                else "input"
            )
            return {first_name: input_dtype}
        return {}

    def _resolve_input_layout(self) -> None:
        if self._config_target_input_layout is None and self.input_details:
            first_shape = next(iter(self.input_details.values()))
            inferred = _infer_layout_from_shape(first_shape)
            if inferred is not None:
                self._target_input_layout = inferred

    def _prepare_output_order(self) -> None:
        if self._output_order is None:
            self._output_permutation = None
            return

        if not self.output_details:
            raise ValueError(
                "output_order requires the backend to populate output_details"
            )

        native_names = list(self.output_details.keys())
        expected_set = set(native_names)
        requested_set = set(self._output_order)
        if requested_set != expected_set:
            missing = sorted(expected_set - requested_set)
            unknown = sorted(requested_set - expected_set)
            parts: list[str] = []
            if missing:
                parts.append(f"missing={missing}")
            if unknown:
                parts.append(f"unknown={unknown}")
            raise ValueError(
                f"output_order does not match model outputs ({', '.join(parts)}; "
                f"available={native_names})"
            )

        index_by_name = {name: idx for idx, name in enumerate(native_names)}
        self._output_permutation = [index_by_name[name] for name in self._output_order]
        self.output_details = {
            name: self.output_details[name] for name in self._output_order
        }

    def _adapt_input(self, x: Any) -> Any:
        if not isinstance(x, np.ndarray):
            return x

        if (
            self._source_input_layout is not None
            and self._target_input_layout is not None
            and self._source_input_layout != self._target_input_layout
        ):
            transition = (self._source_input_layout, self._target_input_layout)
            if x.ndim == 4:
                if transition == ("NCHW", "NHWC"):
                    x = np.transpose(x, (0, 2, 3, 1))
                elif transition == ("NHWC", "NCHW"):
                    x = np.transpose(x, (0, 3, 1, 2))
            elif x.ndim == 3:
                if transition == ("NCHW", "NHWC"):
                    x = np.transpose(x, (1, 2, 0))
                elif transition == ("NHWC", "NCHW"):
                    x = np.transpose(x, (2, 0, 1))
            else:
                raise ValueError(
                    f"Cannot transpose {self._source_input_layout} -> "
                    f"{self._target_input_layout} for {x.ndim}D input "
                    "(expected 3D or 4D)"
                )

        if not self.expects_batch_dim and x.ndim == 4 and x.shape[0] == 1:
            x = x[0]

        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x)

        return x

    def _adapt_outputs(self, outputs: Any) -> Any:
        if self._output_permutation is None:
            return outputs

        if (
            isinstance(outputs, (str, bytes))
            or not isinstance(outputs, Sequence)
            or len(outputs) != len(self._output_permutation)
        ):
            actual_len = (
                len(outputs)
                if isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes))
                else type(outputs).__name__
            )
            raise RuntimeError(
                f"Expected {len(self._output_permutation)} outputs for output_order, "
                f"got {actual_len}"
            )

        return [outputs[i] for i in self._output_permutation]

    @final
    def close(self) -> None:
        if self._state is ModelState.CLOSED:
            return  # idempotent close is intentional

        if self._state is not ModelState.LOADED:
            raise RuntimeError(
                f"close() not allowed in state {self._state.name}"
            )

        self._release_resources()
        self._output_permutation = None
        self._state = ModelState.CLOSED

    def _execute_pipeline(self, x: Any) -> InferenceResult:
        t0 = time.perf_counter()
        x = self.processing.preprocess(x)
        x = self._adapt_input(x)
        t1 = time.perf_counter()
        raw_outputs = self._infer(x)
        t2 = time.perf_counter()
        raw_outputs = self._adapt_outputs(raw_outputs)
        output = self.processing.postprocess(raw_outputs)
        t3 = time.perf_counter()

        timings = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }
        return InferenceResult(
            output=output,
            raw_outputs=raw_outputs,
            timings=timings,
        )

    @final
    def run_with_details(self, x: Any) -> InferenceResult:
        if self._state is not ModelState.LOADED:
            raise RuntimeError(
                f"run_with_details() not allowed in state {self._state.name}"
            )

        return self._execute_pipeline(x)

    @final
    def run(self, x: Any) -> Any:
        if self._state is not ModelState.LOADED:
            raise RuntimeError(
                f"run() not allowed in state {self._state.name}"
            )

        return self._execute_pipeline(x).output

    @final
    def __enter__(self) -> Self:
        if self._state is ModelState.CREATED:
            self.load()
        elif self._state is ModelState.CLOSED:
            raise RuntimeError("Cannot enter context manager in state CLOSED")
        return self

    @final
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._state is ModelState.LOADED:
            self.close()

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
