from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

_CHANNEL_DIMS = (1, 3, 4)


def extract_hw_from_input_details(
    input_details: dict[str, Any],
    layout: str | None = None,
) -> tuple[int, int] | None:
    """Extract `(height, width)` from the first tensor shape in `input_details`."""
    if not input_details:
        return None
    shape = next(iter(input_details.values()))
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        return None
    if len(shape) == 4:
        d0, d1, d2 = shape[1], shape[2], shape[3]
    elif len(shape) == 3:
        d0, d1, d2 = shape[0], shape[1], shape[2]
    else:
        return None

    norm_layout = layout.strip().upper() if isinstance(layout, str) else None
    if norm_layout == "NCHW":
        h, w = d1, d2
    elif norm_layout == "NHWC":
        h, w = d0, d1
    else:
        d0_valid = not isinstance(d0, bool) and isinstance(d0, int) and d0 > 0
        d2_valid = not isinstance(d2, bool) and isinstance(d2, int) and d2 > 0
        if not (d0_valid and d2_valid):
            return None
        if d0 in _CHANNEL_DIMS and d2 not in _CHANNEL_DIMS:
            h, w = d1, d2
        elif d2 in _CHANNEL_DIMS and d0 not in _CHANNEL_DIMS:
            h, w = d0, d1
        else:
            return None

    if (
        isinstance(h, bool)
        or isinstance(w, bool)
        or not isinstance(h, int)
        or not isinstance(w, int)
        or h <= 0
        or w <= 0
    ):
        return None
    return (int(h), int(w))


def infer_input_is_uint8(input_dtypes: dict[str, Any] | None) -> bool | None:
    """Infer whether the model's first input expects `uint8` (`True`) or float (`False`)."""
    if not input_dtypes:
        return None
    raw = next(iter(input_dtypes.values()))
    if raw is None:
        return None

    if isinstance(raw, type):
        s = raw.__name__.strip().lower()
    elif hasattr(raw, "name") and isinstance(getattr(raw, "name", None), str):
        s = raw.name.strip().lower()
    else:
        s = str(raw).strip().lower()

    if "uint8" in s:
        return True
    if any(tok in s for tok in ("float32", "float16", "bfloat16", "tensor(float)", "float")):
        return False
    return None


class ProcessingCore(ABC):
    """Defines preprocessing and postprocessing stages."""

    output_layout: str | None = None

    def __init__(self, config: dict | None = None):
        self.config = config

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        """Optional hook called by LoadCore.load() after model I/O metadata is known."""

    @abstractmethod
    def preprocess(self, x: Any) -> Any:
        pass

    @abstractmethod
    def postprocess(self, x: Any) -> Any:
        pass


class EmptyProcessing(ProcessingCore):
    """No-op processing stage."""

    output_layout: str | None = None

    def preprocess(self, x: Any) -> Any:
        return x

    def postprocess(self, x: Any) -> Any:
        return x
