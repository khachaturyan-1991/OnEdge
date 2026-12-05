"""Pure-NumPy + OpenCV person re-identification pre/post-processing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from processing.processing_core import (
    ProcessingCore,
    extract_hw_from_input_details,
    infer_input_is_uint8,
)


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python (cv2) is required for Re-ID image preprocessing. "
            "Install with: pip install opencv-python-headless"
        ) from exc
    return cv2


def _parse_reid_image_size(raw: Any) -> tuple[int, int]:
    if raw is None:
        return (256, 128)
    if not isinstance(raw, (list, tuple)) or len(raw) not in (2, 3):
        raise ValueError(
            f"Invalid image_size {raw!r}: expected [H, W] or [C, H, W]"
        )
    h, w = int(raw[-2]), int(raw[-1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image_size {raw!r}: height and width must be positive")
    return (h, w)


class ReidEmbedding(ProcessingCore):
    """Aspect-ratio resize + ImageNet/uint8 input prep and L2-normalized embedding output."""

    output_layout: str | None = "NCHW"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        cfg = config or {}
        params = (
            cfg["processing"]
            if isinstance(cfg.get("processing"), dict)
            else cfg
        )

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        raw_size = params.get("image_size")
        self._explicit_image_size: bool = raw_size is not None
        self.image_size: tuple[int, int] = _parse_reid_image_size(raw_size)

        self.input_normalized_in_model: bool = bool(
            params.get("input_normalized_in_model", False)
        )
        self._explicit_input_normalized: bool = "input_normalized_in_model" in params

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        if not self._explicit_image_size:
            hw = extract_hw_from_input_details(input_details, target_input_layout)
            if hw is not None:
                self.image_size = hw
        if not self._explicit_input_normalized:
            is_u8 = infer_input_is_uint8(input_dtypes)
            if is_u8 is not None:
                self.input_normalized_in_model = is_u8

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        cv2 = _import_cv2()
        h, w = self.image_size
        rgb = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        if self.input_normalized_in_model:
            arr = resized.astype(np.uint8, copy=False)
        else:
            arr = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
            arr = arr.astype(np.float32, copy=False)

        chw = np.transpose(arr, (2, 0, 1))
        return np.ascontiguousarray(chw[None, ...])

    def postprocess(self, outputs: Any) -> np.ndarray:
        if isinstance(outputs, dict):
            if not outputs:
                raise ValueError("ReidEmbedding received empty output dict")
            raw = next(iter(outputs.values()))
        elif isinstance(outputs, Sequence) and not isinstance(
            outputs, (str, bytes, np.ndarray)
        ):
            if len(outputs) == 0:
                raise ValueError("ReidEmbedding received empty output sequence")
            raw = outputs[0]
        else:
            raw = outputs

        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return (vec / max(norm, 1e-12)).astype(np.float32, copy=False)


__all__ = ["ReidEmbedding"]
