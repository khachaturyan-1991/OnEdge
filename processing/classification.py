from __future__ import annotations

from typing import Any, List

import cv2
import numpy as np

from processing.processing_core import (
    ProcessingCore,
    extract_hw_from_input_details,
    infer_input_is_uint8,
)


class MobilenetV2(ProcessingCore):

    output_layout: str | None = "NCHW"

    def __init__(self, config: dict | None = None):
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
        if isinstance(raw_size, (list, tuple)) and len(raw_size) in (2, 3):
            self.image_size: tuple[int, int] = (int(raw_size[-2]), int(raw_size[-1]))
        else:
            self.image_size = (224, 224)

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
        h, w = self.image_size
        resized = cv2.resize(x, (w, h))
        if self.input_normalized_in_model:
            arr = resized.astype(np.uint8, copy=False)
        else:
            arr = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
            arr = arr.astype(np.float32, copy=False)
        arr = np.expand_dims(arr, axis=0).transpose(0, 3, 1, 2)
        return np.ascontiguousarray(arr)

    def postprocess(self, x: List) -> int:
        x = x[0]
        if x.shape == (1, 10):
            x = x.argmax(axis=1)
            x = x[0]
        else:
            x = x.argmax(axis=0)
        return x
