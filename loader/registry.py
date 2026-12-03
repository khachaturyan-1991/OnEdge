from __future__ import annotations

import importlib
import json
from pathlib import Path

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

_LOADER_IMPORTS: dict[str, tuple[str, str]] = {
    "onnx": ("loader.backends.onnx", "LoadONNX"),
    "bin": ("loader.backends.qualcomm", "LoadQCOM"),
    "dlc": ("loader.backends.qualcomm", "LoadQCOM"),
    "so": ("loader.backends.qualcomm", "LoadQCOM"),
    "hef": ("loader.backends.hailo", "LoadHailo"),
    "dxnn": ("loader.backends.deepx", "LoadDeepX"),
    "tflite": ("loader.backends.tflite", "LoadTflite"),
}

_BACKEND_IMPORTS: dict[str, tuple[str, str]] = {
    "onnx": ("loader.backends.onnx", "LoadONNX"),
    "qualcomm": ("loader.backends.qualcomm", "LoadQCOM"),
    "qcom": ("loader.backends.qualcomm", "LoadQCOM"),
    "hailo": ("loader.backends.hailo", "LoadHailo"),
    "deepx": ("loader.backends.deepx", "LoadDeepX"),
    "tflite": ("loader.backends.tflite", "LoadTflite"),
}


def load_model(
    config_path: str,
    processing: type[ProcessingCore] | None = None,
) -> LoadCore:
    """Instantiate the appropriate LoadCore backend for a model config."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    backend_override = config.get("backend")
    if backend_override is not None:
        if not isinstance(backend_override, str) or not backend_override.strip():
            raise ValueError(f"Invalid backend override {backend_override!r}")
        key = backend_override.strip().lower()
        if key not in _BACKEND_IMPORTS:
            supported = ", ".join(sorted(_BACKEND_IMPORTS))
            raise ValueError(
                f"Unsupported backend {backend_override!r}. Supported backends: {supported}"
            )
        module_name, class_name = _BACKEND_IMPORTS[key]
    else:
        model_path = config["model_path"]
        model_type = Path(model_path).suffix.lstrip(".").lower()

        if model_type not in _LOADER_IMPORTS:
            supported = ", ".join(sorted(_LOADER_IMPORTS))
            raise ValueError(
                f"Unsupported model type: {model_type!r}. Supported extensions: {supported}"
            )

        module_name, class_name = _LOADER_IMPORTS[model_type]

    module = importlib.import_module(module_name)
    loader_cls: type[LoadCore] = getattr(module, class_name)

    return loader_cls(config_path, processing)


__all__ = ["load_model"]
