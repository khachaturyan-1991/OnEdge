from __future__ import annotations

import importlib

from processing.processing_core import ProcessingCore

_PROCESSING_IMPORTS: dict[str, tuple[str, str]] = {
    "empty": ("processing.processing_core", "EmptyProcessing"),
    "none": ("processing.processing_core", "EmptyProcessing"),
    "mobilenetv2": ("processing.classification", "MobilenetV2"),
    "yolov7": ("processing.detection", "YoloV7"),
    "yolov7_onnx": ("processing.detection", "YoloV7_ONNX"),
    "yolov7_ppu": ("processing.detection", "YoloV7PPU"),
    "yolo_ppu": ("processing.detection", "YoloV7PPU"),
    "yolo_3head": ("processing.detection", "YoloV7"),
    "yolov8": ("processing.detection", "YoloV8"),
    "yolov8_pose": ("processing.detection", "YoloV8Pose"),
    "yolov8pose": ("processing.detection", "YoloV8Pose"),
    "hailo_nms": ("processing.detection", "HailoNms"),
    "reid": ("processing.reid", "ReidEmbedding"),
    "market_reid": ("processing.reid", "ReidEmbedding"),
}


def get_processing(name: str) -> type[ProcessingCore]:
    """Resolve a processing pipeline name to its ProcessingCore subclass."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid processing name {name!r}: expected non-empty string")

    key = name.strip().lower()
    if key not in _PROCESSING_IMPORTS:
        supported = ", ".join(sorted(_PROCESSING_IMPORTS))
        raise ValueError(
            f"Unknown processing pipeline {name!r}. Supported: {supported}"
        )

    module_name, class_name = _PROCESSING_IMPORTS[key]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def list_processing() -> tuple[str, ...]:
    """Return registered processing pipeline names."""
    return tuple(sorted(_PROCESSING_IMPORTS))


__all__ = ["get_processing", "list_processing"]
