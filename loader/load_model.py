import os
import json
from pathlib import Path


_LOADER_IMPORTS = {
    "onnx": ("loader.onnx", "LoadONNX"),
    "bin": ("loader.qualcomm", "LoadQCOM"),
    "dlc": ("loader.qualcomm", "LoadQCOM"),
    "so": ("loader.qualcomm", "LoadQCOM"),
    "hef": ("loader.hailo", "LoadHailo")
}


def load_model(config_path: str, processing):
    config = json.load(open(config_path))

    model_path = config["model_path"]
    model_type = Path(model_path).suffix.lstrip(".").lower()

    if model_type not in _LOADER_IMPORTS:
        raise ValueError(f"Unsupported model type: {model_type}")

    module_name, class_name = _LOADER_IMPORTS[model_type]
    module = __import__(module_name, fromlist=[class_name])
    loader_cls = getattr(module, class_name)

    return loader_cls(config_path, processing)
