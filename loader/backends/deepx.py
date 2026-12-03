from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

_SUPPORTED_INPUT_DTYPES: dict[str, np.dtype[Any]] = {
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "int8": np.dtype(np.int8),
    "float32": np.dtype(np.float32),
}


def _parse_input_dtype(value: Any) -> np.dtype[Any] | None:
    if value is None:
        return None
    if not isinstance(value, str):
        supported = ", ".join(sorted(_SUPPORTED_INPUT_DTYPES))
        raise ValueError(
            f"Invalid input_dtype {value!r}: expected string. Supported: {supported}"
        )
    normalized = value.strip().lower()
    dtype = _SUPPORTED_INPUT_DTYPES.get(normalized)
    if dtype is None:
        supported = ", ".join(sorted(_SUPPORTED_INPUT_DTYPES))
        raise ValueError(
            f"Unsupported input_dtype {value!r}. Supported: {supported}"
        )
    return dtype


def _validate_devices(value: Any) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(
            f"Invalid devices {value!r}: expected non-empty list of non-negative ints"
        )
    devices: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(
                f"Invalid device ID {item!r} in devices: expected non-negative int"
            )
        devices.append(item)
    return devices


def _validate_buffer_count(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"Invalid buffer_count {value!r}: expected positive int"
        )
    return value


def _parse_io_details_config(
    value: Any, field_name: str
) -> dict[str, tuple[int, ...]] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            f"Invalid {field_name} {value!r}: expected mapping of tensor name to shape list"
        )
    parsed: dict[str, tuple[int, ...]] = {}
    for name, shape in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid tensor name {name!r} in {field_name}")
        if not isinstance(shape, (list, tuple)):
            raise ValueError(
                f"Invalid shape {shape!r} for {field_name}[{name!r}]"
            )
        dims: list[int] = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(
                    f"Invalid dimension {dim!r} in {field_name}[{name!r}]"
                )
            dims.append(dim)
        parsed[name.strip()] = tuple(dims)
    return parsed


def _apply_option(option: Any, attr_name: str, setter_name: str, value: Any) -> None:
    setter = getattr(option, setter_name, None)
    if callable(setter):
        setter(value)
    else:
        setattr(option, attr_name, value)


def _extract_tensor_field(info: Any, key: str, default: Any = None) -> Any:
    if isinstance(info, dict):
        return info.get(key, default)
    return getattr(info, key, default)


def _probe_tensors_info(
    engine: Any, method_name: str, default_prefix: str
) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    getter = getattr(engine, method_name, None)
    if not callable(getter):
        return {}, {}

    raw_infos = getter()
    if not raw_infos:
        return {}, {}

    details: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}

    for idx, info in enumerate(raw_infos):
        raw_name = _extract_tensor_field(info, "name")
        name = (
            raw_name.strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else f"{default_prefix}_{idx}"
        )
        raw_shape = _extract_tensor_field(info, "shape", ())
        details[name] = tuple(int(dim) for dim in raw_shape)

        raw_dtype = _extract_tensor_field(info, "dtype")
        if raw_dtype is None:
            raw_dtype = _extract_tensor_field(info, "type")
        if raw_dtype is not None:
            dtypes[name] = str(raw_dtype)

    return details, dtypes


class LoadDeepX(LoadCore):
    """Synchronous DEEPX DX-RT inference backend for .dxnn models."""

    default_input_layout: str | None = None
    expects_batch_dim: bool = True

    def __init__(
        self,
        config_path: str | Path = "config.json",
        processing: type[ProcessingCore] | None = None,
    ) -> None:
        super().__init__(config_path=str(config_path), processing=processing)
        self._model_path = self.config["model_path"]

        self._config_input_dtype = _parse_input_dtype(self.config.get("input_dtype"))

        use_ort = self.config.get("use_ort")
        if use_ort is not None and not isinstance(use_ort, bool):
            raise ValueError(f"Invalid use_ort {use_ort!r}: expected bool")
        self._use_ort: bool | None = use_ort

        self._devices: list[int] | None = _validate_devices(self.config.get("devices"))
        self._buffer_count: int | None = _validate_buffer_count(
            self.config.get("buffer_count")
        )
        self._config_input_details = _parse_io_details_config(
            self.config.get("input_details"), "input_details"
        )
        self._config_output_details = _parse_io_details_config(
            self.config.get("output_details"), "output_details"
        )

        self._engine: Any = None
        self._input_name: str = "input"
        self._input_shape: tuple[int, ...] = ()
        self._input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self.input_dtypes: dict[str, str] = {}
        self.output_dtypes: dict[str, str] = {}

    def _load_model(self) -> None:
        path = Path(self._model_path)
        if path.suffix.lower() != ".dxnn":
            raise ValueError(f"Expected a .dxnn model: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)

        try:
            from dx_engine import InferenceEngine, InferenceOption
        except ImportError as exc:
            raise ImportError(
                "dx_engine (DEEPX DX-RT) is required to load .dxnn models."
            ) from exc

        try:
            has_options = any(
                val is not None
                for val in (self._use_ort, self._devices, self._buffer_count)
            )
            if has_options:
                option = InferenceOption()
                if self._use_ort is not None:
                    _apply_option(option, "use_ort", "set_use_ort", self._use_ort)
                if self._devices is not None:
                    _apply_option(option, "devices", "set_devices", self._devices)
                if self._buffer_count is not None:
                    _apply_option(
                        option, "buffer_count", "set_buffer_count", self._buffer_count
                    )
                self._engine = InferenceEngine(str(path), option)
            else:
                self._engine = InferenceEngine(str(path))

            if getattr(self._engine, "is_multi_input_model", lambda: False)():
                raise NotImplementedError(
                    "LoadDeepX currently supports single-input models only"
                )
        except Exception:
            self._release_resources()
            raise

    def _load_io_details(self) -> None:
        probed_inputs, probed_input_dtypes = _probe_tensors_info(
            self._engine, "get_input_tensors_info", "input"
        )
        probed_outputs, probed_output_dtypes = _probe_tensors_info(
            self._engine, "get_output_tensors_info", "output"
        )

        self.input_details = (
            dict(self._config_input_details)
            if self._config_input_details is not None
            else probed_inputs
        )
        self.output_details = (
            dict(self._config_output_details)
            if self._config_output_details is not None
            else probed_outputs
        )
        self.input_dtypes = probed_input_dtypes
        self.output_dtypes = probed_output_dtypes

        if self.input_details:
            self._input_name, self._input_shape = next(iter(self.input_details.items()))
        else:
            self._input_name = "input"
            self._input_shape = ()

        if self._config_input_dtype is not None:
            self._input_dtype = self._config_input_dtype
        else:
            probed_str = self.input_dtypes.get(self._input_name)
            if probed_str is None and self.input_dtypes:
                probed_str = next(iter(self.input_dtypes.values()))
            if isinstance(probed_str, str):
                self._input_dtype = _SUPPORTED_INPUT_DTYPES.get(
                    probed_str.strip().lower(), np.dtype(np.float32)
                )
            else:
                self._input_dtype = np.dtype(np.float32)

    def _infer(self, x: Any) -> list[np.ndarray]:
        if self._engine is None:
            raise RuntimeError("DEEPX engine is not loaded")

        arr = np.ascontiguousarray(x, dtype=self._input_dtype)
        if self._input_shape and all(
            isinstance(dim, int) and dim > 0 for dim in self._input_shape
        ):
            if arr.shape != self._input_shape:
                raise ValueError(
                    f"DEEPX expects input shape {self._input_shape}, got {arr.shape}"
                )

        outputs = self._engine.run([arr])
        if not outputs:
            raise RuntimeError(
                f"DEEPX inference returned no outputs for {self._model_path}"
            )
        return [np.asarray(out).copy() for out in outputs]

    def _release_resources(self) -> None:
        self._engine = None
        self._input_shape = ()
        self._input_name = "input"
        self._input_dtype = np.dtype(np.float32)
        self.input_dtypes = {}
        self.output_dtypes = {}
        self.input_details = {}
        self.output_details = {}
