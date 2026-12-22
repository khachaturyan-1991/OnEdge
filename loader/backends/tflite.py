from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

logger = logging.getLogger(__name__)

_SUPPORTED_INPUT_DTYPES: dict[str, np.dtype[Any]] = {
    "uint8": np.dtype(np.uint8),
    "int8": np.dtype(np.int8),
    "int16": np.dtype(np.int16),
    "float16": np.dtype(np.float16),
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


def _validate_delegate_paths(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("Invalid delegate_path: expected non-empty string")
        return [value.strip()]
    if isinstance(value, (list, tuple)) and len(value) > 0:
        paths: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Invalid delegate_path entry {item!r}: expected non-empty string"
                )
            paths.append(item.strip())
        return paths
    raise ValueError(
        f"Invalid delegate_path {value!r}: expected str or non-empty list[str]"
    )


def _validate_num_threads(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Invalid num_threads {value!r}: expected positive int")
    return value


def _validate_bool_option(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Invalid {field_name} {value!r}: expected bool")
    return value


def _parse_quantization(detail: dict[str, Any]) -> tuple[float, int]:
    raw = detail.get("quantization")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return (0.0, 0)
    try:
        scale = float(raw[0])
        zero_point = int(raw[1])
    except (TypeError, ValueError):
        return (0.0, 0)
    if not np.isfinite(scale) or scale <= 0.0:
        return (0.0, 0)
    return (scale, zero_point)


def _import_tflite_interpreter() -> Any:
    try:
        import tflite_runtime.interpreter as tflite

        return tflite
    except ImportError:
        try:
            import ai_edge_litert.interpreter as tflite

            return tflite
        except ImportError as exc:
            raise ImportError(
                "tflite_runtime (or ai_edge_litert) is required to load .tflite models."
            ) from exc


class LoadTflite(LoadCore):
    """Synchronous TFLite / LiteRT inference backend for .tflite models."""

    default_input_layout: str | None = "NHWC"
    expects_batch_dim: bool = True

    def __init__(
        self,
        config_path: str | Path = "config.json",
        processing: type[ProcessingCore] | None = None,
    ) -> None:
        super().__init__(config_path=str(config_path), processing=processing)
        self._model_path = self.config["model_path"]

        self._delegate_paths: list[str] | None = _validate_delegate_paths(
            self.config.get("delegate_path")
        )
        delegate_options = self.config.get("delegate_options")
        if delegate_options is not None and not isinstance(delegate_options, dict):
            raise ValueError(
                f"Invalid delegate_options {delegate_options!r}: expected dict"
            )
        self._delegate_options: dict[str, Any] | None = (
            dict(delegate_options) if delegate_options is not None else None
        )
        self._num_threads: int | None = _validate_num_threads(
            self.config.get("num_threads")
        )
        self._config_input_dtype: np.dtype[Any] | None = _parse_input_dtype(
            self.config.get("input_dtype")
        )
        self._quantize_inputs: bool = _validate_bool_option(
            self.config.get("quantize_inputs", True), "quantize_inputs"
        )
        self._dequantize_outputs: bool = _validate_bool_option(
            self.config.get("dequantize_outputs", True), "dequantize_outputs"
        )

        self._interpreter: Any = None
        self._delegates: list[Any] = []
        self._input_index: int | None = None
        self._input_name: str = "input"
        self._input_shape: tuple[int, ...] = ()
        self._input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self._input_quantization: tuple[float, int] = (0.0, 0)
        self._output_indices: list[int] = []
        self._output_names: list[str] = []
        self._output_quantization: list[tuple[float, int]] = []
        self.input_dtypes: dict[str, str] = {}
        self.output_dtypes: dict[str, str] = {}

    def _load_model(self) -> None:
        path = Path(self._model_path)
        if path.suffix.lower() != ".tflite":
            raise ValueError(f"Expected a .tflite model: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)

        tflite = _import_tflite_interpreter()

        try:
            if self._delegate_paths:
                for dp in self._delegate_paths:
                    if not Path(dp).is_file():
                        raise FileNotFoundError(f"TFLite delegate not found: {dp}")
                    logger.info("Delegate found: %s", dp)
                    try:
                        if self._delegate_options is not None:
                            delegate = tflite.load_delegate(
                                dp, options=self._delegate_options
                            )
                        else:
                            delegate = tflite.load_delegate(dp)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Failed to load TFLite delegate '{dp}': {exc}"
                        ) from exc
                    if delegate is None:
                        raise RuntimeError(
                            f"TFLite load_delegate('{dp}') returned None"
                        )
                    self._delegates.append(delegate)
                    if self._delegate_options is not None:
                        logger.info(
                            "Delegate loaded: %s (options=%s)",
                            dp,
                            sorted(self._delegate_options.keys()),
                        )
                    else:
                        logger.info("Delegate loaded: %s", dp)

            kwargs: dict[str, Any] = {"model_path": str(path)}
            if self._delegates:
                kwargs["experimental_delegates"] = self._delegates
            if self._num_threads is not None:
                kwargs["num_threads"] = self._num_threads

            self._interpreter = tflite.Interpreter(**kwargs)
            self._interpreter.allocate_tensors()

            raw_inputs = self._interpreter.get_input_details()
            if len(raw_inputs) != 1:
                raise NotImplementedError(
                    "LoadTflite currently supports single-input models only"
                )
        except Exception as exc:
            if self._delegates or self._delegate_paths:
                logger.error(
                    "TFLite interpreter/delegate initialization failed "
                    "(model=%s, delegates=%s, num_threads=%s): %s",
                    path,
                    self._delegate_paths,
                    self._num_threads,
                    exc,
                )
            self._release_resources()
            raise

    def _load_io_details(self) -> None:
        assert self._interpreter is not None
        raw_input = self._interpreter.get_input_details()[0]
        raw_outputs = self._interpreter.get_output_details()

        self._input_index = int(raw_input["index"])
        self._input_name = str(raw_input.get("name") or "input_0")
        self._input_shape = tuple(int(dim) for dim in raw_input["shape"])
        self._input_dtype = (
            self._config_input_dtype
            if self._config_input_dtype is not None
            else np.dtype(raw_input["dtype"])
        )
        self._input_quantization = _parse_quantization(raw_input)

        self.input_details = {self._input_name: self._input_shape}
        self.input_dtypes = {self._input_name: str(self._input_dtype)}

        output_details: dict[str, tuple[int, ...]] = {}
        output_dtypes: dict[str, str] = {}
        output_indices: list[int] = []
        output_quantization: list[tuple[float, int]] = []
        for idx, out_info in enumerate(raw_outputs):
            name = str(out_info.get("name") or f"output_{idx}")
            output_details[name] = tuple(int(dim) for dim in out_info["shape"])
            output_dtypes[name] = str(np.dtype(out_info["dtype"]))
            output_indices.append(int(out_info["index"]))
            output_quantization.append(_parse_quantization(out_info))

        self.output_details = output_details
        self.output_dtypes = output_dtypes
        self._output_indices = output_indices
        self._output_names = list(output_details.keys())
        self._output_quantization = output_quantization

    def _infer(self, x: Any) -> list[np.ndarray]:
        if self._interpreter is None or self._input_index is None:
            raise RuntimeError("TFLite interpreter is not loaded")

        src = np.asarray(x)
        in_scale, in_zp = self._input_quantization
        if (
            self._quantize_inputs
            and np.issubdtype(self._input_dtype, np.integer)
            and in_scale > 0.0
        ):
            if src.dtype == self._input_dtype:
                arr = np.ascontiguousarray(src)
            elif np.issubdtype(src.dtype, np.floating):
                info = np.iinfo(self._input_dtype)
                q = np.rint(src.astype(np.float32, copy=False) / in_scale + in_zp)
                arr = np.ascontiguousarray(
                    np.clip(q, info.min, info.max), dtype=self._input_dtype
                )
            elif (
                self._input_dtype == np.dtype(np.int8)
                and src.dtype == np.dtype(np.uint8)
                and abs(in_scale - (1.0 / 255.0)) < 1e-4
                and in_zp == -128
            ):
                arr = np.ascontiguousarray(src.astype(np.int16) - 128, dtype=np.int8)
            else:
                arr = np.ascontiguousarray(src, dtype=self._input_dtype)
        else:
            arr = np.ascontiguousarray(src, dtype=self._input_dtype)

        if self._input_shape and all(
            isinstance(dim, int) and dim > 0 for dim in self._input_shape
        ):
            if arr.shape != self._input_shape:
                raise ValueError(
                    f"TFLite expects input shape {self._input_shape}, got {arr.shape}"
                )

        self._interpreter.set_tensor(self._input_index, arr)
        self._interpreter.invoke()

        outputs: list[np.ndarray] = []
        for idx, (out_scale, out_zp) in zip(
            self._output_indices, self._output_quantization
        ):
            out = np.asarray(self._interpreter.get_tensor(idx))
            if (
                self._dequantize_outputs
                and np.issubdtype(out.dtype, np.integer)
                and out_scale > 0.0
            ):
                outputs.append(
                    (out.astype(np.float32) - float(out_zp)) * float(out_scale)
                )
            else:
                outputs.append(out.copy())
        return outputs

    def _release_resources(self) -> None:
        self._interpreter = None
        self._delegates = []
        self._input_index = None
        self._input_name = "input"
        self._input_shape = ()
        self._input_dtype = np.dtype(np.float32)
        self._input_quantization = (0.0, 0)
        self._output_indices = []
        self._output_names = []
        self._output_quantization = []
        self.input_dtypes = {}
        self.output_dtypes = {}
        self.input_details = {}
        self.output_details = {}
