from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

SUPPORTED_DTYPES: tuple[str, ...] = ("uint8", "uint16", "float32")

STR_TO_FORMAT_TYPE: dict[str, FormatType] = {
    "uint8": FormatType.UINT8,
    "uint16": FormatType.UINT16,
    "float32": FormatType.FLOAT32,
}

FORMAT_TYPE_TO_DTYPE: dict[FormatType, np.dtype[Any]] = {
    FormatType.UINT8: np.dtype(np.uint8),
    FormatType.UINT16: np.dtype(np.uint16),
    FormatType.FLOAT32: np.dtype(np.float32),
}

DTYPE_TO_FORMAT_TYPE: dict[np.dtype[Any], FormatType] = {
    dtype: fmt for fmt, dtype in FORMAT_TYPE_TO_DTYPE.items()
}


def dtype_to_format_type(dtype: Any) -> FormatType:
    """Resolve a dtype string or NumPy dtype to its Hailo FormatType."""
    if isinstance(dtype, str):
        normalized = dtype.strip().lower()
        fmt = STR_TO_FORMAT_TYPE.get(normalized)
        if fmt is None:
            supported = ", ".join(SUPPORTED_DTYPES)
            raise ValueError(
                f"Unsupported dtype {dtype!r}. Supported values: {supported}"
            )
        return fmt

    if isinstance(dtype, bool) or dtype is None:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Unsupported dtype {dtype!r}. Supported values: {supported}"
        )

    try:
        np_dtype = np.dtype(dtype)
    except TypeError as exc:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Unsupported dtype {dtype!r}. Supported values: {supported}"
        ) from exc

    fmt = DTYPE_TO_FORMAT_TYPE.get(np_dtype)
    if fmt is None:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Unsupported dtype {dtype!r}. Supported values: {supported}"
        )
    return fmt


def format_type_to_dtype(fmt: FormatType) -> np.dtype[Any]:
    """Resolve a concrete Hailo FormatType to its NumPy dtype."""
    dtype = FORMAT_TYPE_TO_DTYPE.get(fmt)
    if dtype is None:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Unsupported FormatType {fmt!r}. Supported values: {supported}"
        )
    return dtype


def _parse_config_dtype(value: Any, field_name: str) -> tuple[FormatType, np.dtype[Any]]:
    if not isinstance(value, str):
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Invalid {field_name} {value!r}: expected string. Supported values: {supported}"
        )
    normalized = value.strip().lower()
    fmt = STR_TO_FORMAT_TYPE.get(normalized)
    if fmt is None:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Unsupported {field_name} {value!r}. Supported values: {supported}"
        )
    return fmt, FORMAT_TYPE_TO_DTYPE[fmt]


def _resolve_stream_dtype(
    stream: Any,
    override: Any,
    field_name: str,
) -> np.dtype[Any]:
    if override is not None:
        fmt, dtype = _parse_config_dtype(override, field_name)
        stream.set_format_type(fmt)
        return dtype

    native_fmt = stream.format.type
    if native_fmt == FormatType.AUTO or native_fmt not in FORMAT_TYPE_TO_DTYPE:
        stream.set_format_type(FormatType.FLOAT32)
        return FORMAT_TYPE_TO_DTYPE[FormatType.FLOAT32]

    return FORMAT_TYPE_TO_DTYPE[native_fmt]


def _validate_timeout_ms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"Invalid timeout_ms {value!r}: expected a positive integer (milliseconds)"
        )
    return value


class LoadHailo(LoadCore):
    """Synchronous PyHailoRT inference for one input and one or more outputs.

    A single instance is not safe for concurrent run() calls.
    """

    def __init__(
        self,
        config_path: str = "config.json",
        processing: type[ProcessingCore] | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._model_path = self.config["model_path"]
        self._timeout_ms: int = _validate_timeout_ms(
            self.config.get("timeout_ms", 1000)
        )
        self._exit_stack: ExitStack | None = None
        self._target = None
        self._infer_model = None
        self._configured_infer_model = None
        self._bindings = None
        self._outputs: dict[str, np.ndarray] = {}
        self._output_names: tuple[str, ...] = ()
        self._input_shape: tuple[int, ...] = ()
        self._input_name = "input"
        self._input_dtype: np.dtype[Any] | None = None
        self._output_dtypes: dict[str, np.dtype[Any]] = {}
        self.input_dtype: np.dtype[Any] | None = None
        self.input_dtypes: dict[str, np.dtype[Any]] = {}
        self.output_dtypes: dict[str, np.dtype[Any]] = {}

    def _resolve_output_dtypes(self, output_dtype_cfg: Any) -> dict[str, np.dtype[Any]]:
        if output_dtype_cfg is None:
            return {
                name: _resolve_stream_dtype(
                    self._infer_model.output(name),
                    None,
                    f"output_dtype[{name!r}]",
                )
                for name in self._output_names
            }

        if isinstance(output_dtype_cfg, str):
            fmt, dtype = _parse_config_dtype(output_dtype_cfg, "output_dtype")
            resolved: dict[str, np.dtype[Any]] = {}
            for name in self._output_names:
                self._infer_model.output(name).set_format_type(fmt)
                resolved[name] = dtype
            return resolved

        if isinstance(output_dtype_cfg, dict):
            unknown = set(output_dtype_cfg.keys()) - set(self._output_names)
            if unknown:
                unknown_names = ", ".join(sorted(map(str, unknown)))
                valid_names = ", ".join(self._output_names)
                raise ValueError(
                    f"Unknown output name(s) in output_dtype: {unknown_names}. "
                    f"Available outputs: {valid_names}"
                )
            parsed_overrides = {
                name: _parse_config_dtype(override, f"output_dtype[{name!r}]")
                for name, override in output_dtype_cfg.items()
            }
            resolved = {}
            for name in self._output_names:
                if name in parsed_overrides:
                    fmt, dtype = parsed_overrides[name]
                    self._infer_model.output(name).set_format_type(fmt)
                    resolved[name] = dtype
                else:
                    resolved[name] = _resolve_stream_dtype(
                        self._infer_model.output(name),
                        None,
                        f"output_dtype[{name!r}]",
                    )
            return resolved

        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(
            f"Invalid output_dtype {output_dtype_cfg!r}: expected string or dict. "
            f"Supported values: {supported}"
        )

    def _load_model(self) -> None:
        path = Path(self._model_path)
        if path.suffix.lower() != ".hef":
            raise ValueError(f"Expected a .hef model: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)

        try:
            stack = ExitStack()
            self._exit_stack = stack

            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            self._target = stack.enter_context(VDevice(params))
            self._infer_model = self._target.create_infer_model(str(path))

            input_names = tuple(getattr(self._infer_model, "input_names", ()))
            if len(input_names) > 1:
                raise NotImplementedError("This loader supports one input only")
            if input_names:
                self._input_name = input_names[0]

            input_stream = self._infer_model.input()
            self._input_dtype = _resolve_stream_dtype(
                input_stream,
                self.config.get("input_dtype"),
                "input_dtype",
            )
            self._input_shape = tuple(input_stream.shape)

            self._output_names = tuple(self._infer_model.output_names)
            if not self._output_names:
                raise RuntimeError("HEF has no output streams")
            self._output_dtypes = self._resolve_output_dtypes(
                self.config.get("output_dtype")
            )

            self._configured_infer_model = stack.enter_context(
                self._infer_model.configure()
            )

            self._outputs = {
                name: np.empty(
                    self._infer_model.output(name).shape,
                    dtype=self._output_dtypes[name],
                )
                for name in self._output_names
            }
            self._bindings = self._configured_infer_model.create_bindings(
                output_buffers=self._outputs
            )
        except Exception:
            self._release_resources()
            raise

    def _load_io_details(self) -> None:
        self.input_details = {self._input_name: self._input_shape}
        self.output_details = {
            name: tuple(self._infer_model.output(name).shape)
            for name in self._output_names
        }
        self.input_dtype = self._input_dtype
        self.input_dtypes = (
            {self._input_name: self._input_dtype}
            if self._input_dtype is not None
            else {}
        )
        self.output_dtypes = dict(self._output_dtypes)

    def _infer(self, x: Any) -> list[np.ndarray]:
        if (
            self._bindings is None
            or self._configured_infer_model is None
            or self._input_dtype is None
        ):
            raise RuntimeError("Hailo model is not configured")

        x = np.asarray(x, dtype=self._input_dtype)
        if x.shape == (1, *self._input_shape):
            x = x[0]
        if x.shape != self._input_shape:
            raise ValueError(
                f"Hailo expects input shape {self._input_shape}, got {x.shape}. "
                "Check NHWC layout and preprocessing."
            )
        x = np.ascontiguousarray(x)
        self._bindings.input().set_buffer(x)
        self._configured_infer_model.run([self._bindings], timeout=self._timeout_ms)

        return [self._outputs[name].copy() for name in self._output_names]

    def _release_resources(self) -> None:
        self._bindings = None
        self._outputs = {}
        self._output_names = ()
        self._input_dtype = None
        self._output_dtypes = {}
        self.input_dtype = None
        self.input_dtypes = {}
        self.output_dtypes = {}
        self._configured_infer_model = None
        self._infer_model = None
        self._target = None
        if self._exit_stack is not None:
            exit_stack = self._exit_stack
            self._exit_stack = None
            exit_stack.close()
