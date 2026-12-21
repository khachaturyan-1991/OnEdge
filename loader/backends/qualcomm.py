from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from qai_appbuilder import QNNContext


QNN_HOST_ARCH = "aarch64-oe-linux-gcc11.2"

_VALID_RUNTIMES = ("HTP", "CPU")
_VALID_LOG_LEVELS = ("ERROR", "WARN", "INFO", "VERBOSE", "DEBUG")
_VALID_PROFILING_LEVELS = ("OFF", "BASIC", "DETAILED")


def qairt_sdk_root() -> Path:
    root = os.environ.get("QAIRT_SDK_ROOT") or os.environ.get("QNN_SDK_ROOT")
    if not root:
        raise RuntimeError("Set QAIRT_SDK_ROOT or QNN_SDK_ROOT to the active QAIRT SDK")
    return Path(root).expanduser().resolve()


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid {field_name} {value!r}: expected non-empty string")
    return value.strip()


def _validate_choice(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported {field_name} {value!r}. Supported values: {', '.join(allowed)}"
        )
    normalized = value.strip().upper()
    if normalized not in allowed:
        raise ValueError(
            f"Unsupported {field_name} {value!r}. Supported values: {', '.join(allowed)}"
        )
    return normalized


def _normalize_dsp_arch(value: Any) -> str:
    raw = _validate_non_empty_str(value, "dsp_arch")
    stripped = raw.removeprefix("v").removeprefix("V")
    if not stripped:
        raise ValueError(f"Invalid dsp_arch {value!r}: expected architecture version")
    return f"v{stripped}"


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
        tensor_name = _validate_non_empty_str(name, f"{field_name} key")
        if not isinstance(shape, (list, tuple)):
            raise ValueError(
                f"Invalid shape for {field_name}[{tensor_name!r}]: {shape!r}"
            )
        dims: list[int] = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(
                    f"Invalid dimension {dim!r} in {field_name}[{tensor_name!r}]"
                )
            dims.append(dim)
        parsed[tensor_name] = tuple(dims)
    return parsed


def _probe_context_io(
    context: Any,
    shapes_attr: str,
    names_attr: str,
    dtypes_attr: str,
    default_prefix: str,
) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    shapes_fn = getattr(context, shapes_attr, None)
    if not callable(shapes_fn):
        return {}, {}

    raw_shapes = shapes_fn()
    if not raw_shapes:
        return {}, {}

    shapes = [tuple(int(dim) for dim in shape) for shape in raw_shapes]

    names_fn = getattr(context, names_attr, None)
    raw_names = names_fn() if callable(names_fn) else None
    if raw_names is not None and len(raw_names) == len(shapes):
        names = [str(name) for name in raw_names]
    else:
        names = [f"{default_prefix}_{idx}" for idx in range(len(shapes))]

    details = dict(zip(names, shapes))

    dtypes_fn = getattr(context, dtypes_attr, None)
    raw_dtypes = dtypes_fn() if callable(dtypes_fn) else None
    if raw_dtypes is not None and len(raw_dtypes) == len(names):
        dtypes = {name: str(dtype) for name, dtype in zip(names, raw_dtypes)}
    else:
        dtypes = {}

    return details, dtypes


class LoadQCOM(LoadCore):
    def __init__(
        self,
        config_path: str = "config.json",
        processing: ProcessingCore | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)

        self._name = self.config["name"]
        self._model_path = self.config["model_path"]
        self._host_arch: str = _validate_non_empty_str(
            self.config.get("host_arch")
            if self.config.get("host_arch") is not None
            else os.environ.get("QNN_HOST_ARCH", QNN_HOST_ARCH),
            "host_arch",
        )
        self._dsp_arch: str = _normalize_dsp_arch(
            self.config.get("dsp_arch")
            if self.config.get("dsp_arch") is not None
            else os.environ.get("DSP_ARCH", "68")
        )
        self._runtime: str = _validate_choice(
            self.config.get("runtime", "HTP"), _VALID_RUNTIMES, "runtime"
        )
        self._log_level: str = _validate_choice(
            self.config.get("log_level", "ERROR"), _VALID_LOG_LEVELS, "log_level"
        )
        self._profiling_level: str = _validate_choice(
            self.config.get("profiling_level", "OFF"),
            _VALID_PROFILING_LEVELS,
            "profiling_level",
        )
        self._config_input_details = _parse_io_details_config(
            self.config.get("input_details"), "input_details"
        )
        self._config_output_details = _parse_io_details_config(
            self.config.get("output_details"), "output_details"
        )
        reshape_outputs = self.config.get("reshape_outputs", True)
        if not isinstance(reshape_outputs, bool):
            raise ValueError(
                f"Invalid reshape_outputs {reshape_outputs!r}: expected bool"
            )
        self._reshape_outputs: bool = reshape_outputs

        self._context: QNNContext | None = None
        self._native_output_shapes: list[tuple[int, ...]] = []
        self.input_dtypes: dict[str, str] = {}
        self.output_dtypes: dict[str, str] = {}

    def _load_model(self) -> None:
        if not Path(self._model_path).is_file():
            raise FileNotFoundError(self._model_path)

        root = qairt_sdk_root()
        host_libs = root / "lib" / self._host_arch

        if self._runtime == "HTP":
            dsp_libs = root / "lib" / f"hexagon-{self._dsp_arch}" / "unsigned"
            required_libs = (
                host_libs / "libQnnHtp.so",
                host_libs / "libQnnSystem.so",
                host_libs / f"libQnnHtp{self._dsp_arch.upper()}Stub.so",
                dsp_libs / f"libQnnHtp{self._dsp_arch.upper()}Skel.so",
            )
            for library in required_libs:
                if not library.is_file():
                    raise FileNotFoundError(f"QAIRT library not found: {library}")

            # FastRPC must find the skel from the same SDK as the host stub first.
            dsp_paths = os.environ.get("ADSP_LIBRARY_PATH", "").split(";")
            os.environ["ADSP_LIBRARY_PATH"] = ";".join(
                [str(dsp_libs)] + [p for p in dsp_paths if p and p != str(dsp_libs)]
            )
        else:
            for library in (
                host_libs / "libQnnCpu.so",
                host_libs / "libQnnSystem.so",
            ):
                if not library.is_file():
                    raise FileNotFoundError(f"QAIRT library not found: {library}")

        from qai_appbuilder import LogLevel, ProfilingLevel, QNNConfig, QNNContext, Runtime

        runtime_map = {
            "HTP": Runtime.HTP,
            "CPU": Runtime.CPU,
        }
        log_level_map = {
            "ERROR": LogLevel.ERROR,
            "WARN": LogLevel.WARN,
            "INFO": LogLevel.INFO,
            "VERBOSE": LogLevel.VERBOSE,
            "DEBUG": LogLevel.DEBUG,
        }
        profiling_level_map = {
            "OFF": ProfilingLevel.OFF,
            "BASIC": ProfilingLevel.BASIC,
            "DETAILED": ProfilingLevel.DETAILED,
        }

        try:
            QNNConfig.Config(
                str(host_libs),
                runtime_map[self._runtime],
                log_level_map[self._log_level],
                profiling_level_map[self._profiling_level],
            )
            self._context = QNNContext(self._name, self._model_path)
        except Exception as exc:
            self._release_resources()
            raise RuntimeError(
                f"Failed to initialize QNN context for '{self._model_path}' "
                f"(runtime={self._runtime}, dsp_arch={self._dsp_arch}): {exc}"
            ) from exc
        logger.info(
            "QNN context initialized (name=%s, runtime=%s, dsp_arch=%s, path=%s)",
            self._name,
            self._runtime,
            self._dsp_arch,
            self._model_path,
        )

    def _load_io_details(self) -> None:
        probed_inputs, probed_input_dtypes = _probe_context_io(
            self._context,
            "getInputShapes",
            "getInputName",
            "getInputDataType",
            "input",
        )
        probed_outputs, probed_output_dtypes = _probe_context_io(
            self._context,
            "getOutputShapes",
            "getOutputName",
            "getOutputDataType",
            "output",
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
        self._native_output_shapes = list(self.output_details.values())

    def _infer(self, x: Any) -> Any:
        assert self._context is not None
        if isinstance(x, np.ndarray):
            x = np.ascontiguousarray(x)

        outputs = self._context.Inference([x])
        # AppBuilder 2.38 can log a native failure and return an empty list.
        if not outputs:
            raise RuntimeError(
                f"QNN inference returned no outputs for {self._name}; see the QNN log"
            )

        if self._reshape_outputs and self._native_output_shapes:
            if len(outputs) != len(self._native_output_shapes):
                raise RuntimeError(
                    f"QNN inference returned {len(outputs)} outputs, "
                    f"expected {len(self._native_output_shapes)} for {self._name}"
                )
            reshaped: list[np.ndarray] = []
            for idx, (tensor, target_shape) in enumerate(
                zip(outputs, self._native_output_shapes)
            ):
                arr = tensor if isinstance(tensor, np.ndarray) else np.asarray(tensor)
                if arr.shape != target_shape:
                    expected_size = math.prod(target_shape)
                    if arr.size != expected_size:
                        raise ValueError(
                            f"QNN output[{idx}] has {arr.size} elements, cannot reshape "
                            f"to {target_shape} (expected {expected_size} elements)"
                        )
                    arr = arr.reshape(target_shape)
                reshaped.append(arr)
            return reshaped

        return outputs

    def _release_resources(self) -> None:
        # Releasing the wrapper invokes AppBuilder's native context destructor.
        self._context = None
        self._native_output_shapes = []
        self.input_dtypes = {}
        self.output_dtypes = {}
