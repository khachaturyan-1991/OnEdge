from pathlib import Path
from typing import Any

import numpy as np
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore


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
        self._target = None
        self._infer_model = None
        self._configured_infer_model = None
        self._bindings = None
        self._outputs: dict[str, np.ndarray] = {}
        self._output_names: tuple[str, ...] = ()
        self._input_shape: tuple[int, ...] = ()
        self._input_name = "input"

    def _load_model(self) -> None:
        path = Path(self._model_path)
        if path.suffix.lower() != ".hef":
            raise ValueError(f"Expected a .hef model: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)

        try:
            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            self._target = VDevice(params)
            self._infer_model = self._target.create_infer_model(str(path))

            input_names = tuple(getattr(self._infer_model, "input_names", ()))
            if len(input_names) > 1:
                raise NotImplementedError("This loader supports one input only")
            if input_names:
                self._input_name = input_names[0]

            input_stream = self._infer_model.input()
            input_stream.set_format_type(FormatType.FLOAT32)
            self._input_shape = tuple(input_stream.shape)

            self._output_names = tuple(self._infer_model.output_names)
            if not self._output_names:
                raise RuntimeError("HEF has no output streams")
            for name in self._output_names:
                self._infer_model.output(name).set_format_type(FormatType.FLOAT32)

            self._configured_infer_model = self._infer_model.configure()

            self._outputs = {
                name: np.empty(
                    self._infer_model.output(name).shape,
                    dtype=np.float32,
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

    def _infer(self, x: Any) -> list[np.ndarray]:
        if self._bindings is None or self._configured_infer_model is None:
            raise RuntimeError("Hailo model is not configured")

        x = np.asarray(x, dtype=np.float32)
        if x.shape == (1, *self._input_shape):
            x = x[0]
        if x.shape != self._input_shape:
            raise ValueError(
                f"Hailo expects input shape {self._input_shape}, got {x.shape}. "
                "Check NHWC layout and preprocessing."
            )
        x = np.ascontiguousarray(x)
        self._bindings.input().set_buffer(x)
        self._configured_infer_model.run([self._bindings], timeout=1000)

        return [self._outputs[name].copy() for name in self._output_names]

    def _release_resources(self) -> None:
        self._bindings = None
        self._outputs = {}
        self._configured_infer_model = None
        self._infer_model = None
        if self._target is not None:
            self._target.release()
            self._target = None
