from qai_appbuilder import (
    QNNContext, QNNConfig, Runtime, LogLevel,
    ProfilingLevel, PerfProfile
)
import numpy as np
import cv2
from typing import Any, List, Final, Optional

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore, EmptyProcessing


class LoadQCOM(LoadCore):
    def __init__(
        self,
        config_path: str = "config.json",
        processing: ProcessingCore | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)

        self._name = self.config["name"]
        self._model_path = self.config["model_path"]
        self._context: QNNContext | None = None

    def _load_model(self) -> None:

        QNNConfig.Config(
            "/home/radxa/qairt/2.37.1.250807/lib/aarch64-oe-linux-gcc11.2",
            Runtime.HTP,
            LogLevel.ERROR,
            ProfilingLevel.OFF,
        )

        self._context = QNNContext(
            self._name,
            self._model_path,
        )

    def _load_io_details(self) -> None:
        assert self._context is not None
        # self.input_info = self._context.get_input_details()
        # self.output_info = self._context.get_output_details()

    def _infer(self, x: Any) -> Any:
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        assert self._context is not None
        return self._context.Inference([x])

    def _release_resources(self) -> None:
        if self._context is not None:
            self._context.close()
            self._context = None
        PerfProfile.RelPerfProfileGlobal()
