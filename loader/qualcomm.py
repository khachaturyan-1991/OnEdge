from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore

if TYPE_CHECKING:
    from qai_appbuilder import QNNContext


QNN_HOST_ARCH = "aarch64-oe-linux-gcc11.2"


def qairt_sdk_root() -> Path:
    root = os.environ.get("QAIRT_SDK_ROOT") or os.environ.get("QNN_SDK_ROOT")
    if not root:
        raise RuntimeError("Set QAIRT_SDK_ROOT or QNN_SDK_ROOT to the active QAIRT SDK")
    return Path(root).expanduser().resolve()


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
        root = qairt_sdk_root()
        host_libs = root / "lib" / QNN_HOST_ARCH
        dsp_arch = f"v{os.environ.get('DSP_ARCH', '68').removeprefix('v')}"
        dsp_libs = root / "lib" / f"hexagon-{dsp_arch}" / "unsigned"
        for library in (
            host_libs / "libQnnHtp.so",
            host_libs / "libQnnSystem.so",
            host_libs / f"libQnnHtp{dsp_arch.upper()}Stub.so",
            dsp_libs / f"libQnnHtp{dsp_arch.upper()}Skel.so",
        ):
            if not library.is_file():
                raise FileNotFoundError(f"QAIRT library not found: {library}")

        # FastRPC must find the skel from the same SDK as the host stub first.
        dsp_paths = os.environ.get("ADSP_LIBRARY_PATH", "").split(";")
        os.environ["ADSP_LIBRARY_PATH"] = ";".join(
            [str(dsp_libs)] + [p for p in dsp_paths if p and p != str(dsp_libs)]
        )

        from qai_appbuilder import LogLevel, ProfilingLevel, QNNConfig, QNNContext, Runtime

        QNNConfig.Config(
            str(host_libs),
            Runtime.HTP,
            LogLevel.ERROR,
            ProfilingLevel.OFF,
        )
        self._context = QNNContext(self._name, self._model_path)

    def _load_io_details(self) -> None:
        # The installed AppBuilder API does not expose tensor metadata.
        pass

    def _infer(self, x: Any) -> Any:
        assert self._context is not None
        outputs = self._context.Inference([x])
        # AppBuilder 2.38 can log a native failure and return an empty list.
        if not outputs:
            raise RuntimeError(f"QNN inference returned no outputs for {self._name}; see the QNN log")
        return outputs

    def _release_resources(self) -> None:
        # Releasing the wrapper invokes AppBuilder's native context destructor.
        self._context = None
