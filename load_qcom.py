from qai_appbuilder import (
    QNNContext, QNNConfig, Runtime, LogLevel,
    ProfilingLevel, PerfProfile
)
import numpy as np
import cv2
from typing import List


class LoadQCOM(QNNContext):

    def __init__(self, name: str, model_path: str, processing):
        QNNConfig.Config(
            "/home/radxa/qairt/2.37.1.250807/lib/aarch64-oe-linux-gcc11.2",
            Runtime.HTP,
            LogLevel.ERROR,
            ProfilingLevel.OFF
        )
        super().__init__(name, model_path)
        self.preprocess = processing()

    def Inference(self, inpt: np.ndarray):
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        try:
            inpt = self.preprocess.preprocess(inpt)
            outpt = super().Inference([inpt])
            outpt = self.preprocess.postprocess(outpt)
        finally:
            PerfProfile.RelPerfProfileGlobal()
        return outpt

