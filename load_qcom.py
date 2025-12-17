from qai_appbuilder import (
    QNNContext, QNNConfig, Runtime, LogLevel,
    ProfilingLevel, PerfProfile
)
import numpy as np
import cv2
from typing import List


class DefaultProcessing:

    @staticmethod
    def preprocess(x):
        return x

    @staticmethod
    def postprocess(x):
        return x


class LoadQCOM(QNNContext):

    def __init__(self, name: str, model_path: str, processing):
        QNNConfig.Config(
            "/home/radxa/qairt/2.37.1.250807/lib/aarch64-oe-linux-gcc11.2",
            Runtime.HTP,
            LogLevel.ERROR,
            ProfilingLevel.OFF
        )
        super().__init__(name, model_path)
        self.set_preprocess(processing)

    def set_preprocess(self, processing):
        if processing is None:
            self.preprocess = DefaultProcessing()
        else:
            self.preprocess = processing()

    def default_processing(self, x):
        return x

    def Inference(self, inpt: np.ndarray):
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        try:
            inpt = self.preprocess.preprocess(inpt)
            outpt = super().Inference([inpt])
            outpt = self.preprocess.postprocess(outpt)
        finally:
            PerfProfile.RelPerfProfileGlobal()
        return outpt

