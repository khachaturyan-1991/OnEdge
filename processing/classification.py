import cv2
import numpy as np
import torch
from torchvision.ops import nms
from typing import List

from processing.processing_core import ProcessingCore


class MobilenetV2(ProcessingCore):

    output_layout: str | None = "NCHW"

    def __init__(self, config: dict):
        super().__init__()

        self.mean=np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

        self.image_size = config["processing"]["image_size"][1:]

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        x = x / 255.0
        x = cv2.resize(x, self.image_size)
        x = (x - self.mean) / self.std
        x = np.expand_dims(x, axis=0)
        x = x.transpose(0, 3, 1, 2)
        x = x.astype(np.float32)
        return x

    def postprocess(self, x: List) -> int:
        x = x[0]
        if x.shape == (1, 10):
            x = x.argmax(axis=1)
            x = x[0]
        else:
            x = x.argmax(axis=0)
        return x
