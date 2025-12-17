import cv2
import numpy as np
import torch
from torchvision.ops import nms
from typing import List


class_map = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush"
}


class YoloProcessing:
    def __init__(self, image_size: int = 640, score_th: float = 0.85, iou_th: float = 0.7):
        self.image_size = image_size
        self.score_th = score_th
        self.iou_th = iou_th

    # -------------------------
    # LOAD IMAGE
    # -------------------------
    def load(self, path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        return img

    # -------------------------
    # PREPROCESS (BGR → NHWC)
    # -------------------------
    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)   # NHWC

    # -------------------------
    # POSTPROCESS (NMS)
    # -------------------------
    def postprocess(self, outpt: List):
        boxes = outpt[2].reshape(-1, 4)
        scores = outpt[0].reshape(-1)
        classes = outpt[1].reshape(-1)
        # Filter by score
        mask = scores >= self.score_th
        boxes = boxes[mask]
        scores = scores[mask]
        classes = classes[mask]

        if len(scores) == 0:
            return boxes, scores, classes

        t_boxes = torch.tensor(boxes)
        t_scores = torch.tensor(scores)

        keep = nms(t_boxes, t_scores, self.iou_th)

        return boxes[keep], scores[keep], classes[keep]

    # -------------------------
    # DRAW BOXES
    # -------------------------
    def draw(self, img, boxes, scores, classes, color=(0,255,0), save_to: str = "torm.png"):
        h, w = img.shape[:2]
        sx = w / self.image_size
        sy = h / self.image_size

        for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, classes):
            x1 = int(x1 * sx)
            y1 = int(y1 * sy)
            x2 = int(x2 * sx)
            y2 = int(y2 * sy)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{int(cl)} {sc:.2f}",
                        (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)
        cv2.imwrite(save_to, img)
