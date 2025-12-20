import cv2
import numpy as np
import torch
from torchvision.ops import nms
from typing import List

from processing.processing_core import ProcessingCore


yolo_class_map = {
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


class YoloV7(ProcessingCore):

    def __init__(self, config: dict):
        super().__init__()

        self.image_size = config["processing"]["image_size"][:2]
        self.score_th = config["processing"]["score_threshold"]
        self.iou_th = config["processing"]["iou_threshold"]
        self.num_classes = config["processing"]["num_classes"]

        # Canonical YOLOv7 anchors (must match training!)
        self.anchors = {
            8:  np.array([(10,13), (16,30), (33,23)], dtype=np.float32),
            16: np.array([(30,61), (62,45), (59,119)], dtype=np.float32),
            32: np.array([(116,90), (156,198), (373,326)], dtype=np.float32),
        }

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size)
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def reshape_yolo_head(flat, H=80, W=80, A=3, C=80):
        return flat.reshape(1, H, W, A, 5 + C)

    def _decode_head(self, output, stride):
        """
        output: (1, H, W, A, 5+C)
        """
        H = self.image_size[0] // stride
        W = self.image_size[1] // stride
        A = 3
        C = self.num_classes

        output = output.reshape(1, H, W, A, 5 + C)
        output = output[0]
        
        anchors = self.anchors[stride]

        output = self._sigmoid(output)

        boxes = []
        scores = []
        classes = []

        for y in range(H):
            for x in range(W):
                for a in range(A):
                    tx, ty, tw, th = output[y, x, a, :4]
                    obj = output[y, x, a, 4]
                    cls_probs = output[y, x, a, 5:]

                    cls_id = np.argmax(cls_probs)
                    score = obj * cls_probs[cls_id]

                    if score < self.score_th:
                        continue

                    cx = (x + tx) * stride
                    cy = (y + ty) * stride

                    aw, ah = anchors[a]
                    bw = aw * np.exp(tw)
                    bh = ah * np.exp(th)

                    x1 = cx - bw / 2
                    y1 = cy - bh / 2
                    x2 = cx + bw / 2
                    y2 = cy + bh / 2

                    boxes.append([x1, y1, x2, y2])
                    scores.append(score)
                    classes.append(cls_id)

        return boxes, scores, classes

    def postprocess(self, outputs: List):
        all_boxes = []
        all_scores = []
        all_classes = []

        for output, stride in zip(outputs, [8, 16, 32]):
            b, s, c = self._decode_head(output, stride)
            all_boxes.extend(b)
            all_scores.extend(s)
            all_classes.extend(c)

        if len(all_scores) == 0:
            return np.array([]), np.array([]), np.array([])

        boxes = np.array(all_boxes)
        scores = np.array(all_scores)
        classes = np.array(all_classes)

        t_boxes = torch.tensor(boxes, dtype=torch.float32)
        t_scores = torch.tensor(scores, dtype=torch.float32)

        keep = nms(t_boxes, t_scores, self.iou_th)

        return boxes[keep], scores[keep], classes[keep]

    def draw(self, img, boxes, scores, classes, color=(0,255,0), save_to: str = "torm.png"):
        print(f"=== {boxes}")
        h, w = img.shape[:2]
        sx = w / self.image_size[0]
        sy = h / self.image_size[1]

        for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, classes):
            x1 = int(x1 * sx)
            y1 = int(y1 * sy)
            x2 = int(x2 * sx)
            y2 = int(y2 * sy)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cl = yolo_class_map[int(cl)]
            cv2.putText(img, f"{cl} {sc:.2f}",
                        (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)
        cv2.imwrite(save_to, img)


class YoloV8(ProcessingCore):

    def __init__(self, config: dict | None = None):
        super().__init__()
        self.image_size = config["processing"]["image_size"][:2]
        self.score_th = config["processing"]["score_threshold"]
        self.iou_th = config["processing"]["iou_threshold"]

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size)
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)

    def postprocess(self, x: List):
        boxes = x[2].reshape(-1, 4)
        scores = x[0].reshape(-1)
        classes = x[1].reshape(-1)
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
