import cv2
import numpy as np
import torch
from torchvision.ops import nms
from typing import List

from processing.processing_core import EmptyProcessing, ProcessingCore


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

        self.image_size = config["processing"]["image_size"][1:]  # (H, W)
        self.score_th = config["processing"]["score_threshold"]
        self.iou_th = config["processing"]["iou_threshold"]
        self.num_classes = 80  # fixed by (…,85)

        # MUST match training
        self.anchors = {
            8:  torch.tensor([[10,13], [16,30], [33,23]], dtype=torch.float32),
            16: torch.tensor([[30,61], [62,45], [59,119]], dtype=torch.float32),
            32: torch.tensor([[116,90], [156,198], [373,326]], dtype=torch.float32),
        }

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size)
        img = img.astype(np.float32) / 255.0
        if img.shape[-1] == 3:
            img = img.transpose(2, 0, 1)
        return np.expand_dims(img, axis=0)

    def _decode_head(self, out: torch.Tensor, stride: int):
        """
        out: (1, 3, H, W, 85)
        """
        out = torch.from_numpy(out)
        out = out[0]  # (3, H, W, 85)
        A, H, W, _ = out.shape
        anchors = self.anchors[stride].to(out.device)

        out = torch.sigmoid(out)

        # grid
        yv, xv = torch.meshgrid(
            torch.arange(H, device=out.device),
            torch.arange(W, device=out.device),
            indexing="ij"
        )

        xv = xv.unsqueeze(0)
        yv = yv.unsqueeze(0)

        # split predictions
        xy = out[..., 0:2]
        wh = out[..., 2:4]
        obj = out[..., 4]
        cls = out[..., 5:]

        # decode
        cx = (xy[..., 0] + xv) * stride
        cy = (xy[..., 1] + yv) * stride

        bw = anchors[:, 0].view(-1, 1, 1) * torch.exp(wh[..., 0])
        bh = anchors[:, 1].view(-1, 1, 1) * torch.exp(wh[..., 1])

        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2

        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        scores, classes = torch.max(cls, dim=-1)
        scores = scores * obj

        mask = scores > self.score_th

        return (
            boxes[mask],
            scores[mask],
            classes[mask]
        )

    def postprocess(self, outputs: List[torch.Tensor]):
        """
        outputs:
          [ (*),
            (*),
            (*) ]
        """

        if len(outputs) < 3:
            outputs = self.split_yolov7_heads(outputs[0])

        all_boxes = []
        all_scores = []
        all_classes = []

        for out, stride in zip(outputs, [8, 16, 32]):
            out = self.reshape_head(out, stride)
            b, s, c = self._decode_head(out, stride)
            all_boxes.append(b)
            all_scores.append(s)
            all_classes.append(c)

        if not all_boxes:
            return np.array([]), np.array([]), np.array([])

        boxes = torch.cat(all_boxes, dim=0)
        scores = torch.cat(all_scores, dim=0)
        classes = torch.cat(all_classes, dim=0)

        keep = nms(boxes, scores, self.iou_th)

        return (
            boxes[keep].cpu().numpy(),
            scores[keep].cpu().numpy(),
            classes[keep].cpu().numpy()
        )

    @staticmethod
    def reshape_head(flat, stride, num_classes=80):
        A = 3
        H = W = 640 // stride
        C = num_classes
        expected = A * H * W * (5 + C)

        return flat.reshape(1, 85, 3, H, W).transpose(0, 2, 3, 4, 1)

    def draw(self, img, boxes, scores, classes, color=(0,255,0), save_to: str = "torm.png"):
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

    @staticmethod
    def split_yolov7_heads(flat_output):
        """
        flat_output: np.ndarray with shape (2142000,)
        returns: list of 3 tensors with shapes
                [(1, 3, 80, 80, 85),
                (1, 3, 40, 40, 85),
                (1, 3, 20, 20, 85)]
        """
        assert flat_output.ndim == 1
        assert flat_output.size == 2142000

        shapes = [
            (1, 3, 80, 80, 85),
            (1, 3, 40, 40, 85),
            (1, 3, 20, 20, 85),
        ]

        outputs = []
        offset = 0

        for shape in shapes:
            size = np.prod(shape)
            head = flat_output[offset:offset + size]
            outputs.append(head.reshape(shape))
            offset += size

        return outputs
        

class YoloV7_ONNX(ProcessingCore):

    def __init__(self, config: dict):
        super().__init__()

        self.image_size = config["processing"]["image_size"][1:]  # (H, W)
        self.score_th = config["processing"]["score_threshold"]
        self.iou_th = config["processing"]["iou_threshold"]
        self.num_classes = 80  # fixed by (…,85)

        # MUST match training
        self.anchors = {
            8:  torch.tensor([[10,13], [16,30], [33,23]], dtype=torch.float32),
            16: torch.tensor([[30,61], [62,45], [59,119]], dtype=torch.float32),
            32: torch.tensor([[116,90], [156,198], [373,326]], dtype=torch.float32),
        }

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size)
        img = img.astype(np.float32) / 255.0
        if img.shape[-1] == 3:
            img = img.transpose(2, 0, 1)
        return np.expand_dims(img, axis=0)

    def _decode_head(self, out: torch.Tensor, stride: int):
        """
        out: (1, 3, H, W, 85)
        """

        out = torch.from_numpy(out)
        out = out[0]  # (3, H, W, 85)
        A, H, W, _ = out.shape
        anchors = self.anchors[stride].to(out.device)

        out = torch.sigmoid(out)

        # grid
        yv, xv = torch.meshgrid(
            torch.arange(H, device=out.device),
            torch.arange(W, device=out.device),
            indexing="ij"
        )

        xv = xv.unsqueeze(0)
        yv = yv.unsqueeze(0)

        # split predictions
        xy = out[..., 0:2]
        wh = out[..., 2:4]
        obj = out[..., 4]
        cls = out[..., 5:]

        # decode
        cx = (xy[..., 0] + xv) * stride
        cy = (xy[..., 1] + yv) * stride

        bw = anchors[:, 0].view(-1, 1, 1) * torch.exp(wh[..., 0])
        bh = anchors[:, 1].view(-1, 1, 1) * torch.exp(wh[..., 1])

        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2

        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        scores, classes = torch.max(cls, dim=-1)
        scores = scores * obj

        mask = scores > self.score_th

        return (
            boxes[mask],
            scores[mask],
            classes[mask]
        )

    def postprocess(self, outputs: List[torch.Tensor]):
        """
        outputs:
          [ (1,3,80,80,85),
            (1,3,40,40,85),
            (1,3,20,20,85) ]
        """

        all_boxes = []
        all_scores = []
        all_classes = []

        # outputs = self.split_yolov7_flat(outputs[0])
        for out, stride in zip(outputs, [8, 16, 32]):
            # out = self.reshape_head(out, stride)
            b, s, c = self._decode_head(out, stride)
            all_boxes.append(b)
            all_scores.append(s)
            all_classes.append(c)

        if not all_boxes:
            return np.array([]), np.array([]), np.array([])

        boxes = torch.cat(all_boxes, dim=0)
        scores = torch.cat(all_scores, dim=0)
        classes = torch.cat(all_classes, dim=0)

        keep = nms(boxes, scores, self.iou_th)

        return (
            boxes[keep].cpu().numpy(),
            scores[keep].cpu().numpy(),
            classes[keep].cpu().numpy()
        )

    def draw(self, img, boxes, scores, classes, color=(0,255,0), save_to: str = "torm.png"):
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

    @staticmethod
    def split_yolov7_heads(flat_output):
        """
        flat_output: np.ndarray with shape (2142000,)
        returns: list of 3 tensors with shapes
                [(1, 3, 80, 80, 85),
                (1, 3, 40, 40, 85),
                (1, 3, 20, 20, 85)]
        """
        assert flat_output.ndim == 1
        assert flat_output.size == 2142000

        shapes = [
            (1, 3, 80, 80, 85),
            (1, 3, 40, 40, 85),
            (1, 3, 20, 20, 85),
        ]

        outputs = []
        offset = 0

        for shape in shapes:
            size = np.prod(shape)
            head = flat_output[offset:offset + size]
            outputs.append(head.reshape(shape))
            offset += size

        return outputs

    @staticmethod
    def reshape_head(flat, stride, num_classes=80):
        A = 3
        H = W = 640 // stride
        C = num_classes
        expected = A * H * W * (5 + C)

        return flat.reshape(1, 85, 3, H, W).transpose(0, 2, 3, 4, 1)

    @staticmethod
    def split_yolov7_flat(output):
        assert output.ndim == 1
        assert output.size == 2142000

        sizes = [
            3 * 80 * 80 * 85,
            3 * 40 * 40 * 85,
            3 * 20 * 20 * 85,
        ]

        outputs = []
        offset = 0
        for size in sizes:
            outputs.append(output[offset:offset + size])
            offset += size

        return outputs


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

        boxes_k   = np.asarray(boxes[keep]).reshape(-1, 4)
        scores_k  = np.asarray(scores[keep]).reshape(-1)
        classes_k = np.asarray(classes[keep]).reshape(-1)

        return boxes_k, scores_k, classes_k

    def draw(self, img, boxes, scores, classes, color=(0,255,0), save_to: str = "torm.png"):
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
        img = cv2.resize(img, (180, 180))
        cv2.imwrite(save_to, img)


class YoloV8Pose(EmptyProcessing):
    """Decode the single-class YOLOv8 pose export with two XY keypoints."""

    OUTPUT_SHAPE = (1, 9, 8400)

    def __init__(self, config: dict):
        super().__init__(config)
        processing = config["processing"]
        self.score_th = processing["score_threshold"]
        self.iou_th = processing["iou_threshold"]

    def postprocess(
        self, outputs: List[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return XYXY boxes, scores, class IDs and keypoints in input pixels."""
        if len(outputs) != 1:
            raise ValueError("YOLOv8 pose requires one output tensor")
        output = np.asarray(outputs[0], dtype=np.float32)
        _, channels, anchors = self.OUTPUT_SHAPE
        if output.shape not in (self.OUTPUT_SHAPE, (channels * anchors,)):
            raise ValueError(f"Unexpected YOLOv8 pose output shape: {output.shape}")

        predictions = output.reshape(channels, anchors).T
        selected = predictions[predictions[:, 4] >= self.score_th]
        center = selected[:, :2]
        half_size = selected[:, 2:4] * 0.5
        boxes = np.column_stack((center - half_size, center + half_size))
        scores = selected[:, 4].copy()
        keypoints = selected[:, 5:].reshape(-1, 2, 2)

        if scores.size:
            keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), self.iou_th).numpy()
            boxes, scores, keypoints = boxes[keep], scores[keep], keypoints[keep]

        classes = np.zeros(scores.size, dtype=np.int64)
        return boxes, scores, classes, keypoints
