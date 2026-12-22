from __future__ import annotations

from typing import Any, List, Sequence

import cv2
import numpy as np

from processing.processing_core import (
    EmptyProcessing,
    ProcessingCore,
    extract_hw_from_input_details,
    infer_input_is_uint8,
)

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
    79: "toothbrush",
}

_DEFAULT_YOLOV7_ANCHORS: dict[int, list[list[float]]] = {
    8: [[12.0, 16.0], [19.0, 36.0], [40.0, 28.0]],
    16: [[36.0, 75.0], [76.0, 55.0], [72.0, 146.0]],
    32: [[142.0, 110.0], [192.0, 243.0], [459.0, 401.0]],
}

_PPU_TYPE0_RECORD_BYTES = 32
_VALID_PPU_MODES = ("auto", "type0", "off")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray | None,
    iou_threshold: float,
) -> np.ndarray:
    """Pure-NumPy greedy NMS (class-aware when class_ids is provided)."""
    if scores.size == 0:
        return np.empty((0,), dtype=np.int64)

    boxes_f = np.asarray(boxes, dtype=np.float32)
    scores_f = np.asarray(scores, dtype=np.float32)

    if class_ids is not None:
        max_wh = max(float(np.max(boxes_f) - np.min(boxes_f)) + 1.0, 4096.0)
        offsets = np.asarray(class_ids, dtype=np.float32)[:, None] * max_wh
        boxes_f = boxes_f + offsets

    x1 = boxes_f[:, 0]
    y1 = boxes_f[:, 1]
    x2 = boxes_f[:, 2]
    y2 = boxes_f[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores_f.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def _parse_image_size(raw: Any) -> tuple[int, int]:
    if raw is None:
        return (640, 640)
    if not isinstance(raw, (list, tuple)) or len(raw) not in (2, 3):
        raise ValueError(
            f"Invalid image_size {raw!r}: expected [H, W] or [C, H, W]"
        )
    return (int(raw[-2]), int(raw[-1]))


def _letterbox_rgb(
    x: np.ndarray,
    image_size: tuple[int, int],
    *,
    letterbox: bool,
    pad_value: int,
) -> tuple[np.ndarray, tuple[int, int, float, float, float | None]]:
    """Convert BGR image to resized/letterboxed RGB HWC uint8 and return `(img, meta)`."""
    orig_h, orig_w = x.shape[:2]
    target_h, target_w = image_size
    img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    if letterbox:
        scale = min(target_h / orig_h, target_w / orig_w)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        if (orig_w, orig_h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (target_w - new_w) / 2.0
        pad_h = (target_h - new_h) / 2.0
        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        img = cv2.copyMakeBorder(
            img,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(pad_value, pad_value, pad_value),
        )
        meta: tuple[int, int, float, float, float | None] = (
            orig_h,
            orig_w,
            scale,
            float(left),
            float(top),
        )
    else:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        meta = (
            orig_h,
            orig_w,
            target_w / orig_w,
            target_h / orig_h,
            None,
        )
    return img, meta


def _rescale_xyxy_boxes(
    boxes: np.ndarray,
    meta: tuple[int, int, float, float, float | None] | None,
) -> np.ndarray:
    """Invert letterbox/stretch scaling on `[x1, y1, x2, y2]` boxes and clip to image bounds."""
    if meta is None or boxes.size == 0:
        return boxes
    orig_h, orig_w, scale_or_sx, pad_x_or_sy, pad_y = meta
    out = boxes.copy()
    if pad_y is not None:
        out[:, [0, 2]] = (out[:, [0, 2]] - pad_x_or_sy) / scale_or_sx
        out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale_or_sx
    else:
        out[:, [0, 2]] /= scale_or_sx
        out[:, [1, 3]] /= pad_x_or_sy
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_h))
    return out


class YoloV7(ProcessingCore):
    """Vendor-agnostic pure-NumPy YOLOv7 pre/postprocessing."""

    output_layout: str | None = "NCHW"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        cfg = config or {}
        params = (
            cfg["processing"]
            if isinstance(cfg.get("processing"), dict)
            else cfg
        )

        self.image_size: tuple[int, int] = _parse_image_size(params.get("image_size"))
        self._explicit_image_size: bool = params.get("image_size") is not None
        self.score_threshold: float = float(params.get("score_threshold", 0.25))
        self.iou_threshold: float = float(params.get("iou_threshold", 0.45))
        self.num_classes: int = int(params.get("num_classes", 80))
        self.letterbox: bool = bool(params.get("letterbox", True))
        self.pad_value: int = int(params.get("pad_value", 114))
        self.input_normalized_in_model: bool = bool(
            params.get("input_normalized_in_model", False)
        )
        self._explicit_input_normalized: bool = "input_normalized_in_model" in params
        self.apply_sigmoid: bool = bool(params.get("apply_sigmoid", True))
        raw_single_decoded = params.get("single_output_decoded", None)
        self.single_output_decoded: bool | None = (
            None if raw_single_decoded is None else bool(raw_single_decoded)
        )
        raw_ppu_mode = str(params.get("ppu_mode", "auto")).strip().lower()
        if raw_ppu_mode not in _VALID_PPU_MODES:
            raise ValueError(
                f"Invalid ppu_mode {raw_ppu_mode!r}; expected one of {_VALID_PPU_MODES}"
            )
        self.ppu_mode: str = raw_ppu_mode

        raw_anchors = params.get("anchors") or _DEFAULT_YOLOV7_ANCHORS
        self.anchors: dict[int, np.ndarray] = {
            int(stride): np.asarray(pairs, dtype=np.float32)
            for stride, pairs in raw_anchors.items()
        }
        self._last_meta: tuple[int, int, float, float, float | None] | None = None

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        if not self._explicit_image_size:
            hw = extract_hw_from_input_details(input_details, target_input_layout)
            if hw is not None:
                self.image_size = hw
        if not self._explicit_input_normalized:
            is_u8 = infer_input_is_uint8(input_dtypes)
            if is_u8 is not None:
                self.input_normalized_in_model = is_u8

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img, self._last_meta = _letterbox_rgb(
            x,
            self.image_size,
            letterbox=self.letterbox,
            pad_value=self.pad_value,
        )
        if self.input_normalized_in_model:
            arr = img.astype(np.uint8, copy=False)
        else:
            arr = img.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return np.ascontiguousarray(arr[None, ...])

    def _normalize_head(self, head: Any) -> np.ndarray:
        arr = np.asarray(head, dtype=np.float32)
        A = 3
        C = 5 + self.num_classes

        if arr.ndim == 5:
            if arr.shape[0] == 1 and arr.shape[1] == A and arr.shape[4] == C:
                return arr[0]
            if arr.shape[0] == 1 and arr.shape[1] == C and arr.shape[2] == A:
                return np.transpose(arr[0], (1, 2, 3, 0))
        elif arr.ndim == 4:
            if arr.shape[0] == A and arr.shape[3] == C:
                return arr
            if arr.shape[0] == 1 and arr.shape[1] == A * C:
                _, _, h, w = arr.shape
                return arr[0].reshape(A, C, h, w).transpose(0, 2, 3, 1)
            if arr.shape[0] == 1 and arr.shape[3] == A * C:
                _, h, w, _ = arr.shape
                return arr[0].reshape(h, w, A, C).transpose(2, 0, 1, 3)
        elif arr.ndim == 3:
            if arr.shape[0] == A * C:
                _, h, w = arr.shape
                return arr.reshape(A, C, h, w).transpose(0, 2, 3, 1)
            if arr.shape[2] == A * C:
                h, w, _ = arr.shape
                return arr.reshape(h, w, A, C).transpose(2, 0, 1, 3)

        raise ValueError(
            f"Unsupported YOLOv7 head shape {arr.shape}; expected layout matching A={A}, C={C}"
        )

    def _decode_head(
        self, head: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        norm = self._normalize_head(head)
        _, H, W, _ = norm.shape
        target_h, _ = self.image_size
        if H <= 0 or target_h % H != 0:
            raise ValueError(
                f"Cannot infer stride for head height {H} with image_size {self.image_size}"
            )
        stride = target_h // H
        if stride not in self.anchors:
            raise ValueError(
                f"Inferred stride {stride} not found in configured anchors {sorted(self.anchors)}"
            )

        anchors = self.anchors[stride]
        probs = _sigmoid(norm) if self.apply_sigmoid else norm

        grid_y, grid_x = np.meshgrid(
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )

        xy = probs[..., 0:2]
        wh = probs[..., 2:4]
        obj = probs[..., 4]
        cls = probs[..., 5:]

        cx = (xy[..., 0] * 2.0 - 0.5 + grid_x[None, ...]) * stride
        cy = (xy[..., 1] * 2.0 - 0.5 + grid_y[None, ...]) * stride
        bw = (wh[..., 0] * 2.0) ** 2 * anchors[:, 0, None, None]
        bh = (wh[..., 1] * 2.0) ** 2 * anchors[:, 1, None, None]

        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5

        boxes = np.stack((x1, y1, x2, y2), axis=-1)
        class_ids = np.argmax(cls, axis=-1)
        scores = obj * np.max(cls, axis=-1)

        mask = scores >= self.score_threshold
        if not np.any(mask):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        return (
            boxes[mask].astype(np.float32, copy=False),
            scores[mask].astype(np.float32, copy=False),
            class_ids[mask].astype(np.int64, copy=False),
        )

    def _rescale_boxes(self, boxes: np.ndarray) -> np.ndarray:
        return _rescale_xyxy_boxes(boxes, self._last_meta)

    def _raw_head_shapes(self) -> list[tuple[int, int, int, int, int]]:
        target_h, target_w = self.image_size
        c_dim = 5 + self.num_classes
        shapes: list[tuple[int, int, int, int, int]] = []
        for stride in sorted(self.anchors.keys()):
            if stride <= 0 or target_h % stride != 0 or target_w % stride != 0:
                raise ValueError(
                    f"Image size {self.image_size} is not divisible by anchor stride {stride}"
                )
            a_dim = int(len(self.anchors[stride]))
            shapes.append((1, a_dim, target_h // stride, target_w // stride, c_dim))
        return shapes

    def _split_raw_heads(self, tensor: np.ndarray) -> list[np.ndarray]:
        arr = np.asarray(tensor, dtype=np.float32)
        flat = arr.reshape(-1)
        shapes = self._raw_head_shapes()
        expected_size = sum(int(np.prod(s)) for s in shapes)
        if flat.size != expected_size:
            raise ValueError(
                f"Cannot split raw YOLO output of size {flat.size}; "
                f"expected {expected_size} elements for shapes {shapes}"
            )
        outputs: list[np.ndarray] = []
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            outputs.append(flat[offset : offset + size].reshape(shape))
            offset += size
        return outputs

    def _is_ppu_type0_output(self, output: np.ndarray) -> bool:
        """Return True when `output` unambiguously matches DEEPX PPU type-0 layout."""
        arr = np.asarray(output)
        if arr.dtype != np.uint8 or arr.size == 0:
            return False

        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == _PPU_TYPE0_RECORD_BYTES:
            matches_shape = arr.shape[1] > 0
        elif arr.ndim == 2 and arr.shape[1] == _PPU_TYPE0_RECORD_BYTES:
            matches_shape = arr.shape[0] > 0
        elif arr.ndim == 1 and arr.shape[0] % _PPU_TYPE0_RECORD_BYTES == 0:
            matches_shape = True
        else:
            matches_shape = False

        if not matches_shape:
            return False

        # Never misclassify dense `(N, 5+C)` or `(1, N, 5+C)` outputs when C==27.
        c_dim = 5 + self.num_classes
        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == c_dim:
            return False
        if arr.ndim == 2 and arr.shape[1] == c_dim and arr.shape[0] != 1:
            return False

        # Never misclassify a dense raw 3-head tensor that happens to be divisible by 32.
        try:
            expected_raw_size = sum(int(np.prod(s)) for s in self._raw_head_shapes())
        except ValueError:
            expected_raw_size = -1
        if arr.size == expected_raw_size:
            return False

        return True

    def _decode_ppu_output(
        self, output: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode DEEPX PPU type-0 (32-byte DeviceBoundingBox_t) records."""
        empty = (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
        arr = np.asarray(output)
        if arr.size == 0:
            return empty

        if arr.dtype == np.uint8:
            if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == _PPU_TYPE0_RECORD_BYTES:
                records = arr[0]
            elif arr.ndim == 2 and arr.shape[1] == _PPU_TYPE0_RECORD_BYTES:
                records = arr
            elif arr.ndim == 1 and arr.shape[0] % _PPU_TYPE0_RECORD_BYTES == 0:
                records = arr.reshape(-1, _PPU_TYPE0_RECORD_BYTES)
            else:
                raise ValueError(
                    f"Unsupported PPU type-0 uint8 output shape {arr.shape}; "
                    f"expected (1, N, 32), (N, 32), or (N*32,)"
                )
        else:
            if arr.nbytes % _PPU_TYPE0_RECORD_BYTES != 0:
                raise ValueError(
                    f"Unsupported PPU type-0 output shape {arr.shape} dtype={arr.dtype}; "
                    f"byte size {arr.nbytes} is not divisible by {_PPU_TYPE0_RECORD_BYTES}"
                )
            records = np.ascontiguousarray(arr).view(np.uint8).reshape(-1, _PPU_TYPE0_RECORD_BYTES)

        num_records = records.shape[0]
        if num_records == 0:
            return empty

        # DeviceBoundingBox_t (32 bytes):
        #   [0:16]  float32 x, y, w, h (already sigmoid-activated)
        #   [16:20] uint8   grid_y, grid_x, box_idx, layer_idx
        #   [20:24] float32 score
        #   [24:28] uint32  label (class_id)
        #   [28:32] padding
        scores = np.ascontiguousarray(records[:, 20:24]).view(np.float32).reshape(num_records)
        meta = records[:, 16:20]
        layer_idx = meta[:, 3]

        sorted_strides = sorted(self.anchors.keys())
        num_layers = len(sorted_strides)
        valid = (
            np.isfinite(scores)
            & (scores > 0.0)
            & (scores >= self.score_threshold)
            & (layer_idx < num_layers)
        )
        if not np.any(valid):
            return empty

        records_v = records[valid]
        scores_v = scores[valid]
        meta_v = meta[valid]
        grid_y = meta_v[:, 0].astype(np.float32)
        grid_x = meta_v[:, 1].astype(np.float32)
        box_idx = meta_v[:, 2].astype(np.int64)
        layer_v = meta_v[:, 3].astype(np.int64)

        # Guard box_idx bounds against each layer's anchor table.
        anchor_counts = np.asarray(
            [int(len(self.anchors[s])) for s in sorted_strides], dtype=np.int64
        )
        valid_anchor = (box_idx >= 0) & (box_idx < anchor_counts[layer_v])
        if not np.all(valid_anchor):
            if not np.any(valid_anchor):
                return empty
            records_v = records_v[valid_anchor]
            scores_v = scores_v[valid_anchor]
            grid_y = grid_y[valid_anchor]
            grid_x = grid_x[valid_anchor]
            box_idx = box_idx[valid_anchor]
            layer_v = layer_v[valid_anchor]

        xywh = np.ascontiguousarray(records_v[:, 0:16]).view(np.float32).reshape(-1, 4)
        finite_xywh = np.all(np.isfinite(xywh), axis=1)
        if not np.all(finite_xywh):
            if not np.any(finite_xywh):
                return empty
            records_v = records_v[finite_xywh]
            scores_v = scores_v[finite_xywh]
            grid_y = grid_y[finite_xywh]
            grid_x = grid_x[finite_xywh]
            box_idx = box_idx[finite_xywh]
            layer_v = layer_v[finite_xywh]
            xywh = xywh[finite_xywh]

        class_ids = np.ascontiguousarray(records_v[:, 24:28]).view(np.uint32).reshape(-1).astype(np.int64)

        strides_arr = np.asarray(sorted_strides, dtype=np.float32)
        max_anchors = int(np.max(anchor_counts))
        anchor_table = np.zeros((num_layers, max_anchors, 2), dtype=np.float32)
        for li, stride in enumerate(sorted_strides):
            a = self.anchors[stride]
            anchor_table[li, : len(a), :] = a

        stride_v = strides_arr[layer_v]
        anchor_wh = anchor_table[layer_v, box_idx]

        cx = (xywh[:, 0] * 2.0 - 0.5 + grid_x) * stride_v
        cy = (xywh[:, 1] * 2.0 - 0.5 + grid_y) * stride_v
        bw = (xywh[:, 2] * 2.0) ** 2 * anchor_wh[:, 0]
        bh = (xywh[:, 3] * 2.0) ** 2 * anchor_wh[:, 1]

        boxes = np.stack(
            (cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5),
            axis=-1,
        ).astype(np.float32, copy=False)
        return (
            boxes,
            scores_v.astype(np.float32, copy=False),
            class_ids,
        )

    def _is_single_output_decoded(self, output: np.ndarray) -> bool:
        if self.single_output_decoded is not None:
            return self.single_output_decoded
        arr = np.asarray(output)
        c_dim = 5 + self.num_classes
        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == c_dim:
            return True
        if arr.ndim == 2 and arr.shape[1] == c_dim and arr.shape[0] != 1:
            return True
        return False

    def _decode_single_output(
        self, output: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(output, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        c_dim = 5 + self.num_classes
        if arr.ndim != 2 or arr.shape[1] != c_dim:
            raise ValueError(
                f"Unsupported single-output YOLO shape {np.asarray(output).shape}; "
                f"expected (N, {c_dim}) or (1, N, {c_dim})"
            )
        if arr.shape[0] == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        xywh = arr[:, 0:4]
        obj = arr[:, 4]
        cls = arr[:, 5:]
        class_ids = np.argmax(cls, axis=-1)
        scores = obj * np.max(cls, axis=-1)

        mask = scores >= self.score_threshold
        if not np.any(mask):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        xywh = xywh[mask]
        cx = xywh[:, 0]
        cy = xywh[:, 1]
        half_w = xywh[:, 2] * 0.5
        half_h = xywh[:, 3] * 0.5
        boxes = np.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), axis=-1)
        return (
            boxes.astype(np.float32, copy=False),
            scores[mask].astype(np.float32, copy=False),
            class_ids[mask].astype(np.int64, copy=False),
        )

    def _decode_heads_list(
        self, heads: Sequence[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_classes: list[np.ndarray] = []

        for head in heads:
            b, s, c = self._decode_head(head)
            if s.size > 0:
                all_boxes.append(b)
                all_scores.append(s)
                all_classes.append(c)

        if not all_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        return (
            np.concatenate(all_boxes, axis=0),
            np.concatenate(all_scores, axis=0),
            np.concatenate(all_classes, axis=0),
        )

    def postprocess(
        self, outputs: Sequence[np.ndarray] | dict[str, np.ndarray] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(outputs, dict):
            head_list = list(outputs.values())
        elif isinstance(outputs, np.ndarray):
            head_list = [outputs]
        else:
            head_list = list(outputs)

        if len(head_list) == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        if len(head_list) == 1:
            single = head_list[0]
            if self.ppu_mode == "type0" or (
                self.ppu_mode == "auto" and self._is_ppu_type0_output(single)
            ):
                boxes, scores, class_ids = self._decode_ppu_output(single)
            elif self._is_single_output_decoded(single):
                boxes, scores, class_ids = self._decode_single_output(single)
            else:
                raw_heads = self._split_raw_heads(single)
                boxes, scores, class_ids = self._decode_heads_list(raw_heads)
        else:
            boxes, scores, class_ids = self._decode_heads_list(head_list)

        if scores.size == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        keep = _nms_boxes(boxes, scores, class_ids, self.iou_threshold)
        boxes = self._rescale_boxes(boxes[keep]).astype(np.float32, copy=False)
        scores = scores[keep].astype(np.float32, copy=False)
        class_ids = class_ids[keep].astype(np.int64, copy=False)
        return boxes, scores, class_ids

    def draw(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        color: tuple[int, int, int] = (0, 255, 0),
        save_to: str = "torm.png",
    ) -> None:
        for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, classes):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = yolo_class_map.get(int(cl), str(int(cl)))
            cv2.putText(
                img,
                f"{label} {sc:.2f}",
                (int(x1), max(0, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
        cv2.imwrite(save_to, img)

    @staticmethod
    def split_yolov7_heads(flat_output: np.ndarray) -> list[np.ndarray]:
        """Split concatenated 1D YOLOv7 output into 3 head tensors."""
        shapes = [
            (1, 3, 80, 80, 85),
            (1, 3, 40, 40, 85),
            (1, 3, 20, 20, 85),
        ]
        outputs: list[np.ndarray] = []
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            outputs.append(flat_output[offset : offset + size].reshape(shape))
            offset += size
        return outputs


YoloV7_ONNX = YoloV7


class YoloV7PPU(YoloV7):
    """YOLOv7 processor defaulting to DEEPX PPU type-0 candidate decoding."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        if isinstance(cfg.get("processing"), dict):
            proc_cfg = dict(cfg["processing"])
            proc_cfg.setdefault("ppu_mode", "type0")
            cfg["processing"] = proc_cfg
        else:
            cfg.setdefault("ppu_mode", "type0")
        super().__init__(cfg)


class YoloV8(ProcessingCore):

    output_layout: str | None = "NHWC"

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        cfg = config or {}
        params = (
            cfg["processing"]
            if isinstance(cfg.get("processing"), dict)
            else cfg
        )
        self.image_size: tuple[int, int] = _parse_image_size(params.get("image_size"))
        self._explicit_image_size: bool = params.get("image_size") is not None
        self.score_th: float = float(
            params.get("score_threshold", params.get("conf_thres", 0.25))
        )
        self.iou_th: float = float(
            params.get("iou_threshold", params.get("iou_thres", 0.45))
        )
        self.input_normalized_in_model: bool = bool(
            params.get("input_normalized_in_model", False)
        )
        self._explicit_input_normalized: bool = "input_normalized_in_model" in params
        self.apply_sigmoid: bool = bool(params.get("apply_sigmoid", True))
        raw_single_decoded = params.get("single_output_decoded", None)
        self.single_output_decoded: bool | None = (
            None if raw_single_decoded is None else bool(raw_single_decoded)
        )
        raw_ppu_mode = str(params.get("ppu_mode", "auto")).strip().lower()
        if raw_ppu_mode not in _VALID_PPU_MODES:
            raise ValueError(
                f"Invalid ppu_mode {raw_ppu_mode!r}; expected one of {_VALID_PPU_MODES}"
            )
        self.ppu_mode: str = raw_ppu_mode

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        if not self._explicit_image_size:
            hw = extract_hw_from_input_details(input_details, target_input_layout)
            if hw is not None:
                self.image_size = hw
        if not self._explicit_input_normalized:
            is_u8 = infer_input_is_uint8(input_dtypes)
            if is_u8 is not None:
                self.input_normalized_in_model = is_u8

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
        if self.input_normalized_in_model:
            arr = img.astype(np.uint8, copy=False)
        else:
            arr = img.astype(np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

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

        keep = _nms_boxes(boxes, scores, classes, self.iou_th)

        boxes_k = np.asarray(boxes[keep]).reshape(-1, 4)
        scores_k = np.asarray(scores[keep]).reshape(-1)
        classes_k = np.asarray(classes[keep]).reshape(-1)

        return boxes_k, scores_k, classes_k

    def draw(self, img, boxes, scores, classes, color=(0, 255, 0), save_to: str = "torm.png"):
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

    output_layout: str | None = None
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
            keep = _nms_boxes(boxes, scores, None, self.iou_th)
            boxes, scores, keypoints = boxes[keep], scores[keep], keypoints[keep]

        classes = np.zeros(scores.size, dtype=np.int64)
        return boxes, scores, classes, keypoints


class HailoNms(ProcessingCore):
    """Pre/post-processing for Hailo `.hef` models with on-chip `HAILO NMS BY CLASS`."""

    output_layout: str | None = "NCHW"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        cfg = config or {}
        params = (
            cfg["processing"]
            if isinstance(cfg.get("processing"), dict)
            else cfg
        )

        self.image_size: tuple[int, int] = _parse_image_size(params.get("image_size"))
        self._explicit_image_size: bool = params.get("image_size") is not None
        self.score_threshold: float = float(params.get("score_threshold", 0.2))
        self.num_classes: int = int(params.get("num_classes", 80))
        self.letterbox: bool = bool(params.get("letterbox", True))
        self.pad_value: int = int(params.get("pad_value", 114))
        self.input_normalized_in_model: bool = bool(
            params.get("input_normalized_in_model", True)
        )
        self._explicit_input_normalized: bool = "input_normalized_in_model" in params
        self._last_meta: tuple[int, int, float, float, float | None] | None = None

    def configure_io(
        self,
        input_details: dict[str, Any],
        output_details: dict[str, Any],
        input_dtypes: dict[str, Any] | None = None,
        target_input_layout: str | None = None,
    ) -> None:
        if not self._explicit_image_size:
            hw = extract_hw_from_input_details(input_details, target_input_layout)
            if hw is not None:
                self.image_size = hw
        if not self._explicit_input_normalized:
            is_u8 = infer_input_is_uint8(input_dtypes)
            if is_u8 is not None:
                self.input_normalized_in_model = is_u8

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        img, self._last_meta = _letterbox_rgb(
            x,
            self.image_size,
            letterbox=self.letterbox,
            pad_value=self.pad_value,
        )
        if self.input_normalized_in_model:
            arr = img.astype(np.uint8, copy=False)
        else:
            arr = img.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return np.ascontiguousarray(arr[None, ...])

    def _unpack_packed_1d(self, flat: np.ndarray) -> list[np.ndarray]:
        """Unpack HailoRT 1D `HAILO_NMS_BY_CLASS` buffer `[count_0, y1, x1, y2, x2, score, ...]`."""
        per_class: list[np.ndarray] = []
        idx = 0
        total_len = int(flat.shape[0])
        for _class_id in range(self.num_classes):
            if idx >= total_len:
                break
            count = int(round(float(flat[idx])))
            idx += 1
            if count < 0 or idx + count * 5 > total_len:
                break
            if count == 0:
                per_class.append(np.empty((0, 5), dtype=np.float32))
            else:
                det = flat[idx : idx + count * 5].reshape(count, 5)
                per_class.append(det)
                idx += count * 5
        return per_class

    def _unpack_class_detections(self, outputs: Any) -> list[np.ndarray]:
        """Normalize Hailo `HAILO NMS BY CLASS` outputs into a per-class list of `(K, 5)` arrays."""
        if isinstance(outputs, dict):
            if len(outputs) == 1:
                outputs = next(iter(outputs.values()))
            else:
                raise ValueError(
                    f"Expected single NMS output tensor, got dict with keys {list(outputs.keys())}"
                )

        if isinstance(outputs, (list, tuple)):
            if len(outputs) == 0:
                return []
            if len(outputs) == 1:
                inner = outputs[0]
                if isinstance(inner, (list, tuple)) or (
                    isinstance(inner, np.ndarray) and inner.ndim >= 1
                ):
                    outputs = inner

        if isinstance(outputs, np.ndarray):
            arr = np.asarray(outputs, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim == 1:
                return self._unpack_packed_1d(arr)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 3:
                raise ValueError(
                    f"Unsupported dense Hailo NMS output shape {outputs.shape}"
                )
            if arr.shape[1] == 5 and arr.shape[2] != 5:
                arr = np.transpose(arr, (0, 2, 1))
            elif arr.shape[2] != 5:
                raise ValueError(
                    f"Unsupported dense Hailo NMS output shape {outputs.shape}; "
                    "expected (C, 5, max_boxes) or (C, max_boxes, 5)"
                )
            return [arr[c] for c in range(arr.shape[0])]

        if isinstance(outputs, (list, tuple)):
            per_class: list[np.ndarray] = []
            for item in outputs:
                cls_arr = np.asarray(item, dtype=np.float32)
                if cls_arr.size == 0:
                    per_class.append(np.empty((0, 5), dtype=np.float32))
                else:
                    per_class.append(cls_arr.reshape(-1, 5))
            return per_class

        raise TypeError(
            f"Unsupported Hailo NMS output type: {type(outputs).__name__}"
        )

    def postprocess(
        self, outputs: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        per_class = self._unpack_class_detections(outputs)
        target_h, target_w = self.image_size

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_classes: list[np.ndarray] = []

        for cls_id, dets in enumerate(per_class):
            if dets.size == 0:
                continue
            scores = dets[:, 4]
            mask = scores >= self.score_threshold
            if not np.any(mask):
                continue

            selected = dets[mask]
            # Hailo NMS columns: [y_min, x_min, y_max, x_max, score] normalized in [0, 1]
            xyxy = np.stack(
                (
                    selected[:, 1] * float(target_w),
                    selected[:, 0] * float(target_h),
                    selected[:, 3] * float(target_w),
                    selected[:, 2] * float(target_h),
                ),
                axis=-1,
            ).astype(np.float32, copy=False)

            all_boxes.append(xyxy)
            all_scores.append(selected[:, 4].astype(np.float32, copy=False))
            all_classes.append(
                np.full(selected.shape[0], cls_id, dtype=np.int64)
            )

        if not all_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        boxes = _rescale_xyxy_boxes(
            np.concatenate(all_boxes, axis=0),
            self._last_meta,
        )
        scores = np.concatenate(all_scores, axis=0).astype(np.float32, copy=False)
        class_ids = np.concatenate(all_classes, axis=0).astype(np.int64, copy=False)
        return boxes, scores, class_ids
