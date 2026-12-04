from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable

from benchmark.config import BenchmarkConfig
from benchmark.core import BenchmarkCore
from benchmark.progress import progress_iter


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python (cv2) is required for COCO image loading. "
            "Install with: pip install opencv-python"
        ) from exc
    return cv2


class DetectionCocoBenchmark(BenchmarkCore):
    """COCO bounding-box detection benchmark."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        stream_json: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(config, stream_json=stream_json, on_event=on_event)
        params = config.dataset.params if config.dataset is not None else {}

        images_dir = params.get("images_dir")
        if not isinstance(images_dir, str) or not images_dir.strip():
            raise ValueError(
                "dataset.params.images_dir must be a non-empty string for 'coco_detection'"
            )
        annotations = params.get("annotations")
        if not isinstance(annotations, str) or not annotations.strip():
            raise ValueError(
                "dataset.params.annotations must be a non-empty string for 'coco_detection'"
            )

        max_samples = params.get("max_samples")
        if max_samples is not None:
            if (
                isinstance(max_samples, bool)
                or not isinstance(max_samples, int)
                or max_samples <= 0
            ):
                raise ValueError(
                    f"dataset.params.max_samples must be a positive integer, got {max_samples!r}"
                )

        raw_class_map = params.get("class_id_map")
        class_id_map: dict[int, int] | None = None
        if raw_class_map is not None:
            if not isinstance(raw_class_map, dict):
                raise ValueError("dataset.params.class_id_map must be a mapping")
            class_id_map = {int(k): int(v) for k, v in raw_class_map.items()}

        self._images_dir = Path(images_dir.strip())
        self._annotations_path = Path(annotations.strip())
        self._max_samples: int | None = max_samples
        self._explicit_class_id_map: dict[int, int] | None = class_id_map

        self._coco_gt: Any = None
        self._coco_eval_cls: Any = None
        self._img_ids: list[int] = []
        self._cat_id_map: dict[int, int] = {}

    def _setup_task(self) -> None:
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise ImportError(
                "pycocotools is required for COCO detection evaluation. "
                "Install with: pip install pycocotools"
            ) from exc

        if not self._images_dir.is_dir():
            raise FileNotFoundError(
                f"COCO images_dir does not exist or is not a directory: {self._images_dir}"
            )
        if not self._annotations_path.is_file():
            raise FileNotFoundError(
                f"COCO annotations file does not exist: {self._annotations_path}"
            )

        self._coco_eval_cls = COCOeval
        self._coco_gt = COCO(str(self._annotations_path))

        img_ids = sorted(self._coco_gt.getImgIds())
        if self._max_samples is not None:
            img_ids = img_ids[: self._max_samples]
        self._img_ids = [int(img_id) for img_id in img_ids]

        if self._explicit_class_id_map is not None:
            self._cat_id_map = dict(self._explicit_class_id_map)
        else:
            self._cat_id_map = {
                idx: int(cat_id)
                for idx, cat_id in enumerate(sorted(self._coco_gt.getCatIds()))
            }

    def _get_sample_input(self) -> Any:
        if self._img_ids and self._coco_gt is not None:
            cv2 = _import_cv2()
            file_name = self._coco_gt.loadImgs(self._img_ids[0])[0]["file_name"]
            img_path = self._images_dir / file_name
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Failed to read COCO image: {img_path}")
            return img
        return super()._get_sample_input()

    def _evaluate_accuracy(self) -> dict[str, float]:
        assert self.model is not None
        assert self._coco_gt is not None
        assert self._coco_eval_cls is not None

        cv2 = _import_cv2()
        results: list[dict[str, Any]] = []
        total_imgs = len(self._img_ids)
        eval_start = time.perf_counter()
        last_emit = eval_start

        for idx, img_id in enumerate(
            progress_iter(
                self._img_ids,
                desc="COCO eval",
                unit="img",
                disable=not self.config.benchmark.show_progress,
            )
        ):
            file_name = self._coco_gt.loadImgs(img_id)[0]["file_name"]
            img_path = self._images_dir / file_name
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Failed to read COCO image: {img_path}")

            boxes, scores, class_ids = self.model.run(img)
            for box, score, cls_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = (
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                )
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                cls_int = int(cls_id)
                if cls_int not in self._cat_id_map:
                    raise ValueError(
                        f"Model emitted class_id {cls_int} not present in category map"
                    )
                cat_id = self._cat_id_map[cls_int]
                results.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(cat_id),
                        "bbox": [x1, y1, w, h],
                        "score": float(score),
                    }
                )
            if self._stream_json or self._on_event is not None:
                now = time.perf_counter()
                if (now - last_emit) >= self._event_interval_s or idx == total_imgs - 1:
                    elapsed = max(now - eval_start, 1e-9)
                    self._emit_progress(
                        stage="accuracy",
                        current=idx + 1,
                        total=total_imgs,
                        fps=(idx + 1) / elapsed,
                    )
                    last_emit = now

        if not results:
            return {
                "mAP_50_95": 0.0,
                "mAP_50": 0.0,
                "mAP_75": 0.0,
                "mAP_small": 0.0,
                "mAP_medium": 0.0,
                "mAP_large": 0.0,
                "AR_1": 0.0,
                "AR_10": 0.0,
                "AR_100": 0.0,
                "num_images": float(len(self._img_ids)),
                "num_predictions": 0.0,
            }

        coco_dt = self._coco_gt.loadRes(results)
        coco_eval = self._coco_eval_cls(self._coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.imgIds = list(self._img_ids)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        return {
            "mAP_50_95": float(stats[0]),
            "mAP_50": float(stats[1]),
            "mAP_75": float(stats[2]),
            "mAP_small": float(stats[3]),
            "mAP_medium": float(stats[4]),
            "mAP_large": float(stats[5]),
            "AR_1": float(stats[6]),
            "AR_10": float(stats[7]),
            "AR_100": float(stats[8]),
            "num_images": float(len(self._img_ids)),
            "num_predictions": float(len(results)),
        }
