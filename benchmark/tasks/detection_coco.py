from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import numpy as np

from benchmark.config import BenchmarkConfig
from benchmark.core import BenchmarkCore
from benchmark.progress import progress_iter
from benchmark.tasks.failure_analysis import (
    analyze_image_detections,
    select_top_k_failures,
)

logger = logging.getLogger(__name__)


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

        self._save_failures: bool = bool(params.get("save_failures", True))
        raw_max_fail = params.get("max_failure_samples", 20)
        self._max_failure_samples: int = max(0, int(raw_max_fail))
        self._failure_score_threshold: float = float(
            params.get("failure_score_threshold", 0.20)
        )

        self._coco_gt: Any = None
        self._coco_eval_cls: Any = None
        self._img_ids: list[int] = []
        self._cat_id_map: dict[int, int] = {}
        self._cat_id_to_name: dict[int, str] = {}
        self._last_failure_analyses: list[dict[str, Any]] = []
        self._last_failure_summary: dict[str, int] | None = None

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
        if not self._img_ids:
            raise ValueError(
                f"Loaded 0 images from COCO annotations '{self._annotations_path}' "
                f"(images_dir='{self._images_dir}')"
            )
        logger.info(
            "Loaded %d images from %s (annotations=%s)",
            len(self._img_ids),
            self._images_dir,
            self._annotations_path,
        )

        if self._explicit_class_id_map is not None:
            self._cat_id_map = dict(self._explicit_class_id_map)
        else:
            self._cat_id_map = {
                idx: int(cat_id)
                for idx, cat_id in enumerate(sorted(self._coco_gt.getCatIds()))
            }

        cat_ids = sorted(self._coco_gt.getCatIds())
        if hasattr(self._coco_gt, "loadCats"):
            cats = self._coco_gt.loadCats(cat_ids)
        else:
            cats = [
                self._coco_gt.cats[cid]
                for cid in cat_ids
                if hasattr(self._coco_gt, "cats") and cid in self._coco_gt.cats
            ]
        self._cat_id_to_name = {
            int(c["id"]): str(c.get("name", c["id"])) for c in cats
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

        self._last_failure_analyses = []
        summary_totals = {
            "evaluated_images": 0,
            "total_tp": 0,
            "total_cls": 0,
            "total_loc": 0,
            "total_fn": 0,
            "total_fp": 0,
        }
        gt_anns_by_img: dict[int, list[dict[str, Any]]] = {}
        if self._save_failures:
            raw_anns: list[dict[str, Any]] = []
            if hasattr(self._coco_gt, "getAnnIds") and hasattr(self._coco_gt, "loadAnns"):
                ann_ids = self._coco_gt.getAnnIds(imgIds=self._img_ids)
                raw_anns = self._coco_gt.loadAnns(ann_ids)
            elif hasattr(self._coco_gt, "anns"):
                anns_obj = self._coco_gt.anns
                if isinstance(anns_obj, dict):
                    raw_anns = list(anns_obj.values())
                elif isinstance(anns_obj, list):
                    raw_anns = list(anns_obj)
            for ann in raw_anns:
                if ann.get("iscrowd", 0):
                    continue
                aid = int(ann["image_id"])
                gt_anns_by_img.setdefault(aid, []).append(ann)

        for idx, img_id in enumerate(
            progress_iter(
                self._img_ids,
                desc="COCO eval",
                unit="img",
                disable=not self.config.benchmark.show_progress,
            )
        ):
            img_info = self._coco_gt.loadImgs(img_id)[0]
            file_name = img_info["file_name"]
            img_path = self._images_dir / file_name
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Failed to read COCO image: {img_path}")

            boxes, scores, class_ids = self.model.run(img)
            mapped_pred_cats: list[int] = []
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
                mapped_pred_cats.append(cat_id)
                results.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(cat_id),
                        "bbox": [x1, y1, w, h],
                        "score": float(score),
                    }
                )

            if self._save_failures:
                img_anns = gt_anns_by_img.get(int(img_id), [])
                if img_anns:
                    gt_boxes = np.asarray(
                        [
                            [
                                float(a["bbox"][0]),
                                float(a["bbox"][1]),
                                float(a["bbox"][0]) + float(a["bbox"][2]),
                                float(a["bbox"][1]) + float(a["bbox"][3]),
                            ]
                            for a in img_anns
                        ],
                        dtype=np.float32,
                    )
                    gt_classes = np.asarray(
                        [int(a["category_id"]) for a in img_anns],
                        dtype=np.int64,
                    )
                else:
                    gt_boxes = np.empty((0, 4), dtype=np.float32)
                    gt_classes = np.empty((0,), dtype=np.int64)

                pred_boxes_arr = (
                    np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
                    if len(mapped_pred_cats) > 0
                    else np.empty((0, 4), dtype=np.float32)
                )
                pred_scores_arr = (
                    np.asarray(scores, dtype=np.float32).reshape(-1)
                    if len(mapped_pred_cats) > 0
                    else np.empty((0,), dtype=np.float32)
                )
                pred_cats_arr = (
                    np.asarray(mapped_pred_cats, dtype=np.int64).reshape(-1)
                    if len(mapped_pred_cats) > 0
                    else np.empty((0,), dtype=np.int64)
                )

                analysis = analyze_image_detections(
                    gt_boxes=gt_boxes,
                    gt_classes=gt_classes,
                    pred_boxes=pred_boxes_arr,
                    pred_scores=pred_scores_arr,
                    pred_classes=pred_cats_arr,
                    class_names=self._cat_id_to_name,
                    score_threshold=self._failure_score_threshold,
                )
                img_h, img_w = int(img.shape[0]), int(img.shape[1])
                analysis["image_id"] = int(img_id)
                analysis["file_name"] = str(file_name)
                analysis["width"] = int(img_info.get("width") or img_w)
                analysis["height"] = int(img_info.get("height") or img_h)
                self._last_failure_analyses.append(analysis)

                c = analysis["counts"]
                summary_totals["evaluated_images"] += 1
                summary_totals["total_tp"] += int(c["tp"])
                summary_totals["total_cls"] += int(c["cls"])
                summary_totals["total_loc"] += int(c["loc"])
                summary_totals["total_fn"] += int(c["fn"])
                summary_totals["total_fp"] += int(c["fp"])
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

        if self._save_failures:
            self._last_failure_summary = summary_totals
        else:
            self._last_failure_summary = None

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

    def _save_task_artifacts(self, run_dir: Path) -> dict[str, Any] | None:
        if not self._save_failures or self._last_failure_summary is None:
            return None

        selected = select_top_k_failures(
            self._last_failure_analyses,
            max_samples=self._max_failure_samples,
        )
        samples_dir = run_dir / "samples"
        samples_payload: list[dict[str, Any]] = []

        for item in selected:
            file_name = str(item["file_name"])
            sample_basename = Path(file_name).name
            src_img = self._images_dir / file_name
            if src_img.is_file():
                samples_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, samples_dir / sample_basename)

            samples_payload.append(
                {
                    "image_id": int(item["image_id"]),
                    "file_name": sample_basename,
                    "sample_path": f"samples/{sample_basename}",
                    "width": int(item["width"]),
                    "height": int(item["height"]),
                    "primary_errors": list(item["primary_errors"]),
                    "counts": dict(item["counts"]),
                    "ground_truth": list(item["ground_truth"]),
                    "predictions": list(item["predictions"]),
                }
            )

        failures_doc = {
            "run_id": run_dir.name,
            "score_threshold": float(self._failure_score_threshold),
            "summary": dict(self._last_failure_summary),
            "samples": samples_payload,
        }
        failures_path = run_dir / "failures.json"
        failures_path.write_text(
            json.dumps(failures_doc, indent=2),
            encoding="utf-8",
        )
        return {
            "failures_path": "failures.json",
            "failure_sample_count": len(samples_payload),
        }
