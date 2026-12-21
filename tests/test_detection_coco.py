from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

try:
    import typing_extensions  # noqa: F401
except ModuleNotFoundError:
    import typing

    sys.modules["typing_extensions"] = typing  # type: ignore[assignment]


def _install_fake_cv2_if_needed() -> None:
    try:
        import cv2  # noqa: F401
        return
    except (ImportError, OSError):
        pass

    fake_cv2 = types.ModuleType("cv2")

    def _imwrite(path: str, img: np.ndarray) -> bool:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Store shape + raw bytes so imread can reconstruct the exact BGR array.
        np.save(p.with_suffix(p.suffix + ".npy"), img, allow_pickle=False)
        p.write_bytes(b"fake-jpg")
        return True

    def _imread(path: str) -> np.ndarray | None:
        p = Path(path)
        npy_path = p.with_suffix(p.suffix + ".npy")
        if npy_path.is_file():
            return np.load(npy_path, allow_pickle=False)
        if not p.is_file():
            return None
        return np.zeros((64, 64, 3), dtype=np.uint8)

    fake_cv2.imwrite = _imwrite  # type: ignore[attr-defined]
    fake_cv2.imread = _imread  # type: ignore[attr-defined]
    sys.modules["cv2"] = fake_cv2


def _install_fake_pycocotools_if_needed() -> None:
    try:
        from pycocotools.coco import COCO  # noqa: F401
        from pycocotools.cocoeval import COCOeval  # noqa: F401
        return
    except ImportError:
        pass

    pkg = types.ModuleType("pycocotools")
    coco_mod = types.ModuleType("pycocotools.coco")
    eval_mod = types.ModuleType("pycocotools.cocoeval")

    class _FakeCOCO:
        def __init__(self, annotation_file: str | None = None) -> None:
            self.dataset: dict[str, Any] = {}
            self.imgs: dict[int, dict[str, Any]] = {}
            self.cats: dict[int, dict[str, Any]] = {}
            self.anns: list[dict[str, Any]] = []
            if annotation_file is not None:
                self.dataset = json.loads(
                    Path(annotation_file).read_text(encoding="utf-8")
                )
                for img in self.dataset.get("images", []):
                    self.imgs[int(img["id"])] = img
                for cat in self.dataset.get("categories", []):
                    self.cats[int(cat["id"])] = cat
                self.anns = list(self.dataset.get("annotations", []))

        def getImgIds(self) -> list[int]:
            return list(self.imgs.keys())

        def getCatIds(self) -> list[int]:
            return list(self.cats.keys())

        def loadCats(self, ids: int | list[int]) -> list[dict[str, Any]]:
            if isinstance(ids, int):
                ids = [ids]
            return [self.cats[int(i)] for i in ids if int(i) in self.cats]

        def getAnnIds(self, imgIds: int | list[int] | None = None) -> list[int]:
            if imgIds is None:
                return [int(a["id"]) for a in self.anns]
            wanted = {imgIds} if isinstance(imgIds, int) else {int(i) for i in imgIds}
            return [int(a["id"]) for a in self.anns if int(a["image_id"]) in wanted]

        def loadAnns(self, ids: int | list[int]) -> list[dict[str, Any]]:
            wanted = {ids} if isinstance(ids, int) else {int(i) for i in ids}
            return [a for a in self.anns if int(a["id"]) in wanted]

        def loadImgs(self, ids: int | list[int]) -> list[dict[str, Any]]:
            if isinstance(ids, int):
                ids = [ids]
            return [self.imgs[int(i)] for i in ids]

        def loadRes(self, res_list: list[dict[str, Any]]) -> _FakeCOCO:
            if not res_list:
                raise AssertionError("loadRes([]) must not be called on empty predictions")
            dt = _FakeCOCO()
            dt.imgs = dict(self.imgs)
            dt.cats = dict(self.cats)
            dt.anns = list(res_list)
            return dt

    class _FakeCOCOeval:
        def __init__(
            self, coco_gt: _FakeCOCO, coco_dt: _FakeCOCO, iouType: str = "bbox"
        ) -> None:
            self.cocoGt = coco_gt
            self.cocoDt = coco_dt
            self.iouType = iouType
            self.params = types.SimpleNamespace(imgIds=coco_gt.getImgIds())
            self.stats = np.zeros(12, dtype=np.float64)

        @staticmethod
        def _iou(box_a: list[float], box_b: list[float]) -> float:
            ax1, ay1, aw, ah = box_a
            bx1, by1, bw, bh = box_b
            ax2, ay2 = ax1 + aw, ay1 + ah
            bx2, by2 = bx1 + bw, by1 + bh
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
            return inter / union if union > 0.0 else 0.0

        def evaluate(self) -> None:
            img_id_set = set(self.params.imgIds)
            gt_anns = [
                a for a in self.cocoGt.anns if int(a["image_id"]) in img_id_set
            ]
            dt_anns = [
                a for a in self.cocoDt.anns if int(a["image_id"]) in img_id_set
            ]
            if not gt_anns or not dt_anns:
                self._score = 0.0
                return

            matched = 0
            for gt in gt_anns:
                for dt in dt_anns:
                    if (
                        int(dt["image_id"]) == int(gt["image_id"])
                        and int(dt["category_id"]) == int(gt["category_id"])
                        and self._iou(dt["bbox"], gt["bbox"]) >= 0.99
                    ):
                        matched += 1
                        break
            self._score = 1.0 if matched == len(gt_anns) and len(dt_anns) == len(gt_anns) else 0.0

        def accumulate(self) -> None:
            pass

        def summarize(self) -> None:
            self.stats[:9] = self._score

    coco_mod.COCO = _FakeCOCO  # type: ignore[attr-defined]
    eval_mod.COCOeval = _FakeCOCOeval  # type: ignore[attr-defined]
    sys.modules["pycocotools"] = pkg
    sys.modules["pycocotools.coco"] = coco_mod
    sys.modules["pycocotools.cocoeval"] = eval_mod


_install_fake_cv2_if_needed()
_install_fake_pycocotools_if_needed()

import cv2  # noqa: E402
from benchmark.config import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkSettings,
    DatasetConfig,
    ModelConfig,
    OutputConfig,
    ProcessingConfig,
    TelemetryConfig,
)
from benchmark.registry import create_benchmark  # noqa: E402
from benchmark.tasks.detection_coco import DetectionCocoBenchmark  # noqa: E402
from loader.load_core import LoadCore  # noqa: E402
from processing.processing_core import ProcessingCore  # noqa: E402


class _MockDetectorModel(LoadCore):
    def __init__(
        self,
        config_path: str,
        processing: type[ProcessingCore] | None = None,
        detections_by_call: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._detections = detections_by_call or []
        self._call_idx = 0

    def _load_model(self) -> None:
        pass

    def _load_io_details(self) -> None:
        self.input_details = {"images": (1, 3, 64, 64)}
        self.output_details = {"output": (1, 84, 8400)}

    def _infer(self, x: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._call_idx < len(self._detections):
            out = self._detections[self._call_idx]
        else:
            out = (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        self._call_idx += 1
        return out

    def _release_resources(self) -> None:
        pass


class TestDetectionCocoBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.images_dir = self.tmp_path / "images"
        self.images_dir.mkdir()

        # Write 2 dummy BGR images
        cv2.imwrite(str(self.images_dir / "img1.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))
        cv2.imwrite(str(self.images_dir / "img2.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))

        # Non-contiguous COCO category IDs (1 and 90)
        self.annotations_path = self.tmp_path / "instances_val.json"
        coco_data = {
            "images": [
                {"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100},
                {"id": 2, "file_name": "img2.jpg", "width": 100, "height": 100},
            ],
            "categories": [
                {"id": 1, "name": "person"},
                {"id": 90, "name": "toothbrush"},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 90,
                    "bbox": [5.0, 10.0, 25.0, 35.0],
                    "area": 875.0,
                    "iscrowd": 0,
                },
            ],
        }
        self.annotations_path.write_text(json.dumps(coco_data), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _make_config(
        self,
        max_samples: int | None = None,
        images_dir: str | None = None,
        annotations: str | None = None,
        modes: list[str] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> BenchmarkConfig:
        params: dict[str, Any] = {
            "images_dir": images_dir if images_dir is not None else str(self.images_dir),
            "annotations": annotations if annotations is not None else str(self.annotations_path),
        }
        if max_samples is not None:
            params["max_samples"] = max_samples
        if extra_params:
            params.update(extra_params)

        return BenchmarkConfig(
            run_name="coco_test",
            model=ModelConfig(path=str(self.tmp_path / "yolo.onnx")),
            processing=ProcessingConfig(name="none"),
            dataset=DatasetConfig(format="coco_detection", params=params),
            benchmark=BenchmarkSettings(
                modes=modes or ["accuracy"],
                warmup_runs=0,
                latency_runs=1,
                soak_duration_s=0.01,
            ),
            telemetry=TelemetryConfig(enabled=False),
            output=OutputConfig(dir=str(self.tmp_path / "results")),
        )

    def test_registry_resolves_coco_detection(self) -> None:
        cfg = self._make_config()
        bench = create_benchmark(cfg)
        self.assertIsInstance(bench, DetectionCocoBenchmark)

    def test_perfect_detections_return_map_1_0(self) -> None:
        cfg = self._make_config(modes=["accuracy"])
        # Model outputs [x1, y1, x2, y2] with 0-indexed class_ids (0 -> cat 1, 1 -> cat 90)
        per_image_preds = [
            (
                np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32),
                np.array([0.99], dtype=np.float32),
                np.array([0], dtype=np.int64),
            ),
            (
                np.array([[5.0, 10.0, 30.0, 45.0]], dtype=np.float32),
                np.array([0.95], dtype=np.float32),
                np.array([1], dtype=np.int64),
            ),
        ]

        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=per_image_preds
            ),
        ):
            report = DetectionCocoBenchmark(cfg).run()

        self.assertIsNotNone(report.accuracy)
        assert report.accuracy is not None
        self.assertEqual(report.accuracy["mAP_50_95"], 1.0)
        self.assertEqual(report.accuracy["mAP_50"], 1.0)
        self.assertEqual(report.accuracy["num_images"], 2.0)
        self.assertEqual(report.accuracy["num_predictions"], 2.0)

    def test_empty_detections_return_zeros_without_crashing(self) -> None:
        cfg = self._make_config(modes=["accuracy"])
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=[]
            ),
        ):
            report = DetectionCocoBenchmark(cfg).run()

        self.assertIsNotNone(report.accuracy)
        assert report.accuracy is not None
        self.assertEqual(report.accuracy["mAP_50_95"], 0.0)
        self.assertEqual(report.accuracy["mAP_50"], 0.0)
        self.assertEqual(report.accuracy["AR_100"], 0.0)
        self.assertEqual(report.accuracy["num_images"], 2.0)
        self.assertEqual(report.accuracy["num_predictions"], 0.0)

    def test_max_samples_1_evaluates_only_first_image(self) -> None:
        cfg = self._make_config(max_samples=1, modes=["accuracy"])
        preds = [
            (
                np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32),
                np.array([0.99], dtype=np.float32),
                np.array([0], dtype=np.int64),
            ),
        ]

        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=preds
            ),
        ):
            report = DetectionCocoBenchmark(cfg).run()

        assert report.accuracy is not None
        self.assertEqual(report.accuracy["mAP_50_95"], 1.0)
        self.assertEqual(report.accuracy["num_images"], 1.0)
        self.assertEqual(report.accuracy["num_predictions"], 1.0)

    def test_missing_paths_and_invalid_max_samples_raise(self) -> None:
        # Invalid max_samples <= 0
        for bad_max in (0, -5, True):
            with self.subTest(max_samples=bad_max):
                cfg = self._make_config(max_samples=bad_max)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    DetectionCocoBenchmark(cfg)

        # Missing images_dir
        cfg_missing_dir = self._make_config(images_dir=str(self.tmp_path / "no_such_dir"))
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(p, processing=processing),
        ):
            with self.assertRaises(FileNotFoundError):
                DetectionCocoBenchmark(cfg_missing_dir).run()

        # Missing annotations
        cfg_missing_ann = self._make_config(annotations=str(self.tmp_path / "no_such.json"))
        with self.assertRaises(FileNotFoundError):
            with patch(
                "benchmark.core.load_model",
                side_effect=lambda p, processing=None: _MockDetectorModel(p, processing=processing),
            ):
                DetectionCocoBenchmark(cfg_missing_ann).run()

    def test_show_progress_toggle_on_coco_eval(self) -> None:
        recorded_calls: list[dict[str, Any]] = []

        class _FakeTqdm:
            def __init__(self, iterable: Any = None, **kwargs: Any) -> None:
                self._iterable = iterable
                recorded_calls.append(kwargs)

            def __iter__(self) -> Any:
                return iter(self._iterable or ())

        fake_tqdm_mod = types.ModuleType("tqdm")
        fake_tqdm_mod.tqdm = _FakeTqdm  # type: ignore[attr-defined]

        for show_progress in (True, False):
            cfg = self._make_config(modes=["accuracy"])
            cfg = BenchmarkConfig(
                run_name=cfg.run_name,
                model=cfg.model,
                processing=cfg.processing,
                dataset=cfg.dataset,
                benchmark=BenchmarkSettings(
                    modes=["accuracy"],
                    warmup_runs=0,
                    latency_runs=1,
                    soak_duration_s=0.01,
                    show_progress=show_progress,
                ),
                telemetry=cfg.telemetry,
                output=cfg.output,
            )
            with (
                patch.dict(sys.modules, {"tqdm": fake_tqdm_mod}),
                patch(
                    "benchmark.core.load_model",
                    side_effect=lambda p, processing=None: _MockDetectorModel(p, processing=processing),
                ),
            ):
                DetectionCocoBenchmark(cfg).run()

        self.assertEqual(
            [(c["desc"], c["unit"], c["disable"]) for c in recorded_calls],
            [("COCO eval", "img", False), ("COCO eval", "img", True)],
        )

    def test_save_failures_writes_json_and_samples_when_enabled_and_skips_when_disabled(self) -> None:
        # Enable save_failures with a mismatched prediction to force a failure sample
        cfg_enabled = self._make_config(
            modes=["accuracy"],
            extra_params={"save_failures": True, "max_failure_samples": 5, "failure_score_threshold": 0.2},
        )
        # Model predicts wrong class (class_id 1 instead of 0) on image 1
        bad_preds = [
            (
                np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32),
                np.array([0.88], dtype=np.float32),
                np.array([1], dtype=np.int64),
            ),
            (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            ),
        ]
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=bad_preds
            ),
        ):
            report_on = DetectionCocoBenchmark(cfg_enabled).run()

        run_dir_on = Path(cfg_enabled.output.dir) / report_on.run_id
        failures_file = run_dir_on / "failures.json"
        self.assertTrue(failures_file.is_file())
        doc = json.loads(failures_file.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(doc["samples"]), 1)
        first_sample = doc["samples"][0]
        self.assertTrue((run_dir_on / first_sample["sample_path"]).is_file())

        cfg_disabled = self._make_config(
            modes=["accuracy"],
            extra_params={"save_failures": False},
        )
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=bad_preds
            ),
        ):
            report_off = DetectionCocoBenchmark(cfg_disabled).run()

        run_dir_off = Path(cfg_disabled.output.dir) / report_off.run_id
        self.assertFalse((run_dir_off / "failures.json").exists())
        self.assertFalse((run_dir_off / "samples").exists())

    def test_coco_logs_loaded_image_count_and_raises_on_empty_dataset(self) -> None:
        cfg = self._make_config(modes=["accuracy"])
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=[]
            ),
        ):
            with self.assertLogs("benchmark.tasks.detection_coco", level="INFO") as cm:
                DetectionCocoBenchmark(cfg).run()
        self.assertIn("Loaded 2 images from", "\n".join(cm.output))

        empty_ann = self.tmp_path / "empty_annotations.json"
        empty_ann.write_text(
            json.dumps({"images": [], "annotations": [], "categories": [{"id": 1, "name": "person"}]}),
            encoding="utf-8",
        )
        cfg_empty = self._make_config(
            modes=["accuracy"],
            extra_params={"annotations": str(empty_ann)},
        )
        with patch(
            "benchmark.core.load_model",
            side_effect=lambda p, processing=None: _MockDetectorModel(
                p, processing=processing, detections_by_call=[]
            ),
        ):
            with self.assertRaises(ValueError) as ctx:
                DetectionCocoBenchmark(cfg_empty).run()
        self.assertIn("Loaded 0 images", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
