from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from benchmark.config import load_benchmark_config
from benchmark.datasets.market1501 import Market1501Dataset, parse_market1501_filename
from benchmark.registry import create_benchmark
from benchmark.tasks.market_reid import MarketReidBenchmark, evaluate_market1501
from loader.load_core import LoadCore


class _ColorEmbeddingLoader(LoadCore):
    """Real LoadCore subclass mapping NHWC RGB input pixels to a 3D channel-mean vector."""

    default_input_layout = "NHWC"

    def _load_model(self) -> None:
        self._loaded = True

    def _load_io_details(self) -> None:
        self.input_details = {"input": (1, 64, 32, 3)}
        self.output_details = {"embedding": (1, 3)}
        self.input_dtypes = {"input": "uint8"}

    def _infer(self, x: np.ndarray) -> list[np.ndarray]:
        # x arrives adapted to NHWC (1, 64, 32, 3) uint8 RGB
        mean_rgb = np.asarray(x, dtype=np.float32).mean(axis=(0, 1, 2)).reshape(1, 3)
        return [mean_rgb]

    def _release_resources(self) -> None:
        self._loaded = False


class TestMarket1501ParsingAndDataset(unittest.TestCase):
    def test_parse_market1501_filename_cases(self) -> None:
        self.assertEqual(parse_market1501_filename("0001_c1s1_001051_00.jpg"), (1, 1))
        self.assertEqual(parse_market1501_filename("1501_c6s4_002301_02.png"), (1501, 6))
        self.assertEqual(parse_market1501_filename("-1_c1s1_000401_03.jpg"), (-1, 1))
        self.assertEqual(parse_market1501_filename("0000_c2s1_000300_00.jpg"), (0, 2))
        self.assertIsNone(parse_market1501_filename("Thumbs.db"))
        self.assertIsNone(parse_market1501_filename("notes_without_cam.jpg"))

    def test_dataset_scans_splits_and_applies_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_dir = root / "query"
            g_dir = root / "bounding_box_test"
            q_dir.mkdir()
            g_dir.mkdir()

            dummy = np.full((32, 16, 3), 120, dtype=np.uint8)
            for fname in (
                "0001_c1s1_000001_00.jpg",
                "0002_c1s1_000002_00.jpg",
                "ignore_me.jpg",
            ):
                cv2.imwrite(str(q_dir / fname), dummy)

            for fname in (
                "-1_c2s1_000001_00.jpg",
                "0000_c2s1_000002_00.jpg",
                "0001_c2s1_000003_00.jpg",
                "0002_c2s1_000004_00.jpg",
            ):
                cv2.imwrite(str(g_dir / fname), dummy)

            with self.assertLogs("benchmark.datasets.market1501", level="INFO") as cm:
                ds = Market1501Dataset(root_dir=root, max_queries=1, max_gallery=3)
            self.assertIn("Loaded 4 images from", "\n".join(cm.output))
            self.assertEqual(len(ds.query_samples), 1)
            self.assertEqual(len(ds.gallery_samples), 3)
            self.assertEqual(len(ds), 4)
            self.assertEqual(ds.query_samples[0]["pid"], 1)

            items = list(ds)
            self.assertEqual(len(items), 4)
            self.assertEqual(items[0][0].shape, (32, 16, 3))

            empty_root = Path(tmp) / "empty_ds"
            (empty_root / "query").mkdir(parents=True)
            (empty_root / "bounding_box_test").mkdir(parents=True)
            with self.assertRaises(ValueError):
                Market1501Dataset(root_dir=empty_root)


class TestEvaluateMarket1501Math(unittest.TestCase):
    def test_excludes_same_cam_and_junk_while_keeping_distractors(self) -> None:
        # 2 queries:
        # Q0 (pid=1, cam=1):
        #   - G0 (pid=1, cam=1, sim=1.00) -> MUST BE EXCLUDED (same pid & cam)
        #   - G1 (pid=-1, cam=2, sim=0.99) -> MUST BE EXCLUDED (junk)
        #   - G2 (pid=1, cam=2, sim=0.90) -> Rank 1 valid match!
        #   - G3 (pid=2, cam=3, sim=0.50) -> Rank 2 non-match
        #   => Q0: Rank-1 = 1, AP = 1.0
        #
        # Q1 (pid=2, cam=1):
        #   - G4 (pid=0, cam=2, sim=0.95) -> Distractor (pid=0): KEPT at Rank 1!
        #   - G3 (pid=2, cam=3, sim=0.80) -> True match at Rank 2!
        #   - G5 (pid=2, cam=4, sim=0.60) -> True match at Rank 3!
        #   => Valid ranking for Q1: [pid=0 (miss), pid=2 (hit #1 @ pos 2), pid=2 (hit #2 @ pos 3), ...]
        #   => Q1: Rank-1 = 0, Rank-5 = 1, AP = (1/2 + 2/3) / 2 = 7/12
        q_feats = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        q_pids = np.array([1, 2])
        q_cams = np.array([1, 1])

        g_feats = np.array(
            [
                [1.0, 0.0, 0.0],     # G0: same pid & cam as Q0 -> excluded
                [0.99, 0.14, 0.0],   # G1: junk pid=-1 -> excluded
                [0.90, 0.0, 0.43],   # G2: pid=1, cam=2 (true match for Q0)
                [0.20, 0.80, 0.56],  # G3: pid=2, cam=3 (true match #1 for Q1)
                [-0.20, 0.98, 0.0],  # G4: pid=0, cam=2 (distractor beating G3 for Q1, last for Q0)
                [0.10, 0.60, 0.79],  # G5: pid=2, cam=4 (true match #2 for Q1)
                [0.15, -0.50, 0.85], # G6: pid=3, cam=5 (unrelated person)
                [0.12, -0.60, 0.79], # G7: pid=4, cam=6 (unrelated person)
            ],
            dtype=np.float32,
        )
        g_pids = np.array([1, -1, 1, 2, 0, 2, 3, 4])
        g_cams = np.array([1, 2, 2, 3, 2, 4, 5, 6])

        metrics, diags = evaluate_market1501(
            q_feats, q_pids, q_cams, g_feats, g_pids, g_cams, top_k=3
        )
        self.assertEqual(len(diags), 2)
        self.assertAlmostEqual(metrics["rank1"], 0.5, places=6)
        self.assertAlmostEqual(metrics["rank5"], 1.0, places=6)
        self.assertAlmostEqual(metrics["rank10"], 1.0, places=6)
        expected_map = (1.0 + (0.5 + 2.0 / 3.0) / 2.0) / 2.0
        self.assertAlmostEqual(metrics["mAP"], expected_map, places=6)

        self.assertTrue(diags[0]["rank1_hit"])
        self.assertFalse(diags[0]["distractor_in_top5"])
        self.assertEqual(diags[0]["top_k_indices"][0], 2)

        self.assertFalse(diags[1]["rank1_hit"])
        self.assertTrue(diags[1]["distractor_in_top5"])
        self.assertEqual(diags[1]["top_k_indices"][:3], [4, 3, 5])


class TestMarketReidBenchmarkEndToEnd(unittest.TestCase):
    def test_example_config_loads_and_resolves_benchmark(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        cfg = load_benchmark_config(repo_root / "configs" / "hailo_reid_market1501.yaml")
        bench = create_benchmark(cfg)
        self.assertIsInstance(bench, MarketReidBenchmark)

    def test_end_to_end_benchmark_exports_failures_and_composite_strips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_dir = root / "dataset" / "query"
            g_dir = root / "dataset" / "bounding_box_test"
            out_dir = root / "results"
            q_dir.mkdir(parents=True)
            g_dir.mkdir(parents=True)

            def _save_solid(path: Path, bgr: tuple[int, int, int]) -> None:
                img = np.zeros((64, 32, 3), dtype=np.uint8)
                img[:, :] = bgr
                cv2.imwrite(str(path), img)

            # Query 0 (ID 1, C1): Pure blue -> matches Gallery ID 1 C2 at Rank 1
            _save_solid(q_dir / "0001_c1s1_000010_00.jpg", (250, 10, 10))
            # Query 1 (ID 2, C1): Pure green -> beaten by distractor (0000_c3) at Rank 1!
            _save_solid(q_dir / "0002_c1s1_000020_00.jpg", (10, 250, 10))

            # Gallery images:
            _save_solid(g_dir / "0001_c2s1_000100_00.jpg", (245, 15, 10))  # Match for ID 1
            _save_solid(g_dir / "0000_c3s1_000200_00.jpg", (10, 250, 10))  # Distractor matching Q1
            _save_solid(g_dir / "0002_c2s1_000300_00.jpg", (80, 180, 10))  # Lower-sim match for ID 2
            _save_solid(g_dir / "-1_c2s1_000400_00.jpg", (250, 10, 10))    # Junk (ignored)

            cfg = load_benchmark_config(
                {
                    "run_name": "reid_e2e",
                    "model": {"path": "dummy.hef", "backend": "hailo"},
                    "processing": {"name": "reid"},
                    "dataset": {
                        "format": "market_reid",
                        "params": {
                            "root_dir": str(root / "dataset"),
                            "top_k": 3,
                            "max_failure_samples": 10,
                        },
                    },
                    "benchmark": {
                        "modes": ["latency", "accuracy"],
                        "warmup_runs": 1,
                        "latency_runs": 2,
                        "show_progress": False,
                    },
                    "telemetry": {"enabled": False},
                    "output": {"dir": str(out_dir)},
                }
            )

            events: list[dict] = []
            with patch(
                "benchmark.core.load_model",
                side_effect=lambda cfg_path, proc_cls: _ColorEmbeddingLoader(cfg_path, proc_cls),
            ):
                bench = create_benchmark(cfg, on_event=events.append)
                report = bench.run()

            self.assertIsNotNone(report.accuracy)
            assert report.accuracy is not None
            self.assertAlmostEqual(report.accuracy["rank1"], 0.5, places=5)
            self.assertAlmostEqual(report.accuracy["rank5"], 1.0, places=5)
            self.assertEqual(report.accuracy["num_queries"], 2.0)

            run_dir = out_dir / report.run_id
            failures_file = run_dir / "failures.json"
            self.assertTrue(failures_file.is_file())

            doc = json.loads(failures_file.read_text(encoding="utf-8"))
            self.assertEqual(doc["task"], "market_reid")
            self.assertEqual(doc["top_k"], 3)
            self.assertEqual(doc["summary"]["total_rank1_miss"], 1)
            self.assertGreaterEqual(doc["summary"]["total_distractor_hit"], 1)
            self.assertGreaterEqual(len(doc["samples"]), 1)

            failed_q1 = next(s for s in doc["samples"] if s["query"]["pid"] == 2)
            self.assertIn("rank1_miss", failed_q1["primary_errors"])
            self.assertIn("distractor_hit", failed_q1["primary_errors"])
            strip_path = run_dir / failed_q1["sample_path"]
            self.assertTrue(strip_path.is_file())
            strip_img = cv2.imread(str(strip_path))
            self.assertIsNotNone(strip_img)
            assert strip_img is not None
            self.assertEqual(strip_img.shape[0], failed_q1["height"])
            self.assertEqual(strip_img.shape[1], failed_q1["width"])

            complete_evts = [e for e in events if e.get("type") == "complete"]
            self.assertEqual(len(complete_evts), 1)
            self.assertEqual(complete_evts[0].get("failures_path"), "failures.json")

            # Verify save_failures=False disables artifact creation
            cfg_no_fail = load_benchmark_config(
                {
                    "run_name": "reid_no_failures",
                    "model": {"path": "dummy.hef", "backend": "hailo"},
                    "processing": {"name": "reid"},
                    "dataset": {
                        "format": "market_reid",
                        "params": {
                            "root_dir": str(root / "dataset"),
                            "save_failures": False,
                        },
                    },
                    "benchmark": {"modes": ["accuracy"], "show_progress": False},
                    "telemetry": {"enabled": False},
                    "output": {"dir": str(out_dir)},
                }
            )
            with patch(
                "benchmark.core.load_model",
                side_effect=lambda cfg_path, proc_cls: _ColorEmbeddingLoader(cfg_path, proc_cls),
            ):
                rep2 = create_benchmark(cfg_no_fail).run()
            self.assertFalse((out_dir / rep2.run_id / "failures.json").exists())


if __name__ == "__main__":
    unittest.main()
