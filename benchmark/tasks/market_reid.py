"""Market-1501 Person Re-Identification benchmark task, CMC/mAP evaluator, and failure strip exporter."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from benchmark.config import BenchmarkConfig
from benchmark.core import BenchmarkCore
from benchmark.datasets.market1501 import Market1501Dataset
from benchmark.progress import progress_iter

REID_FAILURE_CATEGORIES: tuple[str, ...] = (
    "rank1_miss",
    "low_ap",
    "distractor_hit",
)


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python (cv2) is required for Market-1501 image loading and strip rendering. "
            "Install with: pip install opencv-python-headless"
        ) from exc
    return cv2


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def evaluate_market1501(
    query_feats: np.ndarray,
    query_pids: np.ndarray,
    query_cams: np.ndarray,
    gallery_feats: np.ndarray,
    gallery_pids: np.ndarray,
    gallery_cams: np.ndarray,
    *,
    top_k: int = 5,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate Market-1501 Rank-1/5/10 and mAP in pure NumPy.

    Excludes gallery items with `(g_pid == q_pid and g_cam == q_cam)` or `g_pid == -1` (junk),
    and retains distractors (`g_pid == 0`) as negative candidates.
    """
    q_pids = np.asarray(query_pids, dtype=np.int64).reshape(-1)
    q_cams = np.asarray(query_cams, dtype=np.int64).reshape(-1)
    g_pids = np.asarray(gallery_pids, dtype=np.int64).reshape(-1)
    g_cams = np.asarray(gallery_cams, dtype=np.int64).reshape(-1)

    if q_pids.size == 0 or g_pids.size == 0:
        return {"rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "mAP": 0.0}, []

    q_norm = _l2_normalize_rows(query_feats)
    g_norm = _l2_normalize_rows(gallery_feats)
    sim_matrix = q_norm @ g_norm.T

    k_limit = max(1, int(top_k))
    rank1_hits: list[float] = []
    rank5_hits: list[float] = []
    rank10_hits: list[float] = []
    aps: list[float] = []
    diagnostics: list[dict[str, Any]] = []

    for q_idx in range(q_pids.shape[0]):
        q_pid = int(q_pids[q_idx])
        q_cam = int(q_cams[q_idx])
        scores = sim_matrix[q_idx]
        order = np.argsort(-scores, kind="mergesort")

        ordered_pids = g_pids[order]
        ordered_cams = g_cams[order]
        exclude = ((ordered_pids == q_pid) & (ordered_cams == q_cam)) | (
            ordered_pids == -1
        )
        valid_order = order[~exclude]
        if valid_order.size == 0:
            continue

        valid_pids = g_pids[valid_order]
        matches = valid_pids == q_pid
        num_rel = int(np.sum(matches))
        if num_rel == 0:
            continue

        first_hit = int(np.argmax(matches))
        r1 = first_hit < 1
        r5 = first_hit < 5
        r10 = first_hit < 10

        cum_hits = np.cumsum(matches, dtype=np.float64)
        positions = np.arange(1, matches.shape[0] + 1, dtype=np.float64)
        precisions = cum_hits / positions
        ap = float(np.sum(precisions[matches]) / num_rel)

        rank1_hits.append(1.0 if r1 else 0.0)
        rank5_hits.append(1.0 if r5 else 0.0)
        rank10_hits.append(1.0 if r10 else 0.0)
        aps.append(ap)

        top_slice = valid_order[:k_limit]
        top5_slice = valid_order[: min(5, valid_order.shape[0])]
        diagnostics.append(
            {
                "query_index": q_idx,
                "ap": ap,
                "rank1_hit": bool(r1),
                "top_k_indices": [int(i) for i in top_slice],
                "top_k_scores": [float(scores[i]) for i in top_slice],
                "distractor_in_top5": bool(np.any(g_pids[top5_slice] == 0)),
                "distractor_in_topk": bool(np.any(g_pids[top_slice] == 0)),
            }
        )

    if not aps:
        return {"rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "mAP": 0.0}, []

    metrics = {
        "rank1": float(np.mean(rank1_hits)),
        "rank5": float(np.mean(rank5_hits)),
        "rank10": float(np.mean(rank10_hits)),
        "mAP": float(np.mean(aps)),
    }
    return metrics, diagnostics


def select_top_k_reid_failures(
    query_records: list[dict[str, Any]],
    max_samples: int = 20,
) -> list[dict[str, Any]]:
    """Select up to `max_samples` unique failed queries via round-robin across the 3 Re-ID buckets."""
    if max_samples <= 0 or not query_records:
        return []

    ranked_queues: dict[str, list[dict[str, Any]]] = {}
    for cat in REID_FAILURE_CATEGORIES:
        bucket = [
            rec for rec in query_records if int(rec["counts"].get(cat, 0)) > 0
        ]
        bucket.sort(
            key=lambda r, c=cat: (
                float(r["severity"].get(c, 0.0)),
                -int(r["image_id"]),
            ),
            reverse=True,
        )
        ranked_queues[cat] = bucket

    selected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    cursors = {cat: 0 for cat in REID_FAILURE_CATEGORIES}

    while len(selected) < max_samples:
        progressed = False
        for cat in REID_FAILURE_CATEGORIES:
            if len(selected) >= max_samples:
                break
            queue = ranked_queues[cat]
            idx = cursors[cat]
            while idx < len(queue) and int(queue[idx]["image_id"]) in seen_ids:
                idx += 1
            cursors[cat] = idx
            if idx < len(queue):
                chosen = queue[idx]
                cursors[cat] = idx + 1
                seen_ids.add(int(chosen["image_id"]))
                selected.append(chosen)
                progressed = True
        if not progressed:
            break

    return selected


def render_reid_ranking_strip(
    query_img: np.ndarray,
    query_meta: dict[str, Any],
    gallery_tiles: list[tuple[np.ndarray, dict[str, Any]]],
    *,
    crop_w: int = 128,
    crop_h: int = 256,
) -> np.ndarray:
    """Render a composite BGR Top-K ranking strip (`QUERY` on left + `Top-K` gallery matches)."""
    cv2 = _import_cv2()
    border = 4
    header_h = 34
    pad = 10
    query_gap = 18

    tile_w = crop_w + 2 * border
    tile_h = header_h + crop_h + 2 * border
    num_gallery = len(gallery_tiles)

    total_w = (
        pad
        + tile_w
        + (query_gap + num_gallery * tile_w + max(0, num_gallery - 1) * pad if num_gallery else 0)
        + pad
    )
    total_h = pad + tile_h + pad
    canvas = np.full((total_h, total_w, 3), 18, dtype=np.uint8)

    def _resize_crop(img: np.ndarray) -> np.ndarray:
        if hasattr(cv2, "resize"):
            return cv2.resize(img, (crop_w, crop_h))
        # Pure-NumPy nearest-neighbor fallback for minimal test stubs
        ys = np.linspace(0, img.shape[0] - 1, crop_h).astype(np.int64)
        xs = np.linspace(0, img.shape[1] - 1, crop_w).astype(np.int64)
        return img[np.ix_(ys, xs)]

    def _place_tile(
        x0: int,
        img: np.ndarray,
        border_bgr: tuple[int, int, int],
        line1: str,
        line2: str,
    ) -> None:
        y0 = pad
        # Header background
        canvas[y0 : y0 + header_h, x0 : x0 + tile_w] = (28, 28, 32)
        # Colored border box around crop
        crop_y0 = y0 + header_h
        canvas[crop_y0 : crop_y0 + crop_h + 2 * border, x0 : x0 + tile_w] = border_bgr
        resized = _resize_crop(img)
        canvas[
            crop_y0 + border : crop_y0 + border + crop_h,
            x0 + border : x0 + border + crop_w,
        ] = resized

        if hasattr(cv2, "putText") and hasattr(cv2, "FONT_HERSHEY_SIMPLEX"):
            cv2.putText(
                canvas,
                line1,
                (x0 + 4, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                border_bgr,
                1,
            )
            cv2.putText(
                canvas,
                line2,
                (x0 + 4, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (235, 238, 245),
                1,
            )

    # Left tile: Query (accent blue BGR)
    q_pid = int(query_meta["pid"])
    q_cam = int(query_meta["cam_id"])
    _place_tile(
        pad,
        query_img,
        (255, 138, 107),
        "QUERY",
        f"ID:{q_pid} C{q_cam}",
    )

    # Subtle separator line between query and gallery ranks
    if num_gallery > 0:
        sep_x = pad + tile_w + query_gap // 2
        canvas[pad : pad + tile_h, sep_x : sep_x + 1] = (64, 68, 78)

    # Right tiles: Top-K gallery matches
    cur_x = pad + tile_w + query_gap
    for g_img, g_info in gallery_tiles:
        is_match = bool(g_info["match"])
        color = (120, 215, 80) if is_match else (95, 95, 245)
        rank = int(g_info["rank"])
        score = float(g_info["score"])
        g_pid = int(g_info["pid"])
        g_cam = int(g_info["cam_id"])
        _place_tile(
            cur_x,
            g_img,
            color,
            f"#{rank} {score:.2f}",
            f"ID:{g_pid} C{g_cam}",
        )
        cur_x += tile_w + pad

    return canvas


class MarketReidBenchmark(BenchmarkCore):
    """Market-1501 Person Re-Identification benchmark (`dataset.format: market_reid`)."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        stream_json: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(config, stream_json=stream_json, on_event=on_event)
        params = config.dataset.params if config.dataset is not None else {}

        root_dir = params.get("root_dir")
        query_dir = params.get("query_dir")
        gallery_dir = params.get("gallery_dir")
        has_root = isinstance(root_dir, str) and bool(root_dir.strip())
        has_explicit = (
            isinstance(query_dir, str)
            and bool(query_dir.strip())
            and isinstance(gallery_dir, str)
            and bool(gallery_dir.strip())
        )
        if not (has_root or has_explicit):
            raise ValueError(
                "dataset.params for 'market_reid' requires either 'root_dir' "
                "or both 'query_dir' and 'gallery_dir'"
            )

        self._root_dir: str | None = root_dir.strip() if isinstance(root_dir, str) and root_dir.strip() else None
        self._query_dir: str | None = query_dir.strip() if isinstance(query_dir, str) and query_dir.strip() else None
        self._gallery_dir: str | None = gallery_dir.strip() if isinstance(gallery_dir, str) and gallery_dir.strip() else None
        self._max_queries: Any = params.get("max_queries")
        self._max_gallery: Any = params.get("max_gallery")

        self._save_failures: bool = bool(params.get("save_failures", True))
        self._max_failure_samples: int = max(0, int(params.get("max_failure_samples", 20)))
        self._top_k: int = max(1, int(params.get("top_k", 5)))

        self._dataset: Market1501Dataset | None = None
        self._last_failure_records: list[dict[str, Any]] = []
        self._last_failure_summary: dict[str, int] | None = None

    def _setup_task(self) -> None:
        self._dataset = Market1501Dataset(
            root_dir=self._root_dir,
            query_dir=self._query_dir,
            gallery_dir=self._gallery_dir,
            max_queries=self._max_queries,
            max_gallery=self._max_gallery,
        )

    def _get_sample_input(self) -> Any:
        if self._dataset is not None and self._dataset.query_samples:
            return self._dataset.read_image(self._dataset.query_samples[0])
        return super()._get_sample_input()

    def _extract_embedding(self, img: Any) -> np.ndarray:
        assert self.model is not None
        out = self.model.run(img)
        if isinstance(out, dict):
            out = next(iter(out.values()))
        elif isinstance(out, (list, tuple)) and not isinstance(out, np.ndarray):
            out = out[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def _evaluate_accuracy(self) -> dict[str, float]:
        assert self.model is not None
        assert self._dataset is not None

        q_samples = self._dataset.query_samples
        g_samples = self._dataset.gallery_samples
        total_imgs = len(q_samples) + len(g_samples)
        if not q_samples or not g_samples:
            self._last_failure_records = []
            self._last_failure_summary = (
                {
                    "evaluated_queries": 0,
                    "total_rank1_miss": 0,
                    "total_low_ap": 0,
                    "total_distractor_hit": 0,
                }
                if self._save_failures
                else None
            )
            return {"rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "mAP": 0.0}

        eval_start = time.perf_counter()
        last_emit = eval_start
        done_imgs = 0

        q_feats_list: list[np.ndarray] = []
        for meta in progress_iter(
            q_samples,
            desc="ReID query",
            unit="img",
            disable=not self.config.benchmark.show_progress,
        ):
            img = self._dataset.read_image(meta)
            q_feats_list.append(self._extract_embedding(img))
            done_imgs += 1
            if self._stream_json or self._on_event is not None:
                now = time.perf_counter()
                if (now - last_emit) >= self._event_interval_s:
                    elapsed = max(now - eval_start, 1e-9)
                    self._emit_progress(
                        stage="accuracy",
                        current=done_imgs,
                        total=total_imgs,
                        fps=done_imgs / elapsed,
                    )
                    last_emit = now

        g_feats_list: list[np.ndarray] = []
        for meta in progress_iter(
            g_samples,
            desc="ReID gallery",
            unit="img",
            disable=not self.config.benchmark.show_progress,
        ):
            img = self._dataset.read_image(meta)
            g_feats_list.append(self._extract_embedding(img))
            done_imgs += 1
            if self._stream_json or self._on_event is not None:
                now = time.perf_counter()
                if (now - last_emit) >= self._event_interval_s or done_imgs == total_imgs:
                    elapsed = max(now - eval_start, 1e-9)
                    self._emit_progress(
                        stage="accuracy",
                        current=done_imgs,
                        total=total_imgs,
                        fps=done_imgs / elapsed,
                    )
                    last_emit = now

        q_feats = np.stack(q_feats_list, axis=0)
        g_feats = np.stack(g_feats_list, axis=0)
        q_pids = np.asarray([m["pid"] for m in q_samples], dtype=np.int64)
        q_cams = np.asarray([m["cam_id"] for m in q_samples], dtype=np.int64)
        g_pids = np.asarray([m["pid"] for m in g_samples], dtype=np.int64)
        g_cams = np.asarray([m["cam_id"] for m in g_samples], dtype=np.int64)

        metrics, diagnostics = evaluate_market1501(
            q_feats,
            q_pids,
            q_cams,
            g_feats,
            g_pids,
            g_cams,
            top_k=self._top_k,
        )

        self._last_failure_records = []
        if self._save_failures:
            summary_totals = {
                "evaluated_queries": len(diagnostics),
                "total_rank1_miss": 0,
                "total_low_ap": 0,
                "total_distractor_hit": 0,
            }
            for diag in diagnostics:
                q_idx = int(diag["query_index"])
                q_meta = q_samples[q_idx]
                q_pid = int(q_meta["pid"])
                ap = float(diag["ap"])
                r1_miss = not bool(diag["rank1_hit"])
                low_ap = ap < 0.5
                dist_hit = bool(diag["distractor_in_top5"] or diag["distractor_in_topk"])

                counts = {
                    "rank1_miss": 1 if r1_miss else 0,
                    "low_ap": 1 if low_ap else 0,
                    "distractor_hit": 1 if dist_hit else 0,
                }
                summary_totals["total_rank1_miss"] += counts["rank1_miss"]
                summary_totals["total_low_ap"] += counts["low_ap"]
                summary_totals["total_distractor_hit"] += counts["distractor_hit"]

                top_indices: list[int] = diag["top_k_indices"]
                top_scores: list[float] = diag["top_k_scores"]
                top1_wrong_score = (
                    float(top_scores[0]) if (r1_miss and top_scores) else 0.0
                )
                dist_scores = [
                    float(sc)
                    for g_i, sc in zip(top_indices, top_scores)
                    if int(g_samples[g_i]["pid"]) == 0
                ]
                severity = {
                    "rank1_miss": top1_wrong_score + 1.0 if r1_miss else 0.0,
                    "low_ap": (1.0 - ap) if low_ap else 0.0,
                    "distractor_hit": (max(dist_scores) + 1.0) if dist_scores else (1.0 if dist_hit else 0.0),
                }
                primary_errors = [
                    cat for cat in REID_FAILURE_CATEGORIES if counts[cat] > 0
                ]

                top_k_entries: list[dict[str, Any]] = []
                for rank_pos, (g_i, sc) in enumerate(zip(top_indices, top_scores), start=1):
                    gm = g_samples[g_i]
                    g_pid_val = int(gm["pid"])
                    top_k_entries.append(
                        {
                            "rank": rank_pos,
                            "gallery_index": g_i,
                            "file_name": str(gm["file_name"]),
                            "pid": g_pid_val,
                            "cam_id": int(gm["cam_id"]),
                            "score": round(float(sc), 4),
                            "match": g_pid_val == q_pid,
                            "is_distractor": g_pid_val == 0,
                        }
                    )

                self._last_failure_records.append(
                    {
                        "image_id": q_idx,
                        "query_meta": q_meta,
                        "ap": round(ap, 4),
                        "counts": counts,
                        "severity": severity,
                        "primary_errors": primary_errors,
                        "top_k": top_k_entries,
                    }
                )
            self._last_failure_summary = summary_totals
        else:
            self._last_failure_summary = None

        return {
            **metrics,
            "num_queries": float(len(diagnostics)),
            "num_gallery": float(len(g_samples)),
        }

    def _save_task_artifacts(self, run_dir: Path) -> dict[str, Any] | None:
        if (
            not self._save_failures
            or self._last_failure_summary is None
            or self._dataset is None
        ):
            return None

        cv2 = _import_cv2()
        selected = select_top_k_reid_failures(
            self._last_failure_records,
            max_samples=self._max_failure_samples,
        )
        samples_dir = run_dir / "samples"
        samples_payload: list[dict[str, Any]] = []

        for item in selected:
            q_meta = item["query_meta"]
            q_img = self._dataset.read_image(q_meta)
            gallery_tiles: list[tuple[np.ndarray, dict[str, Any]]] = []
            public_top_k: list[dict[str, Any]] = []

            for entry in item["top_k"]:
                g_meta = self._dataset.gallery_samples[int(entry["gallery_index"])]
                g_img = self._dataset.read_image(g_meta)
                gallery_tiles.append((g_img, entry))
                public_top_k.append(
                    {
                        "rank": int(entry["rank"]),
                        "file_name": str(entry["file_name"]),
                        "pid": int(entry["pid"]),
                        "cam_id": int(entry["cam_id"]),
                        "score": float(entry["score"]),
                        "match": bool(entry["match"]),
                        "is_distractor": bool(entry["is_distractor"]),
                    }
                )

            strip_bgr = render_reid_ranking_strip(q_img, q_meta, gallery_tiles)
            q_stem = Path(str(q_meta["file_name"])).stem
            strip_name = f"{q_stem}_top{self._top_k}.png"
            samples_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(samples_dir / strip_name), strip_bgr)

            samples_payload.append(
                {
                    "image_id": int(item["image_id"]),
                    "file_name": strip_name,
                    "sample_path": f"samples/{strip_name}",
                    "width": int(strip_bgr.shape[1]),
                    "height": int(strip_bgr.shape[0]),
                    "primary_errors": list(item["primary_errors"]),
                    "counts": dict(item["counts"]),
                    "ap": float(item["ap"]),
                    "query": {
                        "file_name": str(q_meta["file_name"]),
                        "pid": int(q_meta["pid"]),
                        "cam_id": int(q_meta["cam_id"]),
                    },
                    "top_k": public_top_k,
                }
            )

        failures_doc = {
            "task": "market_reid",
            "run_id": run_dir.name,
            "top_k": int(self._top_k),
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


__all__ = [
    "MarketReidBenchmark",
    "REID_FAILURE_CATEGORIES",
    "evaluate_market1501",
    "render_reid_ranking_strip",
    "select_top_k_reid_failures",
]
