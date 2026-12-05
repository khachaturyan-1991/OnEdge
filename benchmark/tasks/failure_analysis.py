"""Pure-NumPy detection error classification and Top-K failure sample selector."""

from __future__ import annotations

from typing import Any

import numpy as np

FAILURE_CATEGORIES: tuple[str, ...] = ("cls", "loc", "fn", "fp")


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between `(N, 4)` and `(M, 4)` `[x1, y1, x2, y2]` boxes."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32, copy=False)


def analyze_image_detections(
    *,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    class_names: dict[int, str] | None = None,
    score_threshold: float = 0.20,
    iou_fg: float = 0.50,
    iou_bg: float = 0.10,
) -> dict[str, Any]:
    """Classify per-image detection predictions (`tp`, `cls`, `loc`, `fp`) and missed GT (`fn`)."""
    names = class_names or {}

    def _cname(cid: int) -> str:
        return names.get(cid, str(cid))

    gt_b = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    gt_c = np.asarray(gt_classes, dtype=np.int64).reshape(-1)
    num_gt = gt_b.shape[0]

    p_b = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    p_s = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    p_c = np.asarray(pred_classes, dtype=np.int64).reshape(-1)

    if p_s.size > 0:
        keep_mask = p_s >= float(score_threshold)
        p_b = p_b[keep_mask]
        p_s = p_s[keep_mask]
        p_c = p_c[keep_mask]

    if p_s.size > 0:
        order = np.argsort(-p_s, kind="mergesort")
        p_b = p_b[order]
        p_s = p_s[order]
        p_c = p_c[order]

    iou_mat = compute_iou_matrix(p_b, gt_b)
    matched_gt = np.zeros((num_gt,), dtype=bool)

    counts = {"tp": 0, "cls": 0, "loc": 0, "fn": 0, "fp": 0}
    severity = {"cls": 0.0, "loc": 0.0, "fn": 0.0, "fp": 0.0}
    pred_records: list[dict[str, Any]] = []

    for i in range(p_b.shape[0]):
        box = [round(float(v), 2) for v in p_b[i]]
        score = float(p_s[i])
        cid = int(p_c[i])
        rec: dict[str, Any] = {
            "bbox": box,
            "class_id": cid,
            "class_name": _cname(cid),
            "score": round(score, 4),
        }

        if num_gt == 0:
            rec["error_type"] = "fp"
            rec["iou"] = 0.0
            counts["fp"] += 1
            severity["fp"] += score
            pred_records.append(rec)
            continue

        ious = iou_mat[i]
        same_cls_mask = gt_c == cid
        same_unmatched_mask = same_cls_mask & (~matched_gt)

        # 1. TP: same class, unmatched GT, IoU >= iou_fg
        if np.any(same_unmatched_mask):
            cand_ious = np.where(same_unmatched_mask, ious, -1.0)
            best_idx = int(np.argmax(cand_ious))
            best_iou = float(cand_ious[best_idx])
            if best_iou >= iou_fg:
                matched_gt[best_idx] = True
                rec["error_type"] = "tp"
                rec["iou"] = round(best_iou, 4)
                counts["tp"] += 1
                pred_records.append(rec)
                continue

        # 2. CLS: different class with IoU >= iou_fg
        diff_cls_mask = gt_c != cid
        if np.any(diff_cls_mask):
            cand_diff = np.where(diff_cls_mask, ious, -1.0)
            best_diff_idx = int(np.argmax(cand_diff))
            best_diff_iou = float(cand_diff[best_diff_idx])
            if best_diff_iou >= iou_fg:
                rec["error_type"] = "cls"
                rec["iou"] = round(best_diff_iou, 4)
                rec["matched_gt_class"] = _cname(int(gt_c[best_diff_idx]))
                counts["cls"] += 1
                severity["cls"] += score
                pred_records.append(rec)
                continue

        # 3. LOC: same class with iou_bg <= IoU < iou_fg
        if np.any(same_cls_mask):
            cand_same = np.where(same_cls_mask, ious, -1.0)
            best_same_idx = int(np.argmax(cand_same))
            best_same_iou = float(cand_same[best_same_idx])
            if iou_bg <= best_same_iou < iou_fg:
                rec["error_type"] = "loc"
                rec["iou"] = round(best_same_iou, 4)
                rec["matched_gt_box"] = [round(float(v), 2) for v in gt_b[best_same_idx]]
                counts["loc"] += 1
                severity["loc"] += score * (1.0 - best_same_iou)
                pred_records.append(rec)
                continue

        # 4. FP: background or duplicate match
        max_iou = float(np.max(ious)) if ious.size > 0 else 0.0
        rec["error_type"] = "fp"
        rec["iou"] = round(max_iou, 4)
        counts["fp"] += 1
        severity["fp"] += score
        pred_records.append(rec)

    # 5. FN: any GT box never matched by a TP prediction
    gt_records: list[dict[str, Any]] = []
    for g_idx in range(num_gt):
        missed = not bool(matched_gt[g_idx])
        if missed:
            counts["fn"] += 1
        g_cid = int(gt_c[g_idx])
        gt_records.append(
            {
                "bbox": [round(float(v), 2) for v in gt_b[g_idx]],
                "class_id": g_cid,
                "class_name": _cname(g_cid),
                "missed": missed,
            }
        )
    severity["fn"] = float(counts["fn"])

    primary_errors = [cat for cat in FAILURE_CATEGORIES if counts[cat] > 0]
    return {
        "counts": counts,
        "severity": severity,
        "primary_errors": primary_errors,
        "ground_truth": gt_records,
        "predictions": pred_records,
    }


def select_top_k_failures(
    image_analyses: list[dict[str, Any]],
    max_samples: int = 20,
) -> list[dict[str, Any]]:
    """Select up to `max_samples` unique images via balanced round-robin over `(cls, loc, fn, fp)`."""
    if max_samples <= 0 or not image_analyses:
        return []

    ranked_queues: dict[str, list[dict[str, Any]]] = {}
    for cat in FAILURE_CATEGORIES:
        with_err = [
            rec for rec in image_analyses if int(rec["counts"].get(cat, 0)) > 0
        ]
        with_err.sort(
            key=lambda r, c=cat: (
                float(r["severity"].get(c, 0.0)),
                int(r["counts"].get(c, 0)),
                -int(r["image_id"]),
            ),
            reverse=True,
        )
        ranked_queues[cat] = with_err

    selected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    cursors = {cat: 0 for cat in FAILURE_CATEGORIES}

    while len(selected) < max_samples:
        progressed = False
        for cat in FAILURE_CATEGORIES:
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


__all__ = [
    "FAILURE_CATEGORIES",
    "analyze_image_detections",
    "compute_iou_matrix",
    "select_top_k_failures",
]
