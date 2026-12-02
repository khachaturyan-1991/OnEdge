from __future__ import annotations

import numpy as np


def compute_tensor_drift(
    reference: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, float]:
    """Compute numerical drift metrics between a reference tensor and a candidate tensor."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cand = np.asarray(candidate, dtype=np.float64).ravel()
    if ref.shape != cand.shape:
        raise ValueError(
            f"Cannot compare tensors with different element counts: "
            f"{reference.shape} vs {candidate.shape}"
        )

    diff = ref - cand
    mse = float(np.mean(diff * diff)) if ref.size else 0.0
    max_abs = float(np.max(np.abs(diff))) if ref.size else 0.0

    ref_norm = float(np.linalg.norm(ref))
    cand_norm = float(np.linalg.norm(cand))
    if ref_norm == 0.0 and cand_norm == 0.0:
        cosine = 1.0
    elif ref_norm == 0.0 or cand_norm == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.dot(ref, cand) / (ref_norm * cand_norm))

    return {
        "mse": mse,
        "max_abs_diff": max_abs,
        "cosine_similarity": cosine,
    }
