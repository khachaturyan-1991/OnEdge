"""Config-driven dependency resolver for remote OnEdge benchmark execution."""

from __future__ import annotations

from typing import Any

import yaml

CORE_IMPORTS: tuple[tuple[str, str | None], ...] = (
    ("yaml", None),
    ("numpy", None),
    ("tqdm", None),
)


def resolve_required_deps(yaml_text: str) -> dict[str, Any]:
    """Parse a benchmark YAML string and return required `(module_name, pip_spec)` tuples."""
    parsed = yaml.safe_load(yaml_text) if isinstance(yaml_text, str) else None
    cfg: dict[str, Any] = parsed if isinstance(parsed, dict) else {}

    seen_modules: set[str] = set()
    imports: list[tuple[str, str | None]] = []

    def _add(module_name: str, pip_spec: str | None) -> None:
        if module_name in seen_modules:
            return
        seen_modules.add(module_name)
        imports.append((module_name, pip_spec))

    for mod, spec in CORE_IMPORTS:
        _add(mod, spec)

    dataset_cfg = cfg.get("dataset") if isinstance(cfg.get("dataset"), dict) else {}
    dataset_format = str(dataset_cfg.get("format") or "").strip().lower()
    if dataset_format == "coco_detection":
        _add("pycocotools", ".[coco]")
        _add("cv2", "opencv-python-headless")
    elif dataset_format == "market_reid":
        _add("cv2", "opencv-python-headless")

    processing_cfg = cfg.get("processing") if isinstance(cfg.get("processing"), dict) else {}
    processing_name = str(processing_cfg.get("name") or "").strip().lower()
    if processing_name and processing_name not in ("none", "empty"):
        _add("cv2", "opencv-python-headless")

    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    model_backend = str(model_cfg.get("backend") or "").strip().lower()
    model_path = str(model_cfg.get("path") or "").strip().lower()
    if model_backend == "onnx" or model_path.endswith(".onnx"):
        _add("onnxruntime", ".[onnx]")

    extras: list[str] = []
    packages: list[str] = []
    for _mod, spec in imports:
        if not spec:
            continue
        if spec.startswith(".[") and spec.endswith("]"):
            for extra in spec[2:-1].split(","):
                cleaned = extra.strip()
                if cleaned and cleaned not in extras:
                    extras.append(cleaned)
        elif spec not in packages:
            packages.append(spec)

    return {
        "imports": imports,
        "extras": extras,
        "packages": packages,
    }


__all__ = ["CORE_IMPORTS", "resolve_required_deps"]
