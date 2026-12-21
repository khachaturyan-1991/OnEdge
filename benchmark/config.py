from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

_VALID_MODES = frozenset({"latency", "soak", "accuracy"})


@dataclass(frozen=True)
class ModelConfig:
    """Model artifact and backend loading configuration."""

    path: str
    backend: str | None = None
    input_layout: str | None = None
    target_input_layout: str | None = None
    output_order: list[str] | None = None
    backend_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DelegateConfig:
    """Optional hardware delegate and interpreter threading configuration."""

    path: str | list[str] | None = None
    options: dict[str, Any] = field(default_factory=dict)
    num_threads: int | None = None


@dataclass(frozen=True)
class ProcessingConfig:
    """Preprocessing/postprocessing pipeline configuration."""

    name: str = "none"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset configuration for accuracy or real-input benchmarking."""

    format: str = "synthetic"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkSettings:
    """Execution settings for warmup, latency, and soak modes."""

    modes: list[str]
    warmup_runs: int = 20
    latency_runs: int = 100
    soak_duration_s: float = 60.0
    seed: int = 42
    show_progress: bool = True


@dataclass(frozen=True)
class TelemetryConfig:
    """Hardware telemetry collection configuration."""

    enabled: bool = True
    source: str = "auto"
    interval_ms: int = 500


@dataclass(frozen=True)
class OutputConfig:
    """Output directory configuration."""

    dir: str = "./results"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Top-level typed benchmark configuration."""

    run_name: str
    model: ModelConfig
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    dataset: DatasetConfig | None = None
    benchmark: BenchmarkSettings = field(
        default_factory=lambda: BenchmarkSettings(modes=["latency", "soak"])
    )
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    delegate: DelegateConfig | None = None


def _parse_yaml_scalar(token: str) -> Any:
    text = token.strip()
    if text in ("null", "Null", "NULL", "~", ""):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in inner.split(",")]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for pair in inner.split(","):
            k, v = pair.split(":", 1)
            out[str(_parse_yaml_scalar(k))] = _parse_yaml_scalar(v)
        return out
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_yaml_fallback(text: str) -> dict[str, Any]:
    """Minimal YAML subset parser used when PyYAML is not installed."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    def parse_block(idx: int, expected_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        if tokens[idx][1].startswith("- "):
            items: list[Any] = []
            while idx < len(tokens) and tokens[idx][0] == expected_indent:
                content = tokens[idx][1]
                if not content.startswith("- "):
                    break
                rest = content[2:].strip()
                if not rest:
                    child, idx = parse_block(idx + 1, tokens[idx + 1][0])
                    items.append(child)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                    k, v = rest.split(":", 1)
                    entry: dict[str, Any] = {}
                    if v.strip():
                        entry[k.strip()] = _parse_yaml_scalar(v)
                        idx += 1
                    else:
                        child, idx = parse_block(idx + 1, tokens[idx + 1][0])
                        entry[k.strip()] = child
                    if idx < len(tokens) and tokens[idx][0] > expected_indent:
                        more, idx = parse_block(idx, tokens[idx][0])
                        if isinstance(more, dict):
                            entry.update(more)
                    items.append(entry)
                else:
                    items.append(_parse_yaml_scalar(rest))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens) and tokens[idx][0] == expected_indent:
            content = tokens[idx][1]
            if content.startswith("- ") or ":" not in content:
                break
            k, v = content.split(":", 1)
            key = k.strip()
            val_str = v.strip()
            idx += 1
            if val_str:
                mapping[key] = _parse_yaml_scalar(val_str)
            elif idx < len(tokens) and tokens[idx][0] > expected_indent:
                child, idx = parse_block(idx, tokens[idx][0])
                mapping[key] = child
            else:
                mapping[key] = {}
        return mapping, idx

    if not tokens:
        return {}
    result, _ = parse_block(0, tokens[0][0])
    if not isinstance(result, dict):
        raise ValueError("Top-level YAML config must be a mapping")
    return result


def _load_yaml_text(text: str) -> dict[str, Any]:
    try:
        import yaml

        loaded = yaml.safe_load(text)
    except ImportError:
        loaded = _parse_yaml_fallback(text)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError("Top-level benchmark config must be a mapping")
    return loaded


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Invalid {field_name} {value!r}: expected int")
    return value


def _require_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {field_name} {value!r}: expected number")
    return float(value)


def _normalize_modes(raw_modes: Any) -> list[str]:
    if isinstance(raw_modes, str):
        items = [part.strip() for part in raw_modes.split(",") if part.strip()]
    elif isinstance(raw_modes, (list, tuple)):
        items = list(raw_modes)
    else:
        raise ValueError(
            f"Invalid benchmark.modes {raw_modes!r}: expected list of mode names"
        )

    if not items:
        raise ValueError("benchmark.modes must not be empty")

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid mode entry {item!r}: expected string")
        mode = item.strip().lower()
        if mode not in _VALID_MODES:
            allowed = ", ".join(sorted(_VALID_MODES))
            raise ValueError(
                f"Unsupported benchmark mode {item!r}. Allowed modes: {allowed}"
            )
        if mode not in seen:
            normalized.append(mode)
            seen.add(mode)
    return normalized


def _resolve_model_path(raw_path: str, base_dir: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    from_base = base_dir / candidate
    if from_base.exists() or not candidate.exists():
        return str(from_base.resolve())
    return str(candidate.resolve())


def _parse_delegate_config(raw_delegate: Any) -> DelegateConfig | None:
    if raw_delegate is None:
        return None
    if not isinstance(raw_delegate, dict):
        raise ValueError("delegate must be a mapping when provided")

    raw_path = raw_delegate.get("path")
    parsed_path: str | list[str] | None = None
    if raw_path is not None:
        if isinstance(raw_path, str):
            if not raw_path.strip():
                raise ValueError("delegate.path must be a non-empty string")
            parsed_path = raw_path.strip()
        elif isinstance(raw_path, (list, tuple)) and len(raw_path) > 0:
            items: list[str] = []
            for item in raw_path:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"Invalid delegate.path entry {item!r}: expected non-empty string"
                    )
                items.append(item.strip())
            parsed_path = items
        else:
            raise ValueError(
                f"Invalid delegate.path {raw_path!r}: expected str or non-empty list[str]"
            )

    raw_options = raw_delegate.get("options")
    if raw_options is None:
        parsed_options: dict[str, Any] = {}
    elif isinstance(raw_options, dict):
        parsed_options = dict(raw_options)
    else:
        raise ValueError("delegate.options must be a mapping")

    raw_threads = raw_delegate.get("num_threads")
    parsed_threads: int | None = None
    if raw_threads is not None:
        parsed_threads = _require_int(raw_threads, "delegate.num_threads")
        if parsed_threads <= 0:
            raise ValueError(
                f"delegate.num_threads must be > 0, got {parsed_threads}"
            )

    return DelegateConfig(
        path=parsed_path,
        options=parsed_options,
        num_threads=parsed_threads,
    )


def load_benchmark_config(
    source: str | Path | dict[str, Any] | BenchmarkConfig,
    overrides: dict[str, Any] | None = None,
) -> BenchmarkConfig:
    """Load, resolve, and validate a BenchmarkConfig from YAML, JSON, dict, or object."""
    overrides = dict(overrides or {})
    default_run_name = "benchmark"
    base_dir = Path.cwd()
    model_path_overridden = overrides.get("model_path") is not None

    if isinstance(source, BenchmarkConfig):
        raw = asdict(source)
        default_run_name = source.run_name
    elif isinstance(source, dict):
        raw = dict(source)
    elif isinstance(source, (str, Path)):
        src_path = Path(source)
        if not src_path.is_file():
            raise FileNotFoundError(f"Benchmark config file not found: {src_path}")
        default_run_name = src_path.stem
        base_dir = src_path.resolve().parent
        suffix = src_path.suffix.lower()
        text = src_path.read_text(encoding="utf-8")
        if suffix in (".yaml", ".yml"):
            raw = _load_yaml_text(text)
        elif suffix == ".json":
            loaded = json.loads(text)
            if not isinstance(loaded, dict):
                raise ValueError("Top-level benchmark config must be a JSON object")
            raw = loaded
        else:
            raise ValueError(
                f"Unsupported config extension {suffix!r}: expected .yaml, .yml, or .json"
            )
    else:
        raise TypeError(
            f"Unsupported config source type: {type(source).__name__}"
        )

    raw_model = dict(raw.get("model") or {})
    if model_path_overridden:
        raw_model["path"] = overrides["model_path"]
    model_path = raw_model.get("path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("model.path must be a non-empty string")
    resolved_model_path = (
        str(Path(model_path).resolve())
        if model_path_overridden and not Path(model_path).is_absolute()
        else _resolve_model_path(model_path.strip(), base_dir)
    )

    output_order = raw_model.get("output_order")
    if output_order is not None:
        if not isinstance(output_order, (list, tuple)) or not all(
            isinstance(item, str) for item in output_order
        ):
            raise ValueError("model.output_order must be a list of strings")
        output_order = list(output_order)

    backend_options = raw_model.get("backend_options") or {}
    if not isinstance(backend_options, dict):
        raise ValueError("model.backend_options must be a mapping")

    model_cfg = ModelConfig(
        path=resolved_model_path,
        backend=raw_model.get("backend"),
        input_layout=raw_model.get("input_layout"),
        target_input_layout=raw_model.get("target_input_layout"),
        output_order=output_order,
        backend_options=dict(backend_options),
    )

    delegate_cfg = _parse_delegate_config(raw.get("delegate"))

    raw_proc = dict(raw.get("processing") or {})
    proc_name = raw_proc.get("name", "none")
    if not isinstance(proc_name, str) or not proc_name.strip():
        raise ValueError("processing.name must be a non-empty string")
    proc_params = raw_proc.get("params") or {}
    if not isinstance(proc_params, dict):
        raise ValueError("processing.params must be a mapping")
    proc_cfg = ProcessingConfig(name=proc_name.strip(), params=dict(proc_params))

    raw_dataset = raw.get("dataset")
    dataset_cfg: DatasetConfig | None = None
    if raw_dataset is not None:
        if not isinstance(raw_dataset, dict):
            raise ValueError("dataset must be a mapping when provided")
        ds_format = raw_dataset.get("format", "synthetic")
        if not isinstance(ds_format, str) or not ds_format.strip():
            raise ValueError("dataset.format must be a non-empty string")
        ds_params = dict(raw_dataset.get("params") or {})
        for key, val in raw_dataset.items():
            if key not in ("format", "params"):
                ds_params.setdefault(key, val)
        dataset_cfg = DatasetConfig(format=ds_format.strip(), params=ds_params)

    raw_bench = dict(raw.get("benchmark") or {})
    if overrides.get("modes") is not None:
        raw_modes = overrides["modes"]
    else:
        raw_modes = raw_bench.get("modes")

    if raw_modes is None:
        if dataset_cfg is None or dataset_cfg.format.lower() == "synthetic":
            modes = ["latency", "soak"]
        else:
            modes = ["latency", "soak", "accuracy"]
    else:
        modes = _normalize_modes(raw_modes)

    warmup_runs = _require_int(raw_bench.get("warmup_runs", 20), "benchmark.warmup_runs")
    latency_runs = _require_int(raw_bench.get("latency_runs", 100), "benchmark.latency_runs")
    soak_duration_s = _require_number(
        raw_bench.get("soak_duration_s", 60.0), "benchmark.soak_duration_s"
    )
    seed = _require_int(raw_bench.get("seed", 42), "benchmark.seed")
    show_progress = (
        overrides["show_progress"]
        if overrides.get("show_progress") is not None
        else raw_bench.get("show_progress", True)
    )
    if not isinstance(show_progress, bool):
        raise ValueError(
            f"benchmark.show_progress must be bool, got {show_progress!r}"
        )

    if warmup_runs < 0:
        raise ValueError(f"benchmark.warmup_runs must be >= 0, got {warmup_runs}")
    if "latency" in modes and latency_runs <= 0:
        raise ValueError(
            f"benchmark.latency_runs must be > 0 when 'latency' mode is enabled, got {latency_runs}"
        )
    if latency_runs < 0:
        raise ValueError(f"benchmark.latency_runs must be >= 0, got {latency_runs}")
    if "soak" in modes and soak_duration_s <= 0:
        raise ValueError(
            f"benchmark.soak_duration_s must be > 0 when 'soak' mode is enabled, got {soak_duration_s}"
        )
    if soak_duration_s < 0:
        raise ValueError(f"benchmark.soak_duration_s must be >= 0, got {soak_duration_s}")

    bench_settings = BenchmarkSettings(
        modes=modes,
        warmup_runs=warmup_runs,
        latency_runs=latency_runs,
        soak_duration_s=soak_duration_s,
        seed=seed,
        show_progress=show_progress,
    )

    raw_tel = dict(raw.get("telemetry") or {})
    tel_enabled = raw_tel.get("enabled", True)
    if not isinstance(tel_enabled, bool):
        raise ValueError(f"telemetry.enabled must be bool, got {tel_enabled!r}")
    tel_source = raw_tel.get("source", "auto")
    if not isinstance(tel_source, str) or not tel_source.strip():
        raise ValueError("telemetry.source must be a non-empty string")
    tel_interval = _require_int(
        raw_tel.get("interval_ms", 500), "telemetry.interval_ms"
    )
    if tel_interval <= 0:
        raise ValueError(f"telemetry.interval_ms must be > 0, got {tel_interval}")

    tel_cfg = TelemetryConfig(
        enabled=tel_enabled,
        source=tel_source.strip(),
        interval_ms=tel_interval,
    )

    raw_out = dict(raw.get("output") or {})
    out_dir = (
        overrides["output_dir"]
        if overrides.get("output_dir") is not None
        else raw_out.get("dir", "./results")
    )
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("output.dir must be a non-empty string")
    out_cfg = OutputConfig(dir=out_dir.strip())

    run_name = raw.get("run_name") or raw.get("name") or default_run_name
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError("run_name must be a non-empty string")

    return BenchmarkConfig(
        run_name=run_name.strip(),
        model=model_cfg,
        processing=proc_cfg,
        dataset=dataset_cfg,
        benchmark=bench_settings,
        telemetry=tel_cfg,
        output=out_cfg,
        delegate=delegate_cfg,
    )
