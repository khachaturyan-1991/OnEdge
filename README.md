# OnEdge

Cross-vendor edge AI model loader and benchmarking suite for AI models exported to different NPUs and edge runtimes.

## Features

- **Unified NPU / Runtime Loader**: Load and run inference through a single `LoadCore` interface across multiple hardware backends.
- **Benchmarking Suite**: Measure `latency` (mean, std, min/max, p50/p95/p99, FPS, pre/infer/post stage breakdown), `soak` (sustained FPS and throttling), and `accuracy` (e.g., COCO detection mAP via `pycocotools`).
- **Built-in Processing Pipelines**: Pre/post-processing for `yolov7`, `yolov7_onnx`, `yolov8`, `yolov8_pose`, `mobilenetv2`, or `empty`/`none` for raw tensor benchmarking.
- **Case-Specific Dependencies**: Install only the backend and task dependencies you need.

## Supported Backends

| Backend | Extensions | Runtime / SDK | PyPI Extra |
| --- | --- | --- | --- |
| ONNX Runtime | `.onnx` | `onnxruntime` | `onnx` |
| TFLite / LiteRT | `.tflite` | `ai_edge_litert` or `tflite_runtime` | `tflite` |
| Hailo | `.hef` | `hailo_platform` (HailoRT SDK) | Vendor SDK |
| DEEPX | `.dxnn` | `dx_engine` (DEEPX DX-RT SDK) | Vendor SDK |
| Qualcomm QAIRT / QNN | `.bin`, `.dlc`, `.so` | `qai_appbuilder` (Qualcomm QAIRT SDK) | Vendor SDK |

## Installation

Requires Python `>=3.11`.

Install the core package:

```bash
pip install -e .
```

Install case-specific extras depending on your target NPU/runtime and benchmark task:

```bash
# Benchmark COCO object detection with ONNX Runtime
pip install -e ".[coco,onnx]"

# Benchmark with TFLite / LiteRT
pip install -e ".[tflite,benchmark]"

# Detection pre/post-processing only (OpenCV, without PyTorch)
pip install -e ".[detection]"

# Classification pre/post-processing (OpenCV + PyTorch + torchvision)
pip install -e ".[classification]"

# Local workstation Web UI (install on host PC only, never required on edge boards)
pip install -e ".[ui]"

# Install all PyPI-available edge/benchmark dependencies
pip install -e ".[all]"
```

> **Note:** Vendor NPU backends (`hailo_platform`, `dx_engine`, `qai_appbuilder`) are distributed through their respective vendor SDKs rather than PyPI and must be installed in your environment separately. For Qualcomm QAIRT, set `QAIRT_SDK_ROOT` or `QNN_SDK_ROOT`.

## Quick Start

Run a benchmark using one of the configs in [`configs/`](configs):

```bash
onedge --config configs/yolov8_coco.yaml
```

Or run a COCO detection accuracy + latency + soak benchmark:

```bash
onedge --config configs/yolov7_coco.yaml
```

### CLI Options

```text
onedge --config <path> [--model <path>] [--modes <mode ...>] [--output-dir <dir>] [--no-progress]
```

- `--config`: Path to a YAML or JSON benchmark configuration file.
- `--model`: Override `model.path` from the config.
- `--modes`: Override `benchmark.modes` (e.g., `--modes latency soak accuracy`).
- `--output-dir`: Override `output.dir` where `<run_id>/report.json` is written.
- `--no-progress`: Disable `tqdm` progress bars.

## Local Workstation Web UI (`ui/`)

Run the companion Web UI on your **local PC** to connect to a remote NPU board over SSH and stream commands executed inside the board's `OnEdge` directory.

### Option 1: Docker Container (Recommended — no virtual environment required)

```bash
docker compose up -d --build ui
```

Open `http://127.0.0.1:8080` in your browser. Stop with `docker compose down`.

### Option 2: Direct Python

```bash
pip install -e ".[ui]"
python -m ui.app
```

By default, the UI is bound to `http://127.0.0.1:8080` (override with `ONEDGE_BIND_ADDRESS` / `ONEDGE_PORT` or `--host` / `--port`; non-loopback binding requires `ONEDGE_AUTH_TOKEN`).

## Project Structure

```text
OnEdge/
├── main.py                  # CLI entrypoint (`onedge`)
├── configs/                 # Example YAML benchmark configurations
├── loader/                  # Model loading core, registry, and NPU/runtime backends
│   ├── load_core.py
│   ├── registry.py
│   └── backends/            # onnx, tflite, hailo, deepx, qualcomm
├── processing/              # Pre/post-processing pipelines & registry
├── benchmark/               # BenchmarkCore, config, runner, drift, report, datasets, tasks
│   └── tasks/
│       └── detection_coco.py
├── telemetry/               # Telemetry collector interface & registry
├── ui/                      # Local workstation SSH Web UI (companion to ToEdge)
│   ├── ssh_client.py        # Reusable Paramiko SSHSession & streaming buffer
│   ├── app.py               # NiceGUI web server (`python -m ui.app`)
│   ├── components.py        # Shared header, theme injection, and log helpers
│   ├── tokens.css           # Modern Dark Tactile design tokens
│   └── style.css            # Tactile cards, recessed fields, and console styles
└── tests/                   # Unit tests
```

## Running Tests

```bash
python -m unittest discover -s tests
```
