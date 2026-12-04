# OnEdge

Cross-vendor edge AI model loader and benchmarking suite for AI models exported to different NPUs and edge runtimes.

## Features

- **Unified NPU / Runtime Loader**: Load and run inference through a single `LoadCore` interface across multiple hardware backends.
- **Benchmarking Suite**: Measure `latency` (mean, std, min/max, p50/p95/p99, FPS, pre/infer/post stage breakdown), `soak` (sustained FPS and throttling), and `accuracy` (e.g., COCO detection mAP via `pycocotools`).
- **Built-in Processing Pipelines**: Pre/post-processing for `yolov7`, `yolov7_onnx`, `yolov8`, `yolov8_pose`, `hailo_nms`, `mobilenetv2`, or `empty`/`none` for raw tensor benchmarking.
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

Run the companion Web UI on your **local PC** to connect to a remote NPU board over SSH, auto-sync the OnEdge runtime (no `git clone` needed on the board), run benchmarks with live progress and FPS telemetry, and pull reports back automatically.

### 1. Start the UI

#### Option A: Docker Container (Recommended — no virtual environment required)

```bash
docker compose up -d --build ui
```

Open `http://127.0.0.1:8080` in your browser. Restart after local UI edits with `docker compose restart ui`, and stop with `docker compose down`.

#### Option B: Direct Python

```bash
pip install -e ".[ui]"
python -m ui.app
```

By default, the UI binds to `http://127.0.0.1:8080` (override with `ONEDGE_BIND_ADDRESS` / `ONEDGE_PORT` or `--host` / `--port`; non-loopback binding requires `ONEDGE_AUTH_TOKEN`).

### 2. Connect to Your NPU Board

1. In **Target Board Connection**, enter your board's **SSH Target** (e.g., `root@172.16.37.233` or IP + Username/Port) and optional **Password** or **SSH Key Path** (`~/.ssh` is mounted read-only into the Docker container).
2. Leave **Remote Path** as `~/.onedge_runner` (or set a custom path) and click **Connect**.
3. On connect, OnEdge automatically:
   - Creates the remote workspace directory if missing.
   - Packs and uploads only the lightweight runtime files (`main.py`, `pyproject.toml`, `loader/`, `processing/`, `telemetry/`, `benchmark/`, `configs/`) over SFTP when missing or changed.
   - Creates `.venv` with `--system-site-packages` (keeping system-installed vendor SDKs like `hailo_platform`, `dx_engine`, and `tflite_runtime` visible) and installs OnEdge.
   - Displays sync status (`Synced: <hash>` / `Up to date`) and environment status (`env: .venv` or `env: python3`).
4. Use **Re-Sync** anytime to push local code edits to the board without disconnecting, or **Setup Env** to re-run `.venv` initialization.

### 3. Run a Benchmark & Retrieve Reports

1. In **Benchmark Runner**, select a preset from **Preset Config (`configs/*.yaml`)** or click **Upload YAML** to load a `.yaml`/`.yml` file.
2. Inspect or tweak the YAML directly in the **Active Benchmark YAML** editor (model path, modes, `soak_duration_s`, dataset paths, etc.).
3. Click **Run Benchmark**:
   - Uploads the editor's YAML to `<remote_path>/.onedge_active_config.yaml`.
   - Probes required packages for that config (e.g., `pycocotools` and `cv2` for `coco_detection`) and lazily installs only what is missing into `.venv`.
   - Streams live stage status (`Warmup`, `Latency`, `Soak`, `Accuracy`), progress bar (`0%` → `100%`), **Live FPS**, **Temp (°C)**, and **Power (W)** via `--stream-json`.
   - On completion, automatically downloads `report.json` (and `resolved_config.yaml` if present) over SFTP into local `./results/<run_id>/` and shows a summary card.
4. Click **Stop** at any time to send `SIGINT` and release the NPU handle cleanly.

### 4. Remote Console

Use **Remote Execution & Terminal Log** at the bottom to run ad-hoc shell commands inside the board's synced workspace (with `Up`/`Down` command history, **Cancel**, and **Clear Log**).

### Optional Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `ONEDGE_BIND_ADDRESS` | `127.0.0.1` | Host interface to bind |
| `ONEDGE_PORT` | `8080` | Web UI port |
| `ONEDGE_AUTH_TOKEN` | *(empty)* | Required if binding beyond loopback |
| `ONEDGE_SSH_HOST` | *(empty)* | Pre-fill SSH host/target |
| `ONEDGE_SSH_PORT` | `22` | Pre-fill SSH port |
| `ONEDGE_SSH_USER` | `root` | Pre-fill SSH username |
| `ONEDGE_REMOTE_DIR` | `~/.onedge_runner` | Default remote workspace path |

## Project Structure

```text
OnEdge/
├── main.py                  # CLI entrypoint (`onedge`, supports `--stream-json`)
├── Dockerfile.ui            # Lightweight container image for the local Web UI
├── compose.yaml             # Docker Compose service for `ui`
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
│   ├── ssh_client.py        # Paramiko SSHSession, SFTP transfer, auto-sync & env setup
│   ├── sync.py              # Stdlib runtime packager & SHA-256 change detection
│   ├── deps.py              # Config-driven optional dependency resolver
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
