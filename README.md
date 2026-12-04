# RoundWatch: Real-Time Roundabout Monitoring and Rule Compliance System

An intelligent roadside monitoring architecture combining edge-based vehicle detection (YOLO), Multi-Object Tracking under occlusions (BoT-SORT), neural network trajectory compliance analysis (Portuguese Highway Code), and Augmented Reality (AR) visual overlays.

---

## 1. Configure External Tools

External tool locations are machine-specific and belong in a local `.env` file,
not in the source code. Copy the example and edit the paths for your machine:

```powershell
Copy-Item .env.example .env
```

Set `CARLA_ROOT` to the CARLA directory containing `CarlaUE4.exe` and its
`Co-Simulation\Sumo` folder, and `SUMO_HOME` to the SUMO installation directory
containing `tools` and `bin`. `PYTHON_EXE` selects the interpreter used by the
Windows launchers; it defaults to `python` on `PATH`. `SUMO_BINARY` is optional
and only needed if SUMO's executable is not at the standard location under
`SUMO_HOME`.

Use unquoted `KEY=VALUE` entries in `.env`, including for paths with spaces.
Existing process environment variables take precedence over values in the file.
Python scripts load `.env` automatically, and the batch launchers read it as well.
The local `.env` is ignored by Git; do not commit machine-specific paths.

Repository-owned files such as maps and route configs remain relative to the
repository and do not need per-machine configuration. Model weights go in
`models/` (`yolo11s.pt` etc.; Ultralytics downloads missing official weights
there). Everything the code generates (recordings, datasets, pipeline output,
Ultralytics runs) goes under the git-ignored `work/` folder; the locations are
defined once in `roundwatch/paths.py`.

## 2. Toolchain

| Component | Installed Version | Location |
| :--- | :--- | :--- |
| **Python** | Python 3.10 (CARLA's Python API is built for 3.10) | Select with `PYTHON_EXE` or the active environment |
| **CARLA Simulator** | 0.9.15 | `CARLA_ROOT` in `.env` |
| **CARLA Python API** | Matching CARLA version | Installed in the selected Python environment (`import carla`) |
| **Eclipse SUMO** | 1.28.0+ | `SUMO_HOME` in `.env` |
| **SUMO Python API** | Matching SUMO version | Installed in the selected Python environment |
| **Town03 SUMO Map** | `Town03.net.xml` | `assets\sumo\Town03.net.xml` |

Install the `roundwatch` package once into that environment (editable, so code changes apply
immediately). `--no-deps` keeps pip from replacing the CUDA build of torch; the dependencies
are listed in `requirements.txt`.
```powershell
python -m pip install -e . --no-deps
```
Entry points then run as modules from the repository root, e.g. `python -m roundwatch.pipeline`.

| Folder | Contents |
| :--- | :--- |
| `roundwatch/` | The package: `simulation/`, `perception/`, `compliance/`, `visualization/`, `bench/` (benchmarks), entry points `pipeline.py` and `live.py` |
| `assets/` | Tracked inputs: `configs/`, `sumo/` (maps), `scenarios/` (benchmark traffic) |
| `tools/` | Standalone utilities: map builder, homography calibration, CARLA checks, `.bat` helpers |
| `tests/` | pytest suite (no CARLA or SUMO needed) |
| `models/` | Model weights (git-ignored) |
| `work/` | Everything generated (git-ignored) |

---

## 3. How to Launch & Verify Simulation

### Step 1: Launch CARLA Simulator
Run the launcher script:
```powershell
.\tools\start_carla.bat
```
The launcher reads `CARLA_ROOT` from `.env`.

### Step 2: Test CARLA Connection
In PowerShell:
```powershell
python tools/check_carla_connection.py
```

### Step 3: Run Unit Tests
```powershell
python -m pytest -v
```

## 4. YOLO Detection Accuracy Benchmark

With CARLA running (`.\tools\start_carla.bat`), capture 60 seconds of
CARLA/SUMO traffic and export south-camera datasets with simulator-generated
YOLO labels:

```powershell
.\record_benchmark.bat --name clear_noon_01 --fps 1 5 20
```

Options: `--duration` (seconds, default 60), `--fps` (one or more sampling
rates, default 1), `--camera north`, `--save-masks` (keep segmentation PNGs),
`--weather` (CARLA preset such as `HardRainNoon`, or `Storm` / `Fog`), `--shake`
(camera sway in degrees).
`--name` defaults to the current date and time; an existing non-empty name is
refused, so earlier recordings are never overwritten.

The recording is saved under `work/recordings/<name>`; sampled images, labels,
and `dataset.yaml` are written under `work/yolo_benchmark/<name>/val_<N>fps`.
The labels use COCO
class IDs (car `2`, motorcycle `3`, bus `5`, truck `7`) to match pretrained
YOLOv8 weights.

Labels come from an instance-segmentation camera mounted next to each RGB
camera. It renders the same simulation tick, and its images are only used to
compute labels, never shown to YOLO. Each box covers exactly the visible
pixels of one vehicle. Vehicles that are hidden (e.g. behind the central
monument) or have fewer than 25 visible pixels get no label. The recorder
waits for the images of the exact tick whose vehicle poses it logs, so boxes
and frames stay aligned. Pass `save_instance_masks=True` to
`CarlaSumoCoSimulationRecorder` to also keep the segmentation frames as PNGs.

Older recordings only have projected 3D-box hulls, which are loose, can lag the
video by a tick, and include hidden vehicles. For those, the exporter
automatically fits each box to the visible vehicle pixels (background
subtraction against the median frame of the static camera) and drops labels
with no visible pixels. `--refine` / `--no-refine` on
`python -m roundwatch.bench.yolo.export` force either behaviour.

### Running the benchmark

Validate every exported dataset of a recording (GPU if available). By default
the benchmark compares `yolov8n`, `yolov8s`, `yolo11n` and `yolo11s` at
1920 px; missing official weights are downloaded to `models/`.

```powershell
python -m roundwatch.bench.yolo.validate work/yolo_benchmark/clear_noon_02
python -m roundwatch.bench.yolo.validate work/yolo_benchmark/clear_noon_02/val_5fps --models yolov8s yolo11s --imgsz 640 1280 1920
```

Results (per-run plots, `summary.json`, and `summary.md` with a per-run table
and a model-comparison table) are written to `work/runs/benchmark/<name>/`.
