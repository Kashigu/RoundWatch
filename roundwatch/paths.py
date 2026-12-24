"""Where RoundWatch's files live, plus .env loading for per-machine engine paths."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# Tracked inputs: never written by the code (except the generators in tools/ and the scenario compiler).
ASSETS_DIR = PROJECT_ROOT / "assets"
CONFIGS_DIR = ASSETS_DIR / "configs"                # botsort.yaml, default.yaml, homographies
SUMO_DIR = ASSETS_DIR / "sumo"                      # SUMO networks / routes / OpenDRIVE of each map
SCENARIOS_DIR = ASSETS_DIR / "scenarios"            # benchmark traffic scenarios (+ compiled per map)
BOTSORT_CFG = CONFIGS_DIR / "botsort.yaml"

# Recordings and datasets worth keeping: git-ignored, but slow to make again. New datasets go here.
DATA_DIR = PROJECT_ROOT / "data"
BLINKER_RECORDINGS_DIR = DATA_DIR / "blinkers" / "recordings"  # same traffic with and without blinkers
BLINKER_DATASET_DIR = DATA_DIR / "blinkers" / "dataset"        # lit / unlit crops, one folder per recording

# Everything under WORK_DIR is generated and git-ignored: deleting it loses nothing that cannot
# be re-created.
MODELS_DIR = PROJECT_ROOT / "models"                # YOLO + classifier weights (*.pt git-ignored)
WORK_DIR = PROJECT_ROOT / "work"
RECORDINGS_DIR = WORK_DIR / "recordings"            # co-simulation videos + ground truth
EVAL_DIR = WORK_DIR / "eval"                        # record_tracking_dataset.py clips, benchmark recordings
YOLO_BENCHMARK_DIR = WORK_DIR / "yolo_benchmark"    # exported YOLO validation sets
YOLO_DATASET_DIR = WORK_DIR / "yolo_carla"          # exported YOLO training sets
MOCK_DIR = WORK_DIR / "mock"                        # MockRoundaboutGenerator output
OUTPUT_DIR = WORK_DIR / "output"                    # pipeline results, AR video, infraction evidence
RUNS_DIR = WORK_DIR / "runs"                        # Ultralytics validation output
DEBUG_DIR = WORK_DIR / "debug"                      # debug images (lane map views, ...)


def project_file(path: str | Path) -> Path:
    """``path`` as given if absolute, else resolved from the repository root (not the cwd)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def model_path(name: str | Path) -> Path:
    """Weights file for ``name``.

    A bare name ("yolo11s.pt" or "yolo11s") is looked up in models/; a path with a folder is
    used as given, relative paths resolved from the repository root.
    """
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(".pt")
    if path.parent == Path("."):
        return MODELS_DIR / path.name
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_dotenv(path: Path = ENV_FILE) -> None:
    """Load KEY=VALUE entries without overriding variables already in the environment."""
    if not path.is_file():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid .env entry at {path}:{line_number}; expected KEY=VALUE")

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key.isidentifier():
            raise ValueError(f"Invalid environment variable name at {path}:{line_number}: {key!r}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def configured_path(name: str, default: str | Path | None = None) -> Path:
    """Return a configured path, resolving relative values from the repository root."""
    value = os.environ.get(name)
    if not value:
        if default is not None:
            value = str(default)
    if not value:
        raise RuntimeError(
            f"{name} is not configured. Copy .env.example to .env and set {name}, "
            "or define it in the process environment."
        )

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def configure_sumo_environment() -> Path:
    """Expose the configured SUMO installation and executable to the CARLA bridge."""
    sumo_home = configured_path("SUMO_HOME")
    binary = sumo_binary()
    os.environ["SUMO_HOME"] = str(sumo_home)
    os.environ["SUMO_BINARY"] = str(binary)
    os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ.get("PATH", "")
    return sumo_home


def sumo_binary() -> Path:
    """Return SUMO_BINARY when set, otherwise the platform's standard SUMO executable."""
    if os.environ.get("SUMO_BINARY"):
        return configured_path("SUMO_BINARY")
    return configured_path("SUMO_HOME") / "bin" / ("sumo.exe" if os.name == "nt" else "sumo")


load_dotenv()
