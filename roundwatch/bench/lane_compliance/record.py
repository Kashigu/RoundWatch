"""Record a scenario on a map in CARLA + SUMO (benchmark 1 data).

Steps:
    1. translate the scenario for the map (sumo_maps.compile_scenario)
    2. dry-run it in SUMO alone -> realized label of every vehicle over its whole trip
    3. make sure CARLA is running; if not, start it with tools\start_carla.bat
    4. record with roundwatch/simulation/record_dataset.py (frames, exact boxes, positions, SUMO lanes)
    5. copy the scenario and its compiled files into the recording, so it is self-contained

Output: work/eval/<scenario>__<map>__<weather>/ (git-ignored)
    south/, north/, gt.jsonl, meta.json      from the recorder
    scenario/                                vehicles.csv, scenario.json, <map>/ (routes, cfg,
                                             compiled.json, dry_run.json = realized labels)
    recording.json                           what was recorded, how, and when

Usage:
    python -m roundwatch.bench.lane_compliance.record --scenario s101 --map roundabout_2lane
    python -m roundwatch.bench.lane_compliance.record --scenario s101 --map town03 --weather HardRainNoon --cameras south
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

from roundwatch.bench.lane_compliance.dry_run import dry_run
from roundwatch.bench.lane_compliance.scenario import load_scenario, scenario_dir
from roundwatch.bench.lane_compliance.sumo_maps import compile_scenario, get_adapter, validate_adapter
from roundwatch.paths import EVAL_DIR, PROJECT_ROOT

CARLA_HOST, CARLA_PORT = "127.0.0.1", 2000
START_CARLA_BAT = PROJECT_ROOT / "tools" / "start_carla.bat"
RECORDER_MODULE = "roundwatch.simulation.record_dataset"


def carla_port_open(host: str = CARLA_HOST, port: int = CARLA_PORT, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def carla_ready(host: str = CARLA_HOST, port: int = CARLA_PORT) -> bool:
    """CARLA answers world requests (the port opens before the map has loaded)."""
    if not carla_port_open(host, port):
        return False
    try:
        import carla  # noqa: WPS433

        client = carla.Client(host, port)
        client.set_timeout(5.0)
        client.get_world().get_map()
        return True
    except Exception:  # noqa: BLE001 - any failure means "not ready yet"
        return False


def ensure_carla(start: bool, wait_s: float = 300.0) -> None:
    if carla_ready():
        print("[record] CARLA is running")
        return
    if not start:
        raise SystemExit("CARLA is not running; start it (tools\\start_carla.bat) or drop --no-start-carla")
    print(f"[record] starting CARLA via {START_CARLA_BAT.name} ...")
    # The .bat only launches CarlaUE4.exe in the background and returns.
    subprocess.run(["cmd", "/c", str(START_CARLA_BAT)], cwd=PROJECT_ROOT, check=True, stdin=subprocess.DEVNULL)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if carla_ready():
            print("[record] CARLA is ready")
            time.sleep(5.0)  # let the first map settle
            return
        time.sleep(5.0)
    raise SystemExit(f"CARLA did not become ready within {wait_s:.0f} s")


def record(scenario_name: str, map_name: str, weather: str = "ClearNoon", cameras: Sequence[str] = ("south", "north"),
           seconds: float | None = None, out: Path | None = None, start_carla: bool = True,
           extra_args: Sequence[str] = ()) -> Path:
    adapter = get_adapter(map_name)
    validate_adapter(adapter)
    scenario = load_scenario(scenario_name)
    out = out or EVAL_DIR / f"{scenario.name}__{adapter.name}__{weather}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty")

    cfg = compile_scenario(scenario, adapter)
    report = dry_run(scenario.name, adapter.name)
    print(f"[record] dry run: intended == realized for {report['agreement']:.0%} of {report['vehicles']} vehicles")
    # Long enough for the last car to clear the roundabout (about 30 s on both maps).
    seconds = seconds if seconds is not None else scenario.end_time + 45.0

    ensure_carla(start_carla)
    command = [sys.executable, "-m", RECORDER_MODULE,"--map", adapter.name, "--sumo-cfg", str(cfg),
               "--seconds", f"{seconds:.1f}", "--weather", weather, "--out", str(out),
               "--cameras", *cameras, *extra_args]
    print("[record] " + " ".join(command))
    started = datetime.now()
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    # Self-contained recording: copy the scenario definition and what this map ran.
    src = scenario_dir(scenario.name)
    dst = out / "scenario"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("vehicles.csv", "scenario.json"):
        shutil.copy2(src / name, dst / name)
    shutil.copytree(cfg.parent, dst / adapter.name, dirs_exist_ok=True)
    (out / "recording.json").write_text(json.dumps({
        "scenario": scenario.name,
        "map": adapter.name,
        "weather": weather,
        "cameras": list(cameras),
        "seconds": seconds,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "dry_run_agreement": report["agreement"],
        "command": command,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[record] done -> {out}")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--cameras", nargs="+", choices=("south", "north"), default=["south", "north"])
    parser.add_argument("--seconds", type=float, default=None,
                        help="Seconds to record (default: last departure + 45 s)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-start-carla", action="store_true", help="Fail instead of starting CARLA")
    args, extra = parser.parse_known_args(argv)
    record(args.scenario, args.map, weather=args.weather, cameras=args.cameras, seconds=args.seconds,
           out=args.out, start_carla=not args.no_start_carla, extra_args=extra)


if __name__ == "__main__":
    main()
