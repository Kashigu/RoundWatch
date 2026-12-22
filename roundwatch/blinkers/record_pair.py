"""Record the same traffic twice, with and without blinkers, for the blinker dataset.

Both runs have the same cars, colours, positions and brake lights; only the blinkers differ, so
``dataset.py`` can label a lit lamp by comparing the two. Works for any map in the registry
(roundwatch/simulation/maps.py) and any weather the recorder knows.

Output in data/blinkers/recordings/<name>/: on/ and off/ (recordings of record_dataset.py), the compiled
traffic, and pair.json. <name> defaults to <map>__<weather>__seed<seed>.

CARLA server running:
    python -m roundwatch.blinkers.record_pair --seed 202
    python -m roundwatch.blinkers.record_pair --seed 203 --map roundabout_oval --weather HardRainNoon
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from roundwatch.bench.lane_compliance.scenario import MODEL_SETS, generate_scenario
from roundwatch.bench.lane_compliance.sumo_maps import compile_scenario, get_adapter
from roundwatch.paths import BLINKER_RECORDINGS_DIR
from roundwatch.simulation.maps import MAPS

# Constants
NO_BLINKER_SHARE = {"on": 0.0, "off": 1.0}  # run name -> share of cars that never blink
LAST_DEPARTURE_BEFORE_END_S = 20.0  # no new cars this close to the end of the recording


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="traffic seed; use a new one for new cars")
    parser.add_argument("--map", default="roundabout_2lane", choices=sorted(MAPS))
    parser.add_argument("--weather", default="ClearNoon", help="same names as record_dataset.py --weather")
    parser.add_argument("--seconds", type=float, default=200.0)
    parser.add_argument("--models", default="blinker", choices=sorted(MODEL_SETS))
    parser.add_argument("--name", default=None)
    return parser.parse_args(argv)


def _record_run(run: str, args: argparse.Namespace, pair_dir: Path) -> None:
    """Compile the traffic for one run ("on" or "off") and record it in its own process."""
    departures_s = max(LAST_DEPARTURE_BEFORE_END_S, args.seconds - LAST_DEPARTURE_BEFORE_END_S)
    scenario = generate_scenario(f"blinkers_{run}", args.seed, duration_s=departures_s,
                                 models=MODEL_SETS[args.models], no_blinker_share=NO_BLINKER_SHARE[run])
    sumo_cfg = compile_scenario(scenario, get_adapter(args.map), out_dir=pair_dir / f"traffic_{run}")
    print(f"[pair] recording {run}: {len(scenario.vehicles)} cars", flush=True)
    subprocess.run([sys.executable, "-u", "-m", "roundwatch.simulation.record_dataset",
                    "--map", args.map, "--weather", args.weather, "--seconds", str(args.seconds),
                    "--sumo-cfg", str(sumo_cfg), "--vehicle-signals", "sumo", "--out", str(pair_dir / run)],
                   check=True)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    name = args.name or f"{args.map}__{args.weather}__seed{args.seed}"
    pair_dir = BLINKER_RECORDINGS_DIR / name
    if pair_dir.exists():
        raise SystemExit(f"{pair_dir} already exists: use another --seed or --name, or delete it first")
    pair_dir.mkdir(parents=True)
    for run in NO_BLINKER_SHARE:
        _record_run(run, args, pair_dir)
    # written last: a folder without pair.json is an unfinished recording
    (pair_dir / "pair.json").write_text(json.dumps(
        {"map": args.map, "weather": args.weather, "seed": args.seed, "models": args.models}, indent=2) + "\n",
        encoding="utf-8")
    print(f"[pair] done -> {pair_dir}")
    print(f"[pair] next: python -m roundwatch.blinkers.dataset add {pair_dir} --split train")


if __name__ == "__main__":
    main()
