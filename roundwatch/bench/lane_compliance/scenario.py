"""Map-independent traffic scenarios: generation, storage and loading.

Storage (one folder per scenario, small text files meant to be committed):

    scenarios/<name>/
        scenario.json   name, seed, generator settings, label counts, format version
        vehicles.csv    one row per vehicle (the source of truth for the traffic)

``vehicles.csv`` columns:
    vid          scenario-wide vehicle id (v001, v002, ...)
    depart       departure time in seconds
    entry        entry leg index, in circulation order (0 = the map's first leg)
    exit_number  exits counted in the direction of travel (1 = first exit)
    lane         entry lane: "outer" (right) or "inner" (left)
    behaviour    "compliant" or "outer_misuse"
    model        CARLA blueprint id of the car
    label        intended class: COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS or INF_OUTER_MISUSE

The label is what the driver is *told* to do. What it actually did comes from the lanes
SUMO puts it in (see ``labels.py``); benchmarks use that realized label.

Usage:
    python -m roundwatch.bench.lane_compliance.scenario --name s101 --seed 101
    python -m roundwatch.bench.lane_compliance.scenario --name s101 --seed 101 --duration 240 --headway 3
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from roundwatch.paths import SCENARIOS_DIR

SCENARIO_ROOT = SCENARIOS_DIR
FORMAT_VERSION = 1

LABELS = ("COMPLIANT_EXIT1", "COMPLIANT_EXIT2PLUS", "INF_OUTER_MISUSE")
BEHAVIOURS = ("compliant", "outer_misuse")
LANES = ("outer", "inner")

# CARLA blueprints and how often they appear. Behaviour is independent of the model, so a
# classifier can never learn "this car model is the violator".
DEFAULT_MODELS: Dict[str, float] = {
    "vehicle.audi.tt": 3,
    "vehicle.mercedes.coupe": 3,
    "vehicle.seat.leon": 3,
    "vehicle.citroen.c3": 3,
    "vehicle.mini.cooper_s": 3,
    "vehicle.carlamotors.carlacola": 1,
    "vehicle.yamaha.yzf": 1,
}
DEFAULT_LABEL_WEIGHTS: Dict[str, float] = {label: 1.0 for label in LABELS}


@dataclass(frozen=True)
class ScenarioVehicle:
    vid: str
    depart: float
    entry: int
    exit_number: int
    lane: str
    behaviour: str
    model: str
    label: str

    def __post_init__(self) -> None:
        if self.lane not in LANES:
            raise ValueError(f"{self.vid}: lane must be one of {LANES}, got {self.lane!r}")
        if self.behaviour not in BEHAVIOURS:
            raise ValueError(f"{self.vid}: behaviour must be one of {BEHAVIOURS}, got {self.behaviour!r}")
        if self.label not in LABELS:
            raise ValueError(f"{self.vid}: label must be one of {LABELS}, got {self.label!r}")
        if self.exit_number < 1 or self.entry < 0 or self.depart < 0:
            raise ValueError(f"{self.vid}: invalid entry/exit/depart")


@dataclass
class Scenario:
    name: str
    seed: int
    settings: Dict[str, object]
    vehicles: List[ScenarioVehicle]
    created: str = field(default_factory=lambda: date.today().isoformat())

    @property
    def label_counts(self) -> Dict[str, int]:
        counts = Counter(v.label for v in self.vehicles)
        return {label: counts.get(label, 0) for label in LABELS}

    @property
    def end_time(self) -> float:
        return max((v.depart for v in self.vehicles), default=0.0)


def _vehicle_for_label(label: str, rng: random.Random, max_exit: int) -> tuple[int, str, str]:
    """(exit_number, entry lane, behaviour) that produces the given intended label."""
    if label == "COMPLIANT_EXIT1":
        return 1, "outer", "compliant"
    exit_number = rng.randint(2, max_exit)
    if label == "COMPLIANT_EXIT2PLUS":
        return exit_number, "inner", "compliant"
    return exit_number, "outer", "outer_misuse"  # INF_OUTER_MISUSE


def generate_scenario(
    name: str,
    seed: int,
    duration_s: float = 180.0,
    mean_headway_s: float = 3.5,
    n_legs: int = 4,
    max_exit: int = 3,
    label_weights: Optional[Dict[str, float]] = None,
    models: Optional[Dict[str, float]] = None,
) -> Scenario:
    """Random but reproducible traffic: same arguments -> identical scenario."""
    if max_exit < 2:
        raise ValueError("max_exit must be at least 2 (exit 2+ classes need it)")
    label_weights = dict(label_weights or DEFAULT_LABEL_WEIGHTS)
    models = dict(models or DEFAULT_MODELS)
    rng = random.Random(seed)
    labels, label_w = zip(*label_weights.items())
    model_ids, model_w = zip(*models.items())

    departures: List[float] = []
    t = 0.0
    while True:
        t += rng.expovariate(1.0 / mean_headway_s)
        if t > duration_s:
            break
        departures.append(round(t, 2))

    # Exact class balance per scenario: allocate counts by weight (largest remainder), then
    # shuffle, instead of drawing each label independently.
    total_w = float(sum(label_w))
    quotas = [len(departures) * w / total_w for w in label_w]
    counts = [int(q) for q in quotas]
    for i in sorted(range(len(quotas)), key=lambda k: quotas[k] - counts[k], reverse=True)[:len(departures) - sum(counts)]:
        counts[i] += 1
    pool = [label for label, n in zip(labels, counts) for _ in range(n)]
    rng.shuffle(pool)

    vehicles: List[ScenarioVehicle] = []
    for t, label in zip(departures, pool):
        exit_number, lane, behaviour = _vehicle_for_label(label, rng, max_exit)
        vehicles.append(ScenarioVehicle(
            vid=f"v{len(vehicles) + 1:03d}",
            depart=t,
            entry=rng.randrange(n_legs),
            exit_number=exit_number,
            lane=lane,
            behaviour=behaviour,
            model=rng.choices(model_ids, model_w)[0],
            label=label,
        ))
    settings = {
        "duration_s": duration_s,
        "mean_headway_s": mean_headway_s,
        "n_legs": n_legs,
        "max_exit": max_exit,
        "label_weights": label_weights,
        "models": models,
    }
    return Scenario(name=name, seed=seed, settings=settings, vehicles=vehicles)


def scenario_dir(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    return path if path.is_dir() or path.is_absolute() or len(path.parts) > 1 else SCENARIO_ROOT / path


def save_scenario(scenario: Scenario, root: Path = SCENARIO_ROOT, overwrite: bool = False) -> Path:
    folder = root / scenario.name
    if (folder / "vehicles.csv").exists() and not overwrite:
        raise FileExistsError(f"Scenario {folder} already exists (use overwrite=True / --overwrite)")
    folder.mkdir(parents=True, exist_ok=True)
    columns = [f.name for f in fields(ScenarioVehicle)]
    with (folder / "vehicles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for vehicle in scenario.vehicles:
            writer.writerow(asdict(vehicle))
    meta = {
        "format_version": FORMAT_VERSION,
        "name": scenario.name,
        "seed": scenario.seed,
        "created": scenario.created,
        "vehicles": len(scenario.vehicles),
        "last_departure_s": scenario.end_time,
        "label_counts": scenario.label_counts,
        "settings": scenario.settings,
    }
    (folder / "scenario.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return folder


def load_scenario(name_or_path: str | Path) -> Scenario:
    folder = scenario_dir(name_or_path)
    meta = json.loads((folder / "scenario.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{folder}: unsupported scenario format {meta.get('format_version')}")
    with (folder / "vehicles.csv").open(newline="", encoding="utf-8") as handle:
        vehicles = [
            ScenarioVehicle(
                vid=row["vid"],
                depart=float(row["depart"]),
                entry=int(row["entry"]),
                exit_number=int(row["exit_number"]),
                lane=row["lane"],
                behaviour=row["behaviour"],
                model=row["model"],
                label=row["label"],
            )
            for row in csv.DictReader(handle)
        ]
    return Scenario(name=meta["name"], seed=meta["seed"], settings=meta["settings"],
                    vehicles=vehicles, created=meta.get("created", ""))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Scenario folder name, e.g. s101")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--duration", type=float, default=180.0, help="Departures happen in [0, duration] s")
    parser.add_argument("--headway", type=float, default=3.5, help="Mean seconds between departures")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    scenario = generate_scenario(args.name, args.seed, duration_s=args.duration, mean_headway_s=args.headway)
    folder = save_scenario(scenario, overwrite=args.overwrite)
    print(f"[scenario] {len(scenario.vehicles)} vehicles -> {folder}")
    print(f"[scenario] intended labels: {scenario.label_counts}")


if __name__ == "__main__":
    main()
