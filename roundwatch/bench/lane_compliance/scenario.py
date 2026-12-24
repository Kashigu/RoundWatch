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
    uses_blinker "yes" or "no": whether the car shows its blinkers. SUMO drives it the same either way;
                 a "no" car simply never lights them in CARLA (the blinker detection dataset).
                 Scenarios made before this column existed (s101, s102) read as "yes".

The label is what the driver is *told* to do. What it actually did comes from the lanes
SUMO puts it in (see ``labels.py``); benchmarks use that realized label.

Usage:
    python -m roundwatch.bench.lane_compliance.scenario --name s201 --seed 201
    python -m roundwatch.bench.lane_compliance.scenario --name s201 --seed 201 --duration 240 --headway 3
    python -m roundwatch.bench.lane_compliance.scenario --name s202 --seed 202 --no-blinker-share 0.3
    # s101 / s102 were generated with the original car models (no visible blinkers):
    python -m roundwatch.bench.lane_compliance.scenario --name s101 --seed 101 --models original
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
# Models whose blinkers show well in the recordings: the default.
BLINKER_MODELS: Dict[str, float] = {
    "vehicle.ford.crown": 3,
    "vehicle.nissan.patrol_2021": 3,
    "vehicle.lincoln.mkz_2020": 3,
    "vehicle.chevrolet.impala": 3,
}
# Also the models whose lamps are only seen now and then; blinker recordings 201 and 202 used these.
ALL_BLINKER_MODELS: Dict[str, float] = {
    **BLINKER_MODELS,
    "vehicle.mercedes.coupe_2020": 3,
    "vehicle.audi.etron": 3,
    "vehicle.mercedes.sprinter": 1,  # van: the only larger vehicle that blinks
}
# The models s101 and s102 were generated with; most render no blinkers.
ORIGINAL_MODELS: Dict[str, float] = {
    "vehicle.audi.tt": 3,
    "vehicle.mercedes.coupe": 3,
    "vehicle.seat.leon": 3,
    "vehicle.citroen.c3": 3,
    "vehicle.mini.cooper_s": 3,
    "vehicle.carlamotors.carlacola": 1,
    "vehicle.yamaha.yzf": 1,
}
MODEL_SETS: Dict[str, Dict[str, float]] = {"blinker": BLINKER_MODELS, "blinker_all": ALL_BLINKER_MODELS,
                                          "original": ORIGINAL_MODELS}
DEFAULT_MODELS = BLINKER_MODELS
DEFAULT_LABEL_WEIGHTS: Dict[str, float] = {label: 1.0 for label in LABELS}
DEFAULT_NO_BLINKER_SHARE = 0.5  # share of cars that never show their blinkers
YES_NO = {True: "yes", False: "no"}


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
    uses_blinker: bool = True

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


def _exact_quota_pool(values: Sequence, weights: Sequence[float], total: int, rng: random.Random) -> list:
    """``total`` values in exact proportion to ``weights`` (largest remainder), shuffled."""
    weight_sum = float(sum(weights))
    quotas = [total * weight / weight_sum for weight in weights]
    counts = [int(quota) for quota in quotas]
    by_remainder = sorted(range(len(quotas)), key=lambda k: quotas[k] - counts[k], reverse=True)
    for index in by_remainder[:total - sum(counts)]:
        counts[index] += 1
    pool = [value for value, count in zip(values, counts) for _ in range(count)]
    rng.shuffle(pool)
    return pool


def _parse_yes_no(text: str) -> bool:
    value = text.strip().lower()
    if value in ("yes", "true", "1"):
        return True
    if value in ("no", "false", "0"):
        return False
    raise ValueError(f"expected yes or no, got {text!r}")


def generate_scenario(
    name: str,
    seed: int,
    duration_s: float = 180.0,
    mean_headway_s: float = 3.5,
    n_legs: int = 4,
    max_exit: int = 3,
    label_weights: Optional[Dict[str, float]] = None,
    models: Optional[Dict[str, float]] = None,
    no_blinker_share: float = DEFAULT_NO_BLINKER_SHARE,
) -> Scenario:
    """Random but reproducible traffic: same arguments -> identical scenario.

    Which cars use their blinkers is drawn from its own random stream, so ``no_blinker_share``
    changes only the uses_blinker column, never the rest of the traffic.
    """
    if max_exit < 2:
        raise ValueError("max_exit must be at least 2 (exit 2+ classes need it)")
    if not 0.0 <= no_blinker_share <= 1.0:
        raise ValueError("no_blinker_share must be between 0 and 1")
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
    pool = _exact_quota_pool(labels, label_w, len(departures), rng)
    # Exact share of cars without blinkers, shuffled independently of the labels (so "doesn't
    # signal" says nothing about the lane-use class), from a separate random stream.
    blinker_rng = random.Random(f"{seed}:uses_blinker")
    uses_blinker_pool = _exact_quota_pool((True, False), (1.0 - no_blinker_share, no_blinker_share),
                                          len(departures), blinker_rng)

    vehicles: List[ScenarioVehicle] = []
    for t, label, uses_blinker in zip(departures, pool, uses_blinker_pool):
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
            uses_blinker=uses_blinker,
        ))
    settings = {
        "duration_s": duration_s,
        "mean_headway_s": mean_headway_s,
        "n_legs": n_legs,
        "max_exit": max_exit,
        "label_weights": label_weights,
        "models": models,
        "no_blinker_share": no_blinker_share,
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
            row = asdict(vehicle)
            row["uses_blinker"] = YES_NO[vehicle.uses_blinker]
            writer.writerow(row)
    meta = {
        "format_version": FORMAT_VERSION,
        "name": scenario.name,
        "seed": scenario.seed,
        "created": scenario.created,
        "vehicles": len(scenario.vehicles),
        "last_departure_s": scenario.end_time,
        "label_counts": scenario.label_counts,
        "without_blinker": sum(1 for vehicle in scenario.vehicles if not vehicle.uses_blinker),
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
                uses_blinker=_parse_yes_no(row.get("uses_blinker") or "yes"),  # older scenarios: yes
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
    parser.add_argument("--no-blinker-share", type=float, default=DEFAULT_NO_BLINKER_SHARE,
                        help="share of cars that never show their blinkers (0-1)")
    parser.add_argument("--models", choices=sorted(MODEL_SETS), default="blinker",
                        help="car models: blinker (clearly visible blinkers, default), blinker_all (adds three whose "
                             "lamps rarely show) or original (as in s101/s102)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    scenario = generate_scenario(args.name, args.seed, duration_s=args.duration, mean_headway_s=args.headway,
                                 models=MODEL_SETS[args.models], no_blinker_share=args.no_blinker_share)
    folder = save_scenario(scenario, overwrite=args.overwrite)
    without_blinker = sum(1 for vehicle in scenario.vehicles if not vehicle.uses_blinker)
    print(f"[scenario] {len(scenario.vehicles)} vehicles -> {folder}")
    print(f"[scenario] intended labels: {scenario.label_counts}")
    print(f"[scenario] without blinker: {without_blinker}")


if __name__ == "__main__":
    main()
