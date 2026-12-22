# Benchmark 1: lane-use compliance

Does RoundWatch classify each vehicle's lane use at the roundabout correctly
(Art. 14.º-A: outer lane for the first exit, inner lane for later exits, leave
from the outer lane)?

## Scenarios: traffic stored once, replayed on any map

A scenario describes traffic without naming any map's roads: for every car, its
entry leg, exit number, entry lane, departure time, car model, driving behaviour,
intended label and whether it uses its blinkers (`uses_blinker`: a "no" car drives the
same but never lights them in CARLA; scenarios without the column read as "yes").
New scenarios use car models whose blinkers are visible on camera; s101/s102 keep the
original models (`--models original` regenerates them).

```
scenarios/<name>/
  vehicles.csv        one row per car (source of truth)
  scenario.json       seed, generator settings, label counts
  <map>/              generated per map (do not edit by hand)
    routes.rou.xml    SUMO vehicle types, routes and vehicles
    scenario.sumocfg  network + routes + seed: what SUMO and CARLA run
    compiled.json     legs, ring edges and junctions, sumo_id per car
    dry_run.json      realized label of every car (from a SUMO-only run)
```

The same `routes.rou.xml` + seed always produces the same traffic, and the CARLA
bridge only mirrors SUMO, so a scenario can be re-recorded in other weather or
with other cameras and the cars behave identically.

| Map | Legs | Notes |
|---|---|---|
| `roundabout_2lane` | E, N, W, S | Exits connect from the outer lane only |
| `town03` | R28, R30, R8 | 3 legs: traffic for a 4th scenario leg is spread over them. Exits connect from both lanes; most of the ring is junction area |

Map adapters live in `sumo_maps.py` (`ADAPTERS`). A new map needs its legs in the
direction of travel and its ring edges; routes come from SUMO's router.

## Labels: what the car actually did

The intended label is what the driver is told to do. Benchmarks use the
**realized label**, computed from the SUMO lane the car occupied at every step
(`labels.py`): `COMPLIANT_EXIT1`, `COMPLIANT_EXIT2PLUS`, `INF_OUTER_MISUSE`,
`INF_DIRECT_CUTOFF` (left the ring from the inner lane) or `UNDETERMINED`.

## Commands

```powershell
# 1. Create a scenario (balanced classes, reproducible from the seed)
python -m roundwatch.bench.lane_compliance.scenario --name s101 --seed 101

# 2. Check it on a map in SUMO alone (seconds, no CARLA)
python -m roundwatch.bench.lane_compliance.dry_run --scenario s101 --map town03

# Optional: watch it in sumo-gui
python -m roundwatch.bench.lane_compliance.sumo_maps --scenario s101 --map town03 --gui

# 3. Record it in CARLA (starts CARLA via tools\start_carla.bat if needed)
python -m roundwatch.bench.lane_compliance.record --scenario s101 --map roundabout_2lane
python -m roundwatch.bench.lane_compliance.record --scenario s101 --map town03 --weather HardRainNoon
```

Recordings go to `work/eval/<scenario>__<map>__<weather>/` (git-ignored) and
contain a copy of the scenario, so each one is self-contained. Each frame in
`gt.jsonl` also stores every car's `sumo_edge` and `sumo_lane` (0 = outer).

## Evaluation (setups A and B)

| Setup | Input to the rule engine | Question |
|---|---|---|
| A | The simulator's true positions | Is the rule itself right? Should be close to 100% |
| B | Tracks from YOLO11s + BoT-SORT + camera fusion | What the deployed system achieves |

The rule engine is `RoundaboutGeometry.evaluate_compliance` (`roundwatch/compliance/geometry.py`)
with the map's geometry from `roundwatch/simulation/maps.py`. Each vehicle is scored
against its realized label.

In setup B, every fused track is matched to the vehicle it follows (nearest on
the road, within 5 m, frame by frame); a vehicle is judged by its main track.
Tracks that follow no vehicle for at least 1 s are *ghosts*: a ghost judged as a
violation counts as a false accusation.

```powershell
# Close CARLA first: perception on the same GPU as CARLA runs ~100x slower.
python -m roundwatch.bench.lane_compliance.evaluate --recording work/eval/s101__roundabout_2lane__ClearNoon

# Setup A only (no GPU needed)
python -m roundwatch.bench.lane_compliance.evaluate --recording work/eval/s101__roundabout_2lane__ClearNoon --setups A
```

Perception runs once per recording and configuration and is cached in
`<recording>/perception/<model>_<res>_<imgsz>/tracks.jsonl`
(`python -m roundwatch.bench.lane_compliance.perceive --recording ...` runs it alone).

Reports: `<recording>/benchmark1/<tag>/report.{json,md}`, copied to
`docs/benchmark_results/benchmark1/`. Key numbers:

- **Coverage**: share of vehicles the system gave a verdict.
- **Violation precision**: of all vehicles flagged as violators, how many really were.
  One minus this is the false-accusation share, the most important number.
- **Violation recall**: share of real violators that were flagged.
- **Exit count correct**: how often the rule engine inferred the right exit number;
  separates exit-counting errors from lane errors.
