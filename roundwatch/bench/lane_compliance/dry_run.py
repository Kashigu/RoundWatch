"""Run a scenario in SUMO alone (no CARLA) and check every car did what it was told.

SUMO is deterministic for a given .sumocfg (routes + seed), and the CARLA bridge only
mirrors SUMO, so the lanes logged here are the lanes a CARLA recording of the same compiled
scenario will show. Use it to validate a scenario on a map in seconds before recording.

Writes scenarios/<name>/<map>/dry_run.json with each vehicle's intended and realized label.

Usage:
    python -m roundwatch.bench.lane_compliance.dry_run --scenario s101 --map roundabout_2lane
    python -m roundwatch.bench.lane_compliance.dry_run --scenario s101 --map town03
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from roundwatch.bench.lane_compliance.labels import REALIZED_LABELS, junction_lane_table, realized_label
from roundwatch.bench.lane_compliance.scenario import load_scenario
from roundwatch.bench.lane_compliance.sumo_maps import (
    _sumolib,
    compile_scenario,
    get_adapter,
    route_edges,
    validate_adapter,
)


def simulate_lanes(cfg: Path) -> Dict[str, List[tuple]]:
    """Per SUMO vehicle id, the ordered (edge, lane index) at every simulation step."""
    sumolib = _sumolib()
    import traci  # noqa: WPS433 (on sys.path once SUMO tools are added)
    import traci.constants as tc  # noqa: WPS433

    traci.start([sumolib.checkBinary("sumo"), "-c", str(cfg), "--no-step-log", "true",
                 "--no-warnings", "true"])
    samples: Dict[str, List[tuple]] = defaultdict(list)
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            for vid in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(vid, [tc.VAR_ROAD_ID, tc.VAR_LANE_INDEX])
            for vid, values in traci.vehicle.getAllSubscriptionResults().items():
                samples[vid].append((values[tc.VAR_ROAD_ID], values[tc.VAR_LANE_INDEX]))
            if traci.simulation.getTime() >= float(traci.simulation.getEndTime()):
                break
    finally:
        traci.close()
    return samples


def dry_run(scenario_name: str, map_name: str) -> dict:
    adapter = get_adapter(map_name)
    validate_adapter(adapter)
    scenario = load_scenario(scenario_name)
    cfg = compile_scenario(scenario, adapter)
    compiled = json.loads((cfg.parent / "compiled.json").read_text(encoding="utf-8"))
    samples = simulate_lanes(cfg)

    legs = {leg.name: i for i, leg in enumerate(adapter.legs)}
    junction_lanes = junction_lane_table(map_name)
    rows = []
    for meta in compiled["vehicles"]:
        edges = route_edges(adapter, legs[meta["entry_leg"]], meta["exit_number"])
        label = realized_label(
            samples.get(meta["sumo_id"], []), meta["exit_number"], adapter.ring_edges,
            entry_edge=edges[0], exit_edge=edges[-1],
            outer_lane=adapter.outer_lane, inner_lane=adapter.inner_lane,
            ring_junctions=compiled["ring_junctions"], junction_lanes=junction_lanes,
        )
        rows.append({**meta, "realized_label": label})

    confusion = Counter((r["intended_label"], r["realized_label"]) for r in rows)
    agree = sum(n for (i, r), n in confusion.items() if i == r)
    report = {
        "scenario": scenario.name,
        "map": adapter.name,
        "vehicles": len(rows),
        "agreement": round(agree / len(rows), 3) if rows else None,
        "realized_counts": {label: sum(1 for r in rows if r["realized_label"] == label) for label in REALIZED_LABELS},
        "confusion": [{"intended": i, "realized": r, "count": n} for (i, r), n in sorted(confusion.items())],
        "vehicles_detail": rows,
    }
    (cfg.parent / "dry_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--map", required=True)
    args = parser.parse_args(argv)
    report = dry_run(args.scenario, args.map)
    print(f"[dry-run] {report['scenario']} on {report['map']}: {report['vehicles']} vehicles, "
          f"intended == realized for {report['agreement']:.0%}")
    for row in report["confusion"]:
        mark = "" if row["intended"] == row["realized"] else "   <-- differs"
        print(f"  {row['intended']:<20} -> {row['realized']:<20} {row['count']:>4}{mark}")


if __name__ == "__main__":
    main()
