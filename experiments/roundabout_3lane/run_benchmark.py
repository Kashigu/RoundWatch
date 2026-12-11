"""Benchmark 1 (setup A, and a noise sweep standing in for setup B) on the experimental 3-lane roundabout.

Steps per seed:
    1. run the demand in SUMO (no CARLA) and steer every car's ring lane with TraCI to its
       lane plan (build_3lane.lane_plan); log edge, lane and position (CARLA frame) per step
    2. ground truth = realized_label_3lane (what each car actually did, from SUMO's lanes)
    3. lane map built straight from the 3-lane net (roundwatch.compliance.lane_map.build_lane_map);
       check ``locate`` against SUMO's lane at every ring position
    4. judge every car from its true positions with
           current   roundwatch LaneRuleEngine, unchanged (it knows 3 classes)
           3lane     LaneRuleEngine3 (+ INF_MIDDLE_MISUSE)
       and, for 3lane, from positions with perception-like errors: white noise (sigma) and a
       radial bias (the bottom-centre of a box lands short of / past the car's centre)

Output: work/experiments/roundabout_3lane/results_s<seed>.json and results.md (all seeds)

Usage:
    python experiments/roundabout_3lane/run_benchmark.py              # seeds 101 and 102
    python experiments/roundabout_3lane/run_benchmark.py --seeds 101 --gui
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_3lane import DESIGN, NAME, OUT_DIR, ring_edge_id  # noqa: E402
from rules_3lane import (  # noqa: E402
    CLASSES_4, COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS, INF_MIDDLE_MISUSE, INF_OUTER_MISUSE, RULE_TO_LABEL,
    UNDETERMINED, LaneRuleEngine3, realized_label_3lane,
)
from roundwatch.compliance.lane_map import _sumolib, build_lane_map  # noqa: E402
from roundwatch.compliance.lane_rules import LaneRuleEngine  # noqa: E402
from roundwatch.simulation.maps import LegSpec  # noqa: E402
from steering import SUMO_ARGS, LaneSteering  # noqa: E402

VIOLATIONS = (INF_OUTER_MISUSE, INF_MIDDLE_MISUSE)
RING_EDGES = tuple(ring_edge_id(DESIGN, i) for i in range(len(DESIGN.legs)))
LEGS = tuple(LegSpec(name, f"in_{name}", f"out_{name}") for name, _, _ in DESIGN.legs)


# --- 1. simulate -------------------------------------------------------------------------------

def simulate(cfg: Path, plan: Dict[str, dict], gui: bool = False) -> Tuple[Dict[str, list], dict]:
    """Per vehicle: [(time, edge, lane, x, y)] with x, y in the CARLA frame."""
    sumolib = _sumolib()
    import traci  # noqa: WPS433
    import traci.constants as tc  # noqa: WPS433

    net = sumolib.net.readNet(str(cfg.parent / f"{NAME}.net.xml"))
    ox, oy = net.getLocationOffset()
    # Same SUMO options as the CARLA recording (record_3lane.py), so this run is the traffic it shows
    traci.start([sumolib.checkBinary("sumo-gui" if gui else "sumo"), "--configuration-file", str(cfg), *SUMO_ARGS,
                 "--no-step-log", "true", "--no-warnings", "true"])
    log: Dict[str, list] = defaultdict(list)
    steering = LaneSteering(plan, RING_EDGES)
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            t = traci.simulation.getTime()
            for vid in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(vid, [tc.VAR_ROAD_ID, tc.VAR_LANE_INDEX, tc.VAR_POSITION])
            for vid, v in traci.vehicle.getAllSubscriptionResults().items():
                edge, lane, (x, y) = v[tc.VAR_ROAD_ID], v[tc.VAR_LANE_INDEX], v[tc.VAR_POSITION]
                log[vid].append((round(t, 2), edge, lane, round(x - ox, 3), round(-(y - oy), 3)))
            steering.step(traci)
            if t >= float(traci.simulation.getEndTime()):
                break
    finally:
        traci.close()
    return log, dict(steering.stats)


# --- scoring -----------------------------------------------------------------------------------

def score(pairs: Sequence[Tuple[str, str]], classes: Sequence[str] = CLASSES_4) -> dict:
    n = len(pairs)
    per_class = {}
    for c in classes:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        sup = sum(1 for t, _ in pairs if t == c)
        per_class[c] = {"support": sup, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                        "recall": round(tp / sup, 3) if sup else None}
    tv = [t in VIOLATIONS for t, _ in pairs]
    pv = [p in VIOLATIONS for _, p in pairs]
    tp_v = sum(a and b for a, b in zip(tv, pv))
    fp_v = sum((not a) and b for a, b in zip(tv, pv))
    confusion: Dict[str, Dict[str, int]] = {c: {} for c in classes}
    for (t, p), k in Counter(pairs).items():
        confusion.setdefault(t, {})[p] = k
    return {
        "vehicles": n,
        "accuracy": round(sum(t == p for t, p in pairs) / n, 3) if n else None,
        "violation_recall": round(tp_v / sum(tv), 3) if sum(tv) else None,
        "violation_precision": round(tp_v / (tp_v + fp_v), 3) if tp_v + fp_v else None,
        "false_accusations": fp_v,
        "per_class": per_class,
        "confusion": confusion,
    }


def perturb(traj: List[Tuple[float, float]], centre: Tuple[float, float], sigma: float, bias: float,
            rng: random.Random) -> List[Tuple[float, float]]:
    out = []
    for x, y in traj:
        dx, dy = x - centre[0], y - centre[1]
        r = math.hypot(dx, dy) or 1.0
        out.append((x + bias * dx / r + rng.gauss(0, sigma), y + bias * dy / r + rng.gauss(0, sigma)))
    return out


# --- one seed ----------------------------------------------------------------------------------

def run_seed(seed: int, out_dir: Path, gui: bool = False) -> dict:
    cfg = out_dir / f"s{seed}.sumocfg"
    plan = json.loads((out_dir / f"s{seed}.plan.json").read_text(encoding="utf-8"))
    t0 = time.time()
    log, sim_stats = simulate(cfg, plan, gui)
    print(f"[3lane] s{seed}: simulated {len(log)} vehicles in {time.time() - t0:.0f} s {sim_stats}")

    lane_map = build_lane_map(NAME, out_dir / f"{NAME}.net.xml", LEGS, RING_EDGES)
    engines = {"current": LaneRuleEngine(lane_map), "3lane": LaneRuleEngine3(lane_map)}

    # Lane map vs SUMO lane on the ring (normal ring edges only)
    agree = total = 0
    for rows in log.values():
        for _, edge, lane, x, y in rows[::5]:
            if edge in RING_EDGES:
                pos = lane_map.locate(x, y)
                total += 1
                agree += pos.zone == "ring" and pos.lane_from_inside == DESIGN.ring_lanes - 1 - lane
    lanes_used = Counter(lane for rows in log.values() for _, e, lane, _, _ in rows if e in RING_EDGES)

    vehicles = []
    for vid, p in plan.items():
        rows = log.get(vid, [])
        truth = realized_label_3lane([(e, ln) for _, e, ln, _, _ in rows], p["route"], p["exit_number"])
        traj = [(x, y) for *_, x, y in rows]
        row = {"vid": vid, "kind": p["kind"], "intended": p["label"], "true": truth,
               "entry_leg": p["entry_leg"], "entry_lanes": p["entry_lanes"], "exit_number": p["exit_number"],
               "points": len(traj)}
        for name, eng in engines.items():
            res = eng.evaluate(traj) if len(traj) >= 2 else {"label": "", "features": {}}
            row[name] = RULE_TO_LABEL.get(res["label"], UNDETERMINED)
            row[f"{name}_raw"] = res["label"]
            row[f"{name}_features"] = res["features"]
        vehicles.append(row)

    judged = [v for v in vehicles if v["true"] != UNDETERMINED]
    results = {
        "seed": seed,
        "simulation": sim_stats,
        "ring_samples_per_lane_sumo_index": dict(sorted(lanes_used.items())),
        "lane_map": {"ring_lane_count": lane_map.ring_lane_count, "island_radius": round(lane_map.island_radius, 2),
                     "centre": [round(c, 2) for c in lane_map.centre],
                     "locate_agrees_with_sumo_lane": round(agree / total, 4) if total else None, "ring_positions": total},
        "intended_vs_realized": {f"{a} -> {b}": n for (a, b), n in
                                 sorted(Counter((v["intended"], v["true"]) for v in vehicles).items())},
        "undetermined": len(vehicles) - len(judged),
        "setup_A": {name: score([(v["true"], v[name]) for v in judged]) for name in engines},
    }

    # Perception-like position errors on the 3-lane engine
    sweep = {}
    trajs = {v["vid"]: [(x, y) for *_, x, y in log.get(v["vid"], [])] for v in judged}
    for sigma, bias in ((0.3, 0.0), (0.6, 0.0), (1.0, 0.0), (0.0, 0.75), (0.0, -0.75), (0.6, 0.75), (0.6, -0.75)):
        rng = random.Random(seed)
        pairs = []
        for v in judged:
            res = engines["3lane"].evaluate(perturb(trajs[v["vid"]], lane_map.centre, sigma, bias, rng))
            pairs.append((v["true"], RULE_TO_LABEL.get(res["label"], UNDETERMINED)))
        s = score(pairs)
        sweep[f"sigma={sigma} bias={bias:+}"] = {k: s[k] for k in ("accuracy", "violation_recall",
                                                                    "violation_precision", "false_accusations")}
    results["noise_sweep_3lane"] = sweep
    results["vehicles"] = vehicles
    (out_dir / f"results_s{seed}.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return results


# --- report ------------------------------------------------------------------------------------

def markdown(all_results: List[dict]) -> str:
    out = ["# roundabout_3lane: benchmark 1 on true positions (SUMO only)", ""]
    for r in all_results:
        lm = r["lane_map"]
        out += [f"## Seed {r['seed']}", "",
                f"- Vehicles judged: {sum(1 for v in r['vehicles'] if v['true'] != UNDETERMINED)} "
                f"(undetermined {r['undetermined']}); teleports {r['simulation'].get('teleports', 0)}",
                f"- Ring samples per SUMO lane (0 = outer): {r['ring_samples_per_lane_sumo_index']}",
                f"- Lane map: {lm['ring_lane_count']} ring lanes, island {lm['island_radius']} m; "
                f"`locate` agrees with SUMO's lane at {lm['locate_agrees_with_sumo_lane']:.1%} of {lm['ring_positions']} ring positions",
                "- Intended -> realized: " + ", ".join(f"{k}: {n}" for k, n in r["intended_vs_realized"].items()), ""]
        for name, s in r["setup_A"].items():
            out += [f"### Engine `{name}`: accuracy {s['accuracy']:.1%}, violation recall {s['violation_recall']}, "
                    f"precision {s['violation_precision']}, false accusations {s['false_accusations']}", "",
                    "| true \\ predicted | " + " | ".join(CLASSES_4) + " | other |", "|---" * (len(CLASSES_4) + 2) + "|"]
            for t in CLASSES_4:
                row = s["confusion"].get(t, {})
                other = sum(n for p, n in row.items() if p not in CLASSES_4)
                out.append(f"| {t} | " + " | ".join(str(row.get(p, 0)) for p in CLASSES_4) + f" | {other} |")
            out.append("")
        out += ["### `3lane` engine with position errors", "", "| errors | accuracy | violation recall | precision | false accusations |",
                "|---|---|---|---|---|"]
        for k, s in r["noise_sweep_3lane"].items():
            out.append(f"| {k} | {s['accuracy']:.1%} | {s['violation_recall']} | {s['violation_precision']} | {s['false_accusations']} |")
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args(argv)
    results = [run_seed(s, args.out_dir, args.gui) for s in args.seeds]
    md = markdown(results)
    (args.out_dir / "results.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
