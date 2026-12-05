"""Benchmark 1, setups A and B: how well does the lane-use rule classify each vehicle?

    A  rule engine on the simulator's true positions  -> is the rule itself right?
    B  rule engine on the perception stack's tracks   -> what the deployed system achieves

Both are scored per vehicle against the *realized* label: what the car actually did, from the
SUMO lanes logged in the recording (labels.py). The rule engine (--engine) is
    lane_map  roundwatch/compliance/lane_rules.py on the map's lane map (default)
    radius    roundwatch/compliance/geometry.py (RoundaboutGeometry.evaluate_compliance), the old
              radius thresholds, kept to reproduce the baselines

Setup B matches every fused track to the vehicle it follows (closest on the road, frame by
frame) and judges each vehicle by its main track. Tracks that follow no vehicle ("ghosts")
are judged too: a ghost flagged as a violation is a false accusation.

Output:
    <recording>/benchmark1/<tag>/report.json and report.md
    docs/benchmark_results/benchmark1/<recording>__<tag>.json and .md

Usage:
    python -m roundwatch.bench.lane_compliance.evaluate --recording work/eval/s101__roundabout_2lane__ClearNoon
    python -m roundwatch.bench.lane_compliance.evaluate --recording ... --setups A        # no perception needed
    python -m roundwatch.bench.lane_compliance.evaluate --recording ... --engine radius   # old rule engine

Report folders are named by perception tag (setup B) or "no_perception", plus "__lane_map" for the
lane-map engine; the radius engine keeps the original names, so old baselines are not overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from roundwatch.bench.lane_compliance.labels import (
    COMPLIANT_EXIT1,
    COMPLIANT_EXIT2PLUS,
    INF_DIRECT_CUTOFF,
    INF_OUTER_MISUSE,
    UNDETERMINED,
    junction_lane_table,
    realized_label,
)
from roundwatch.bench.lane_compliance.perceive import PerceptionConfig, parse_res, run_perception
from roundwatch.paths import PROJECT_ROOT

CLASSES = (COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS, INF_OUTER_MISUSE, INF_DIRECT_CUTOFF)
# Scored by default: direct cutoffs are out of scope for now (work plan, Phase 1.3). The 4-class
# realized label is still computed and kept in every report row ("true_4class").
CLASSES_3 = (COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS, INF_OUTER_MISUSE)
VIOLATIONS = (INF_OUTER_MISUSE, INF_DIRECT_CUTOFF)


def to_3class(label: str, exit_number: Optional[int]) -> str:
    """A direct cutoff is scored as the compliant label for its exit: the car did use the lanes
    the other rules ask for. Other labels are unchanged."""
    if label != INF_DIRECT_CUTOFF:
        return label
    return COMPLIANT_EXIT1 if exit_number == 1 else COMPLIANT_EXIT2PLUS


def collapse_rows(rows: List[dict]) -> None:
    """Score rows on 3 classes in place; the 4-class labels stay in true_4class / pred_4class."""
    for r in rows:
        r["true_4class"], r["pred_4class"] = r["true"], r["pred"]
        r["true"] = to_3class(r["true"], r["exit_number"])
        r["pred"] = to_3class(r["pred"], r.get("inferred_exits"))  # the engine's own exit count, not the truth
MISSED = "MISSED"  # setup B: no track ever followed the vehicle
RESULTS_DIR = PROJECT_ROOT / "docs" / "benchmark_results" / "benchmark1"

# Rule engine labels -> benchmark labels. Anything else means "not judged".
RULE_TO_LABEL = {
    "COMPLIANT_EXIT_1": COMPLIANT_EXIT1,
    "COMPLIANT_EXIT_2PLUS": COMPLIANT_EXIT2PLUS,
    "INFRACTION_OUTER_MISUSE": INF_OUTER_MISUSE,
    "INFRACTION_DIRECT_CUTOFF": INF_DIRECT_CUTOFF,
}

GHOST_MIN_FRAMES = 20    # a track shorter than 1 s is never judged as a ghost
MATCH_GATE_M = 5.0       # a track follows a vehicle in a frame if within this road distance


# --- rule engine -----------------------------------------------------------------------------

ENGINES = ("lane_map", "radius")


def make_geometry(map_name: str, engine: str = "lane_map"):
    """The rule engine for a map: LaneRuleEngine (lane map) or RoundaboutGeometry (radius)."""
    from roundwatch.simulation.maps import get_map

    if engine == "lane_map":
        from roundwatch.compliance.lane_rules import LaneRuleEngine

        return LaneRuleEngine.for_map(map_name)
    if engine == "radius":
        from roundwatch.compliance.geometry import RoundaboutGeometry

        return RoundaboutGeometry(**get_map(map_name).geometry)
    raise ValueError(f"Unknown rule engine {engine!r}; choose from {ENGINES}")


def inferred_exits(geometry, trajectory: Sequence[Tuple[float, float]]) -> Optional[int]:
    """Exit count the rule engine derives."""
    if len(trajectory) < 2:
        return None
    if hasattr(geometry, "lane_map"):  # LaneRuleEngine
        return geometry.evaluate(list(trajectory))["features"].get("exit_number")
    entry = geometry.identify_leg(*trajectory[0])  # RoundaboutGeometry: same formula as evaluate_compliance
    exit_ = geometry.identify_leg(*trajectory[-1])
    n = (exit_ - entry) % geometry.num_legs
    return n or geometry.num_legs


def judge(geometry, trajectory: Sequence[Tuple[float, float]]) -> Tuple[str, str]:
    """(benchmark label or UNDETERMINED, raw rule-engine label)."""
    if hasattr(geometry, "lane_map"):
        result = geometry.evaluate(list(trajectory))
    else:
        result = geometry.evaluate_compliance(list(trajectory))
    return RULE_TO_LABEL.get(result["label"], UNDETERMINED), result["label"]


# --- metrics ---------------------------------------------------------------------------------

def score(pairs: Iterable[Tuple[str, str]], ghost_violations: int = 0,
          classes: Sequence[str] = CLASSES) -> Dict[str, object]:
    """Per-vehicle (true, predicted) labels -> coverage, accuracy, per-class and violation metrics.

    Recall counts every vehicle of the class, judged or not; precision counts judged
    predictions only. A false accusation is a compliant vehicle (or a ghost track) flagged
    as a violation.
    """
    pairs = list(pairs)
    n = len(pairs)
    judged = [(t, p) for t, p in pairs if p in classes]
    correct = sum(1 for t, p in pairs if t == p)

    per_class = {}
    for c in classes:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        support = sum(1 for t, _ in pairs if t == c)
        per_class[c] = {
            "support": support,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / support, 3) if support else None,
        }

    true_v = [t in VIOLATIONS for t, _ in pairs]
    pred_v = [p in VIOLATIONS for _, p in pairs]
    tp_v = sum(1 for t, p in zip(true_v, pred_v) if t and p)
    fp_v = sum(1 for t, p in zip(true_v, pred_v) if not t and p)
    n_violators = sum(true_v)
    n_compliant = n - n_violators
    flagged = tp_v + fp_v + ghost_violations

    confusion: Dict[str, Dict[str, int]] = {t: {} for t in classes}
    for (t, p), count in Counter(pairs).items():
        if t in confusion:
            confusion[t][p] = count

    return {
        "vehicles": n,
        "judged": len(judged),
        "coverage": round(len(judged) / n, 3) if n else None,
        "accuracy": round(correct / n, 3) if n else None,
        "accuracy_when_judged": round(sum(1 for t, p in judged if t == p) / len(judged), 3) if judged else None,
        "violation": {
            "violators": n_violators,
            "flagged": flagged,
            "precision": round(tp_v / flagged, 3) if flagged else None,
            "recall": round(tp_v / n_violators, 3) if n_violators else None,
            "false_accusations": fp_v + ghost_violations,
            "false_accusations_from_ghost_tracks": ghost_violations,
            "false_accusation_rate": round(fp_v / n_compliant, 3) if n_compliant else None,
        },
        "per_class": per_class,
        "confusion": confusion,
    }


# --- recording -------------------------------------------------------------------------------

def load_recording(recording: Path) -> dict:
    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    map_name = meta["map"]
    compiled = json.loads((recording / "scenario" / map_name / "compiled.json").read_text(encoding="utf-8"))
    dry_path = recording / "scenario" / map_name / "dry_run.json"
    dry = json.loads(dry_path.read_text(encoding="utf-8")) if dry_path.exists() else {"vehicles_detail": []}

    positions: Dict[str, List[Tuple[int, float, float]]] = defaultdict(list)
    lanes: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    frames: List[dict] = []
    for line in (recording / "gt.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        frames.append(frame)
        for v in frame["vehicles"]:
            positions[v["sumo_id"]].append((frame["frame"], v["x"], v["y"]))
            if v.get("sumo_edge") is not None:
                lanes[v["sumo_id"]].append((v["sumo_edge"], v["sumo_lane"]))
    return {"meta": meta, "map": map_name, "compiled": compiled, "dry_run": dry,
            "positions": positions, "lanes": lanes, "frames": frames}


def recorded_labels(rec: dict) -> Dict[str, dict]:
    """Realized label per vehicle from the lanes logged during the recording."""
    compiled = rec["compiled"]
    legs = {leg["name"]: leg for leg in compiled["legs"]}
    junction_lanes = junction_lane_table(rec["map"])
    dry = {row["sumo_id"]: row["realized_label"] for row in rec["dry_run"]["vehicles_detail"]}
    out = {}
    for meta in compiled["vehicles"]:
        sid = meta["sumo_id"]
        label = realized_label(
            rec["lanes"].get(sid, []), meta["exit_number"], compiled["ring_edges"],
            entry_edge=legs[meta["entry_leg"]]["entry_edge"], exit_edge=legs[meta["exit_leg"]]["exit_edge"],
            outer_lane=compiled["outer_lane"], inner_lane=compiled["inner_lane"],
            ring_junctions=compiled.get("ring_junctions", ()), junction_lanes=junction_lanes,
        )
        out[sid] = {**meta, "realized_label": label, "dry_run_label": dry.get(sid)}
    return out


# --- setups ----------------------------------------------------------------------------------

def setup_a(rec: dict, truth: Dict[str, dict], geometry) -> List[dict]:
    rows = []
    for sid, info in truth.items():
        trajectory = [(x, y) for _, x, y in rec["positions"].get(sid, [])]
        pred, raw = judge(geometry, trajectory) if trajectory else (MISSED, "")
        rows.append({"sumo_id": sid, "true": info["realized_label"], "pred": pred, "rule_label": raw,
                     "exit_number": info["exit_number"], "inferred_exits": inferred_exits(geometry, trajectory),
                     "points": len(trajectory)})
    return rows


def load_tracks(path: Path) -> Dict[int, Dict[int, Tuple[float, float]]]:
    """frame -> {track id: (x, y)}"""
    tracks: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            tracks[row["frame"]] = {t["id"]: (t["x"], t["y"]) for t in row["tracks"]}
    return tracks


def associate(rec: dict, tracks: Dict[int, Dict[int, Tuple[float, float]]],
              gate_m: float = MATCH_GATE_M) -> Dict[int, Counter]:
    """track id -> Counter(sumo_id -> frames it followed that vehicle); greedy nearest pairs."""
    follows: Dict[int, Counter] = defaultdict(Counter)
    for frame in rec["frames"]:
        active = tracks.get(frame["frame"], {})
        for tid in active:
            follows[tid]  # register every track, even if it never matches
        pairs = sorted(
            (math.hypot(v["x"] - x, v["y"] - y), tid, v["sumo_id"])
            for v in frame["vehicles"] for tid, (x, y) in active.items()
        )
        used_t, used_v = set(), set()
        for d, tid, sid in pairs:
            if d >= gate_m:
                break
            if tid in used_t or sid in used_v:
                continue
            used_t.add(tid)
            used_v.add(sid)
            follows[tid][sid] += 1
    return follows


def setup_b(rec: dict, truth: Dict[str, dict], geometry, tracks_path: Path) -> Tuple[List[dict], dict]:
    tracks = load_tracks(tracks_path)
    trajectories: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for frame in sorted(tracks):
        for tid, xy in tracks[frame].items():
            trajectories[tid].append(xy)
    follows = associate(rec, tracks)

    owner: Dict[int, Optional[str]] = {}
    for tid, counts in follows.items():
        if counts:
            sid, n = counts.most_common(1)[0]
            owner[tid] = sid if n >= 0.5 * len(trajectories[tid]) else None
        else:
            owner[tid] = None
    by_vehicle: Dict[str, List[int]] = defaultdict(list)
    for tid, sid in owner.items():
        if sid is not None:
            by_vehicle[sid].append(tid)

    rows = []
    for sid, info in truth.items():
        tids = sorted(by_vehicle.get(sid, []), key=lambda t: follows[t][sid], reverse=True)
        if not tids:
            rows.append({"sumo_id": sid, "true": info["realized_label"], "pred": MISSED, "rule_label": "",
                         "exit_number": info["exit_number"], "inferred_exits": None, "tracks": 0, "points": 0})
            continue
        main = trajectories[tids[0]]
        pred, raw = judge(geometry, main)
        rows.append({"sumo_id": sid, "true": info["realized_label"], "pred": pred, "rule_label": raw,
                     "exit_number": info["exit_number"], "inferred_exits": inferred_exits(geometry, main),
                     "tracks": len(tids), "main_track": tids[0], "points": len(main),
                     "fragments_10plus_frames": sum(1 for t in tids if len(trajectories[t]) >= 10)})

    ghosts = []
    for tid, sid in owner.items():
        if sid is None and len(trajectories[tid]) >= GHOST_MIN_FRAMES:
            pred, raw = judge(geometry, trajectories[tid])
            ghosts.append({"track": tid, "points": len(trajectories[tid]), "pred": pred, "rule_label": raw})
    stats = {
        "tracks": len(trajectories),
        "vehicles_with_a_track": sum(1 for r in rows if r["pred"] != MISSED),
        "vehicles_split_over_2plus_tracks": sum(1 for r in rows if r.get("fragments_10plus_frames", 0) >= 2),
        "ghost_tracks": len(ghosts),
        "ghost_tracks_flagged_as_violation": sum(1 for g in ghosts if g["pred"] in VIOLATIONS),
        "ghosts": ghosts,
    }
    return rows, stats


# --- report ----------------------------------------------------------------------------------

def exit_accuracy(rows: List[dict]) -> Optional[float]:
    known = [r for r in rows if r.get("inferred_exits") is not None]
    return round(sum(1 for r in known if r["inferred_exits"] == r["exit_number"]) / len(known), 3) if known else None


def markdown(report: dict) -> str:
    lines = [f"# Benchmark 1 — {report['recording']}", "",
             f"Scenario `{report['scenario']}` on `{report['map']}`, weather `{report['weather']}`. "
             f"Perception: `{report.get('perception_tag') or '—'}`. "
             f"Rule engine: `{report.get('rule_engine', 'radius')}`. "
             f"Classes scored: {len(report.get('classes', CLASSES))}"
             + (" (direct cutoffs out of scope: a true cutoff counts as the compliant label for its exit)"
                if len(report.get("classes", CLASSES)) == 3 else "") + ".", "",
             f"Vehicles scored: **{report['vehicles_scored']}** (realized labels from the recorded SUMO lanes; "
             f"{report['vehicles_excluded']} excluded because their trip did not finish in the recording). "
             f"Recorded labels match the SUMO dry run for {report['recorded_vs_dry_run_agreement']:.0%} of vehicles.",
             "", "## Summary", "",
             "| Setup | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | "
             "False accusations | Exit count correct |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in report["setups"].items():
        m = s["metrics"]
        v = m["violation"]
        fmt = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
        lines.append(f"| {name} | {fmt(m['coverage'])} | {fmt(m['accuracy'])} | {fmt(m['accuracy_when_judged'])} | "
                     f"{fmt(v['precision'])} | {fmt(v['recall'])} | {v['false_accusations']} "
                     f"({v['false_accusations_from_ghost_tracks']} ghost) | {fmt(s['exit_count_accuracy'])} |")
    classes = report.get("classes", CLASSES)
    for name, s in report["setups"].items():
        m = s["metrics"]
        cols = list(classes) + [UNDETERMINED, MISSED]
        lines += ["", f"## {name}", "", "| Class | Support | Precision | Recall |", "|---|---|---|---|"]
        for c in classes:
            pc = m["per_class"][c]
            lines.append(f"| {c} | {pc['support']} | {pc['precision'] if pc['precision'] is not None else '—'} | "
                         f"{pc['recall'] if pc['recall'] is not None else '—'} |")
        lines += ["", "Confusion (rows: true, columns: predicted)", "",
                  "| true \\ pred | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for t in classes:
            lines.append(f"| {t} | " + " | ".join(str(m["confusion"][t].get(p, 0)) for p in cols) + " |")
        if "tracking" in s:
            tr = s["tracking"]
            lines += ["", f"Tracking: {tr['tracks']} tracks; {tr['vehicles_with_a_track']} vehicles followed by a "
                          f"track; {tr['vehicles_split_over_2plus_tracks']} split over 2+ tracks; "
                          f"{tr['ghost_tracks']} ghost tracks ({tr['ghost_tracks_flagged_as_violation']} flagged as a violation)."]
    return "\n".join(lines) + "\n"


def evaluate(recording: Path, setups: Sequence[str] = ("A", "B"), perception: Optional[PerceptionConfig] = None,
             write_docs: bool = True, engine: str = "lane_map", classes: int = 3) -> dict:
    if classes not in (3, 4):
        raise ValueError("classes must be 3 or 4")
    scored = CLASSES_3 if classes == 3 else CLASSES
    rec = load_recording(recording)
    geometry = make_geometry(rec["map"], engine)
    labels = recorded_labels(rec)
    truth = {sid: info for sid, info in labels.items() if info["realized_label"] in CLASSES}
    agree = [info["realized_label"] == info["dry_run_label"] for info in labels.values()
             if info["dry_run_label"] is not None and info["realized_label"] != UNDETERMINED]

    report = {
        "recording": recording.name,
        "scenario": rec["compiled"]["scenario"],
        "map": rec["map"],
        "weather": rec["meta"].get("weather"),
        "rule_engine": engine,
        "classes": list(scored),
        "vehicles_scored": len(truth),
        "vehicles_excluded": len(labels) - len(truth),
        "recorded_vs_dry_run_agreement": round(sum(agree) / len(agree), 3) if agree else 0.0,
        "true_label_counts": dict(Counter(info["realized_label"] for info in truth.values())),
        "setups": {},
    }
    if "A" in setups:
        rows = setup_a(rec, truth, geometry)
        if classes == 3:
            collapse_rows(rows)
        report["setups"]["A (true positions)"] = {
            "metrics": score(((r["true"], r["pred"]) for r in rows), classes=scored),
            "exit_count_accuracy": exit_accuracy(rows), "vehicles": rows}
    if "B" in setups:
        cfg = perception or PerceptionConfig()
        tracks_path = run_perception(recording, cfg)
        rows, stats = setup_b(rec, truth, geometry, tracks_path)
        if classes == 3:
            collapse_rows(rows)
            for g in stats["ghosts"]:  # a ghost "cutoff" is no longer an accusation
                g["pred"] = to_3class(g["pred"], None)
            stats["ghost_tracks_flagged_as_violation"] = sum(1 for g in stats["ghosts"] if g["pred"] in VIOLATIONS)
        report["perception_tag"] = cfg.tag
        report["setups"]["B (perceived tracks)"] = {
            "metrics": score(((r["true"], r["pred"]) for r in rows), stats["ghost_tracks_flagged_as_violation"],
                             classes=scored),
            "exit_count_accuracy": exit_accuracy(rows), "tracking": stats, "vehicles": rows}

    # lane_map + 3 classes (the default) -> "__lane_map"; radius + 4 classes keeps the original names
    suffix = {("lane_map", 3): "__lane_map", ("lane_map", 4): "__lane_map__4class",
              ("radius", 3): "__3class", ("radius", 4): ""}[(engine, classes)]
    tag = report.get("perception_tag", "no_perception") + suffix
    out = recording / "benchmark1" / tag
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(report)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(md, encoding="utf-8")
    if write_docs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"{recording.name}__{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (RESULTS_DIR / f"{recording.name}__{tag}.md").write_text(md, encoding="utf-8")
    print(md)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--setups", nargs="+", choices=("A", "B"), default=["A", "B"])
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--res", default="1280x720")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--engine", choices=ENGINES, default="lane_map",
                        help="rule engine: lane_map (lane_rules.py) or radius (old RoundaboutGeometry) (default: %(default)s)")
    parser.add_argument("--classes", type=int, choices=(3, 4), default=3,
                        help="3: direct cutoffs out of scope, scored as the compliant label for their exit; "
                             "4: all classes (default: %(default)s)")
    parser.add_argument("--no-docs", action="store_true", help="Do not copy the report to docs/benchmark_results")
    args = parser.parse_args(argv)
    recording = args.recording if args.recording.is_absolute() else PROJECT_ROOT / args.recording
    cfg = PerceptionConfig(model=args.model, res=parse_res(args.res), imgsz=args.imgsz)
    evaluate(recording, setups=args.setups, perception=cfg, write_docs=not args.no_docs, engine=args.engine,
             classes=args.classes)


if __name__ == "__main__":
    main()
