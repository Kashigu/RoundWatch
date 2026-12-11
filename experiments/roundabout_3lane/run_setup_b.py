"""Benchmark 1 setups A and B on a CARLA recording of the 3-lane experiment.

    A  rule engines on the recorded true positions (CARLA, 20 FPS)
    B  rule engines on the perception stack's fused tracks: YOLO11s + BoT-SORT per camera +
       DynamicMultiCameraTracker, run by roundwatch.bench.lane_compliance.perceive (cached)

Ground truth: realized_label_3lane from the SUMO lanes logged in gt.jsonl. Track-to-vehicle
matching, main-track choice and ghost tracks are the project's own (evaluate.setup_b). Engines:
``current`` (roundwatch LaneRuleEngine, unchanged) and ``3lane`` (LaneRuleEngine3).

Output in the recording folder: setup_b.json, setup_b.md, video_verdicts.mp4 (3lane engine, setup B)

Usage:
    python experiments/roundabout_3lane/run_setup_b.py work/experiments/roundabout_3lane/rec_s101_ClearNoon
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rules_3lane import CLASSES_4, INF_MIDDLE_MISUSE, INF_OUTER_MISUSE, RULE_TO_LABEL, UNDETERMINED  # noqa: E402
from rules_3lane import LaneRuleEngine3, realized_label_3lane  # noqa: E402
from run_benchmark import score  # noqa: E402
from spec_3lane import register  # noqa: E402

import roundwatch.bench.lane_compliance.evaluate as ev  # noqa: E402
from roundwatch.bench.lane_compliance.perceive import PerceptionConfig, run_perception  # noqa: E402
from roundwatch.compliance.lane_map import load_lane_map  # noqa: E402
from roundwatch.compliance.lane_rules import LaneRuleEngine  # noqa: E402

# The project's setup B maps rule labels with its own table: teach it the new class (in memory)
ev.RULE_TO_LABEL["INFRACTION_MIDDLE_MISUSE"] = INF_MIDDLE_MISUSE
ev.VIOLATIONS = (INF_OUTER_MISUSE, INF_MIDDLE_MISUSE)


def load_3lane_recording(recording: Path) -> dict:
    """Frames, true positions, SUMO lanes and ground truth (realized labels) of a recording."""
    rec_meta = json.loads((recording / "recording.json").read_text(encoding="utf-8"))
    spec = register(rec_meta["seed"])
    plan = json.loads((recording / "plan.json").read_text(encoding="utf-8"))

    frames, positions, lanes = [], defaultdict(list), defaultdict(list)
    for line in (recording / "gt.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        frames.append(frame)
        for v in frame["vehicles"]:
            positions[v["sumo_id"]].append((v["x"], v["y"]))
            if v.get("sumo_edge") is not None:
                lanes[v["sumo_id"]].append((v["sumo_edge"], v["sumo_lane"]))

    # Cars that left during the recording (seen entering and leaving); the rest are cut off
    truth = {}
    for sid in positions:
        p = plan.get(sid)
        if p is None:
            continue
        label = realized_label_3lane(lanes[sid], p["route"], p["exit_number"])
        entered = any(e == p["route"][0] for e, _ in lanes[sid])
        if label != UNDETERMINED and entered:
            truth[sid] = {"realized_label": label, "exit_number": p["exit_number"], "intended": p["label"]}
    return {"spec": spec, "plan": plan, "frames": frames, "positions": positions, "lanes": lanes, "truth": truth}


def run(recording: Path, video: bool = True) -> dict:
    data = load_3lane_recording(recording)
    spec, frames, positions, truth = data["spec"], data["frames"], data["positions"], data["truth"]
    lane_map = load_lane_map(spec.name)
    engines = {"current": LaneRuleEngine(lane_map), "3lane": LaneRuleEngine3(lane_map)}
    cfg = PerceptionConfig()
    tracks_path = run_perception(recording, cfg)

    report = {"recording": recording.name, "perception": cfg.tag, "vehicles": len(truth),
              "intended_vs_realized": {}, "setup_A": {}, "setup_B": {}}
    for sid, t in truth.items():
        key = f"{t['intended']} -> {t['realized_label']}"
        report["intended_vs_realized"][key] = report["intended_vs_realized"].get(key, 0) + 1
    rows_b_3lane = []
    for name, eng in engines.items():
        pairs_a = []
        for sid, t in truth.items():
            res = eng.evaluate(positions[sid])
            pairs_a.append((t["realized_label"], RULE_TO_LABEL.get(res["label"], UNDETERMINED)))
        report["setup_A"][name] = score(pairs_a)
        rows, stats = ev.setup_b({"frames": frames}, truth, eng, tracks_path)
        report["setup_B"][name] = {**score([(r["true"], r["pred"]) for r in rows]),
                                   **{k: v for k, v in stats.items() if k != "ghosts"},
                                   "exit_accuracy": ev.exit_accuracy(rows)}
        if name == "3lane":
            rows_b_3lane = rows
    report["rows_setup_B_3lane"] = rows_b_3lane
    (recording / "setup_b.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (recording / "setup_b.md").write_text(markdown(report) + "\n", encoding="utf-8")
    print(markdown(report))
    if video:
        from make_video import make_video
        make_video(recording, verdicts={r["sumo_id"]: r["pred"] for r in rows_b_3lane})
    return report


def markdown(r: dict) -> str:
    out = [f"# {r['recording']}: benchmark 1 on CARLA ({r['perception']})", "",
           f"{r['vehicles']} vehicles completed their trip during the recording. Intended -> realized: "
           + ", ".join(f"{k}: {n}" for k, n in sorted(r["intended_vs_realized"].items())), ""]
    for setup in ("setup_A", "setup_B"):
        for name, s in r[setup].items():
            extra = ""
            if setup == "setup_B":
                extra = (f", tracked {s['vehicles_with_a_track']}/{s['vehicles']}, split over 2+ tracks "
                         f"{s['vehicles_split_over_2plus_tracks']}, ghost tracks {s['ghost_tracks']} "
                         f"({s['ghost_tracks_flagged_as_violation']} flagged), exit number right {s['exit_accuracy']}")
            out += [f"## {setup[-1]} · `{name}`: accuracy {s['accuracy']:.1%}, violation recall {s['violation_recall']}, "
                    f"precision {s['violation_precision']}, false accusations {s['false_accusations']}{extra}", "",
                    "| true \\ predicted | " + " | ".join(CLASSES_4) + " | other |", "|---" * (len(CLASSES_4) + 2) + "|"]
            for t in CLASSES_4:
                row = s["confusion"].get(t, {})
                other = ", ".join(f"{p} {n}" for p, n in row.items() if p not in CLASSES_4) or "0"
                out.append(f"| {t} | " + " | ".join(str(row.get(p, 0)) for p in CLASSES_4) + f" | {other} |")
            out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    run(args.recording.resolve(), video=not args.no_video)


if __name__ == "__main__":
    main()
