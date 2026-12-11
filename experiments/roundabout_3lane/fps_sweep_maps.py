"""Frame-rate sweep on recordings of the registered maps (roundabout_2lane, roundabout_oval, town03).

Same method as fps_sweep.py (every k-th frame of a 20 FPS recording, BoT-SORT track_buffer scaled
to stay 2 s, fusion fed the original frame numbers), scored exactly like benchmark 1's evaluator
(roundwatch/bench/lane_compliance/evaluate.py): realized labels from the recording, the lane-map
rule engine, 3 classes (a direct cutoff counts as the compliant label for its exit), ghost tracks
flagged as violations counted as false accusations.

20 FPS is recomputed too (into fps_sweep/fps20), with the current code, so every rate is run by
the same code; the recording's cached perception/ folder is not touched.

Output: <recording>/fps_sweep/ (per rate: tracks, timing), fps_sweep.json, fps_sweep.md, and a
combined table in work/experiments/roundabout_3lane/fps_sweep_maps.md

Usage:
    python experiments/roundabout_3lane/fps_sweep_maps.py work/eval/s101__roundabout_2lane__ClearNoon ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fps_sweep import BASE_FPS, local_ids, perceive_strided  # noqa: E402

import roundwatch.bench.lane_compliance.evaluate as ev  # noqa: E402
from roundwatch.bench.lane_compliance.perceive import PerceptionConfig  # noqa: E402

# fps_sweep imports run_setup_b, which adds the 3-lane class to the evaluator in memory: restore
# the evaluator's own violation classes for the registered maps.
ev.VIOLATIONS = (ev.INF_OUTER_MISUSE, ev.INF_DIRECT_CUTOFF)
OUT_DIR = Path("work/experiments/roundabout_3lane")


def sweep(recording: Path, strides: List[int], force: bool = False) -> dict:
    rec = ev.load_recording(recording)
    geometry = ev.make_geometry(rec["map"], "lane_map")
    labels = ev.recorded_labels(rec)
    truth = {sid: info for sid, info in labels.items() if info["realized_label"] in ev.CLASSES}
    cfg = PerceptionConfig()
    root = recording / "fps_sweep"
    rates = {}
    for k in strides:
        fps = BASE_FPS / k
        sub = rec["frames"][::k]
        out = root / f"fps{fps:g}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "tracks.jsonl").exists() and (out / "timing.json").exists() and not force:
            timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
        else:
            timing = perceive_strided(recording, sub, k, out, cfg)
            (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")

        positions: Dict[str, list] = {}
        for f in sub:
            for v in f["vehicles"]:
                positions.setdefault(v["sumo_id"], []).append((f["frame"], v["x"], v["y"]))
        rows_a = ev.setup_a({**rec, "positions": positions}, truth, geometry)
        ev.collapse_rows(rows_a)
        a = ev.score([(r["true"], r["pred"]) for r in rows_a], classes=ev.CLASSES_3)

        rows, stats = ev.setup_b({**rec, "frames": sub}, truth, geometry, out / "tracks.jsonl")
        ev.collapse_rows(rows)
        for g in stats["ghosts"]:
            g["pred"] = ev.to_3class(g["pred"], None)
        stats["ghost_tracks_flagged_as_violation"] = sum(1 for g in stats["ghosts"] if g["pred"] in ev.VIOLATIONS)
        b = ev.score([(r["true"], r["pred"]) for r in rows], stats["ghost_tracks_flagged_as_violation"],
                     classes=ev.CLASSES_3)
        rates[f"{fps:g}"] = {
            "fps": fps, "perception": timing, "local_ids_per_camera": local_ids(out / "camera_tracks.jsonl"),
            "setup_A": {"accuracy": a["accuracy"], "violation": a["violation"]},
            "setup_B": {"accuracy": b["accuracy"], "coverage": b["coverage"], "violation": b["violation"],
                        "per_class_recall": {c: b["per_class"][c]["recall"] for c in ev.CLASSES_3},
                        "missed": sum(r["pred"] == ev.MISSED for r in rows),
                        "unjudged": sum(r["pred"] == ev.UNDETERMINED for r in rows),
                        "split": stats["vehicles_split_over_2plus_tracks"], "ghosts": stats["ghost_tracks"],
                        "ghosts_flagged": stats["ghost_tracks_flagged_as_violation"], "tracks": stats["tracks"],
                        "exit_accuracy": ev.exit_accuracy(rows)},
        }
        s = rates[f"{fps:g}"]["setup_B"]
        print(f"[fps] {recording.name} {fps:g} FPS: B accuracy {s['accuracy']:.1%}, recall {s['violation']['recall']}, "
              f"precision {s['violation']['precision']}, false acc {s['violation']['false_accusations']}, missed {s['missed']}",
              flush=True)
    report = {"recording": recording.name, "map": rec["map"], "vehicles": len(truth), "rates": rates}
    (root / "fps_sweep.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (root / "fps_sweep.md").write_text(markdown([report]) + "\n", encoding="utf-8")
    return report


def pct(v) -> str:
    return "–" if v is None else f"{v:.1%}"


def markdown(reports: List[dict]) -> str:
    out = ["# Frame-rate sweep on the registered maps (benchmark 1, setup B, lane-map engine, 3 classes)", "",
           "Every k-th frame of the 20 FPS recording; BoT-SORT track_buffer scaled to stay 2 s; all rates run by "
           "the same code. Setup A (true positions) is listed for reference.", ""]
    for r in reports:
        rates = sorted(r["rates"].values(), key=lambda e: -e["fps"])
        cols = " | ".join(f"{e['fps']:g} FPS" for e in rates)

        def row(name, fn):
            return f"| {name} | " + " | ".join(fn(e) for e in rates) + " |"

        B = lambda e: e["setup_B"]  # noqa: E731
        out += [f"## {r['recording']} ({r['vehicles']} vehicles)", "", f"| | {cols} |", "|---" * (len(rates) + 1) + "|",
                row("accuracy", lambda e: pct(B(e)["accuracy"])),
                row("violation recall", lambda e: pct(B(e)["violation"]["recall"])),
                row("violation precision", lambda e: pct(B(e)["violation"]["precision"])),
                row("false accusations (from ghosts)", lambda e: f"{B(e)['violation']['false_accusations']} "
                                                                 f"({B(e)['violation']['false_accusations_from_ghost_tracks']})"),
                row("judged (coverage)", lambda e: pct(B(e)["coverage"])),
                row("never tracked / not judged", lambda e: f"{B(e)['missed']} / {B(e)['unjudged']}"),
                row("split over 2+ tracks", lambda e: str(B(e)["split"])),
                row("ghost tracks", lambda e: str(B(e)["ghosts"])),
                row("exit number right", lambda e: pct(B(e)["exit_accuracy"])),
                row("BoT-SORT ids south / north", lambda e: f"{e['local_ids_per_camera']['south']} / {e['local_ids_per_camera']['north']}"),
                row("recall C1 / C2+ / OUTER", lambda e: " / ".join(pct(v) for v in B(e)["per_class_recall"].values())),
                row("setup A accuracy", lambda e: pct(e["setup_A"]["accuracy"])),
                row("perception time", lambda e: f"{e['perception']['seconds'] / 60:.1f} min"),
                ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--strides", type=int, nargs="+", default=[10, 4, 2, 1])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    reports = [sweep(r.resolve(), args.strides, args.force) for r in args.recordings]
    three = OUT_DIR / "rec_s101_ClearNoon" / "fps_sweep" / "fps_sweep.json"
    md = markdown(reports)
    (OUT_DIR / "fps_sweep_maps.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    if three.exists():
        print(f"(3-lane sweep: {three.parent / 'fps_sweep.md'})")


if __name__ == "__main__":
    main()
