"""Effect of the frame rate on benchmark 1 (setups A and B), from one 20 FPS 3-lane recording.

Every k-th frame of a 20 FPS recording is exactly what a 20/k FPS recording shows (SUMO keeps its
0.05 s step; CARLA would just render fewer of them), so no new recording is needed. For each rate:

    A  rule engines on the true positions of the kept frames only
    B  the perception stack run on the kept frames only: YOLO11s + BoT-SORT per camera + fusion

Settings that count frames are kept equal *in seconds*: BoT-SORT's ``track_buffer`` (40 frames =
2 s at 20 FPS) is scaled to 40/k. The fusion gets the original frame numbers and dt = 0.05 s, so
its time logic (velocity, lost-track gates, expiry after 2 s) is already in seconds. One setting
stays a count: a vehicle gets an ID after ``min_hits`` = 2 observations (0.1 s at 20 FPS, 1 s at
2 FPS). The ground truth always comes from the full 20 Hz SUMO lanes, so it is the same for every
rate.

20 FPS uses the perception already cached by run_setup_b.py (same stack and settings).

Output: <recording>/fps_sweep/  (per rate: tracks.jsonl, camera_tracks.jsonl, botsort.yaml),
fps_sweep.json, fps_sweep.md

Usage:
    python experiments/roundabout_3lane/fps_sweep.py work/experiments/roundabout_3lane/rec_s101_ClearNoon
    python experiments/roundabout_3lane/fps_sweep.py <recording> --strides 1 2 4 10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from rules_3lane import RULE_TO_LABEL, UNDETERMINED, LaneRuleEngine3  # noqa: E402
from run_benchmark import score  # noqa: E402
from run_setup_b import ev, load_3lane_recording  # noqa: E402  (ev: evaluate, taught the new class)

from roundwatch.bench.lane_compliance.perceive import (  # noqa: E402
    CAMS, PerceptionConfig, _camera_track, _fused, make_fusion, perception_dir,
)
from roundwatch.compliance.lane_map import load_lane_map  # noqa: E402
from roundwatch.compliance.lane_rules import LaneRuleEngine  # noqa: E402
from roundwatch.paths import PROJECT_ROOT  # noqa: E402

BASE_FPS = 20.0
TRACK_BUFFER_20FPS = 40


def botsort_cfg(stride: int, out: Path, cfg: PerceptionConfig) -> Path:
    text = (PROJECT_ROOT / cfg.tracker_cfg).read_text(encoding="utf-8")
    buffer = max(1, round(TRACK_BUFFER_20FPS / stride))
    text = re.sub(r"(?m)^track_buffer:\s*\d+", f"track_buffer: {buffer}", text)
    path = out / "botsort.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def perceive_strided(recording: Path, frames: List[dict], stride: int, out: Path, cfg: PerceptionConfig) -> dict:
    """run_perception on the kept frames only; returns timing. Writes out/tracks.jsonl."""
    from roundwatch.perception.detector import VehicleDetector

    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    W, H = cfg.res
    tracker = str(botsort_cfg(stride, out, cfg))
    recorded = [c for c in CAMS if c in meta["cameras"]]
    detectors = {c: VehicleDetector(model_name=cfg.model, confidence_thresh=cfg.conf, device="cuda:0", imgsz=cfg.imgsz)
                 for c in recorded}
    fusion = make_fusion(recording, cfg)
    t0 = time.time()
    with (out / "tracks.jsonl").open("w", encoding="utf-8") as fh, \
            (out / "camera_tracks.jsonl").open("w", encoding="utf-8") as cam_fh:
        for i, frame in enumerate(frames):
            per_cam: Dict[str, list] = {c: [] for c in CAMS}
            for c in recorded:
                img = cv2.imread(str(recording / c / f"{frame['frame']:06d}.jpg"))
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                per_cam[c] = detectors[c].track(img, tracker_cfg=tracker)
            cam_fh.write(json.dumps({"frame": frame["frame"], **{c: [_camera_track(t) for t in per_cam[c]] for c in CAMS}}) + "\n")
            # original frame numbers + 20 FPS dt: the fusion's gaps and velocities stay in seconds
            active = fusion.update(per_cam["south"], per_cam["north"], frame_idx=frame["frame"], dt=1.0 / BASE_FPS,
                                   pane_w=W, height=H)
            fh.write(json.dumps({"frame": frame["frame"], "tracks": _fused(active)}) + "\n")
            if (i + 1) % 500 == 0:
                print(f"[fps] stride {stride}: {i + 1}/{len(frames)} frames ({(i + 1) / (time.time() - t0):.1f} fps)")
    secs = time.time() - t0
    return {"frames": len(frames), "seconds": round(secs, 1), "ms_per_frame": round(1000 * secs / len(frames), 1)}


def local_ids(camera_tracks: Path) -> Dict[str, int]:
    """Distinct BoT-SORT ids per camera: more ids for the same cars = more track breaks."""
    ids = {c: set() for c in CAMS}
    for line in camera_tracks.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            for c in CAMS:
                ids[c].update(t["track_id"] for t in row.get(c, []))
    return {c: len(v) for c, v in ids.items()}


def run(recording: Path, strides: List[int], force: bool = False) -> dict:
    data = load_3lane_recording(recording)
    frames, truth = data["frames"], data["truth"]
    lane_map = load_lane_map(data["spec"].name)
    engines = {"current": LaneRuleEngine(lane_map), "3lane": LaneRuleEngine3(lane_map)}
    cfg = PerceptionConfig()
    root = recording / "fps_sweep"
    results = {}
    for k in strides:
        fps = BASE_FPS / k
        sub = frames[::k]
        if k == 1:
            out = perception_dir(recording, cfg)
            timing = json.loads((out / "config.json").read_text(encoding="utf-8"))
            timing = {"frames": timing["frames"], "seconds": timing["seconds"],
                      "ms_per_frame": round(1000 * timing["seconds"] / timing["frames"], 1),
                      "note": "cached run_setup_b perception; CARLA was still running for part of it"}
        else:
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
                positions.setdefault(v["sumo_id"], []).append((v["x"], v["y"]))
        entry = {"fps": fps, "stride": k, "perception": timing, "local_ids_per_camera": local_ids(out / "camera_tracks.jsonl"),
                 "setup_A": {}, "setup_B": {}}
        for name, eng in engines.items():
            pairs = []
            for sid, t in truth.items():
                traj = positions.get(sid, [])
                res = eng.evaluate(traj) if len(traj) >= 2 else {"label": ""}
                pairs.append((t["realized_label"], RULE_TO_LABEL.get(res["label"], UNDETERMINED)))
            entry["setup_A"][name] = score(pairs)
            rows, stats = ev.setup_b({"frames": sub}, truth, eng, out / "tracks.jsonl")
            s = score([(r["true"], r["pred"]) for r in rows])
            s.update({k2: v for k2, v in stats.items() if k2 != "ghosts"})
            s["exit_accuracy"] = ev.exit_accuracy(rows)
            s["missed"] = sum(r["pred"] == ev.MISSED for r in rows)
            s["unjudged"] = sum(r["pred"] == UNDETERMINED for r in rows)
            s["points_per_vehicle_median"] = sorted(r["points"] for r in rows)[len(rows) // 2]
            if name == "3lane":
                s["wrong"] = [{"sumo_id": r["sumo_id"], "true": r["true"], "pred": r["pred"], "points": r["points"],
                               "tracks": r.get("tracks")} for r in rows if r["true"] != r["pred"]]
            entry["setup_B"][name] = s
        results[f"{fps:g}"] = entry
        b = entry["setup_B"]["3lane"]
        print(f"[fps] {fps:g} FPS: B/3lane accuracy {b['accuracy']:.1%}, recall {b['violation_recall']}, "
              f"precision {b['violation_precision']}, missed {b['missed']}, split {b['vehicles_split_over_2plus_tracks']}")
    report = {"recording": recording.name, "vehicles": len(truth), "rates": results}
    (root).mkdir(exist_ok=True)
    (root / "fps_sweep.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    md = markdown(report)
    (root / "fps_sweep.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return report


def markdown(r: dict) -> str:
    rates = sorted(r["rates"].values(), key=lambda e: -e["fps"])
    col = " | ".join(f"{e['fps']:g} FPS" for e in rates)
    sep = "|---" * (len(rates) + 1) + "|"

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(e) for e in rates) + " |"

    def pct(v):
        return "–" if v is None else f"{v:.1%}"

    B = lambda e: e["setup_B"]["3lane"]  # noqa: E731
    out = [f"# Frame-rate sweep: {r['recording']} ({r['vehicles']} vehicles)", "",
           "Same recording, every k-th frame kept. Ground truth from the full 20 Hz SUMO lanes. "
           "BoT-SORT track_buffer scaled to stay 2 s.", "",
           "## Setup B (YOLO11s + BoT-SORT + fusion), `3lane` engine", "",
           f"| | {col} |", sep,
           row("accuracy", lambda e: pct(B(e)["accuracy"])),
           row("violation recall", lambda e: pct(B(e)["violation_recall"])),
           row("violation precision", lambda e: pct(B(e)["violation_precision"])),
           row("false accusations", lambda e: str(B(e)["false_accusations"])),
           row("vehicles never tracked", lambda e: str(B(e)["missed"])),
           row("tracked but not judged", lambda e: str(B(e)["unjudged"])),
           row("vehicles split over 2+ tracks", lambda e: str(B(e)["vehicles_split_over_2plus_tracks"])),
           row("ghost tracks (flagged)", lambda e: f"{B(e)['ghost_tracks']} ({B(e)['ghost_tracks_flagged_as_violation']})"),
           row("exit number right", lambda e: pct(B(e)["exit_accuracy"])),
           row("fused tracks", lambda e: str(B(e)["tracks"])),
           row("BoT-SORT ids south / north", lambda e: f"{e['local_ids_per_camera']['south']} / {e['local_ids_per_camera']['north']}"),
           row("median points per vehicle", lambda e: str(B(e)["points_per_vehicle_median"])),
           row("recall per class: C1 / C2+ / OUTER / MIDDLE", lambda e: " / ".join(
               pct(B(e)["per_class"][c]["recall"]) for c in B(e)["per_class"])),
           "", "## Setup B, `current` engine (3 classes; every middle misuse is a miss by design)", "",
           f"| | {col} |", sep,
           row("accuracy", lambda e: pct(e["setup_B"]["current"]["accuracy"])),
           row("violation recall", lambda e: pct(e["setup_B"]["current"]["violation_recall"])),
           row("false accusations", lambda e: str(e["setup_B"]["current"]["false_accusations"])),
           "", "## Setup A (true positions of the kept frames)", "",
           f"| | {col} |", sep,
           row("`3lane` accuracy", lambda e: pct(e["setup_A"]["3lane"]["accuracy"])),
           row("`3lane` false accusations", lambda e: str(e["setup_A"]["3lane"]["false_accusations"])),
           row("`current` accuracy", lambda e: pct(e["setup_A"]["current"]["accuracy"])),
           "", "## Cost", "",
           f"| | {col} |", sep,
           row("frames per camera", lambda e: str(e["perception"]["frames"])),
           row("perception time (both cameras)", lambda e: f"{e['perception']['seconds'] / 60:.1f} min"),
           row("ms per frame", lambda e: str(e["perception"]["ms_per_frame"])),
           row("CARLA recording time (est., 6.4 frames/s rendered)", lambda e: f"{e['perception']['frames'] / 6.4 / 60:.0f} min"),
           ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4, 10])
    ap.add_argument("--force", action="store_true", help="re-run perception even if cached")
    args = ap.parse_args()
    run(args.recording.resolve(), args.strides, args.force)


if __name__ == "__main__":
    main()
