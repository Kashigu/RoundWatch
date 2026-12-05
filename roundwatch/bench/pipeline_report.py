"""The pipeline run's own report: what this run produced, and how well it tracked if there is ground truth.

Written by ``roundwatch/pipeline.py`` as ``benchmark_report.json`` next to ``tracks.json`` and
``compliance_results.json``. Everything in it comes from the run itself:

    run          when, which video and map, frames, processing speed
    verdicts     how many vehicles got each lane-rule label (from compliance_results.json)
    tracking     only with ground truth for the video: CLEAR MOT in road coordinates. Each fused
                 track's road position is matched frame by frame to the true positions of the
                 vehicles inside the map's tracking area that a camera sees (gate ``gate_m``). MOTA = 1 - (misses +
                 false positives + ID switches) / true positions; it can be negative.
                 Without ground truth: ``{"status": "no ground truth"}``, no number.

Ground truth formats: the co-simulation recorder's list (``carla_sumo_gt.json``: rows with
``frame_idx``, ``vehicle_id``, ``x``, ``y``) or record_dataset.py's ``gt.jsonl`` (one frame per line).

Benchmarks with fixed data live elsewhere: lane compliance in roundwatch/bench/lane_compliance
(docs/benchmark_results/benchmark1/), detection + tracking per camera in roundwatch/bench/tracking.py.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Point2 = Tuple[float, float]


def load_ground_truth(path: str | Path, visible_only: bool = True) -> Dict[int, Dict[Any, Point2]]:
    """frame -> {vehicle id: (x, y)} from either ground-truth format. With ``visible_only`` a
    vehicle counts only in frames where at least one camera sees it (it has a box there)."""
    path = Path(path)
    frames: Dict[int, Dict[Any, Point2]] = defaultdict(dict)
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    fr = json.loads(line)
                    for v in fr.get("vehicles", []):
                        if visible_only and not (v.get("south") or v.get("north")):
                            continue
                        frames[int(fr["frame"])][v.get("carla_id", v.get("sumo_id"))] = (float(v["x"]), float(v["y"]))
    else:
        with open(path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                if visible_only and not (r.get("bbox_south") or r.get("bbox_north")):
                    continue
                frames[int(r["frame_idx"])][r["vehicle_id"]] = (float(r["x"]), float(r["y"]))
    return dict(frames)


def tracks_by_frame(tracks: Dict[Any, Dict[str, Any]], fps: float) -> Dict[int, Dict[Any, Point2]]:
    """frame -> {track id: (x, y)} from tracks.json's ``trajectory_road`` ([x, y, t] with t = frame / fps)."""
    frames: Dict[int, Dict[Any, Point2]] = defaultdict(dict)
    for tid, t in tracks.items():
        for x, y, ts in t.get("trajectory_road", []):
            frames[int(round(ts * fps))][tid] = (float(x), float(y))
    return dict(frames)


def road_mot(gt: Dict[int, Dict[Any, Point2]], trk: Dict[int, Dict[Any, Point2]], frames: Sequence[int],
             roi: Tuple[Point2, float], gate_m: float = 4.0) -> Dict[str, Any]:
    """CLEAR MOT in road coordinates over ``frames``, counting only positions inside ``roi``
    ((centre, radius) in metres). Optimal matching per frame within ``gate_m``."""
    from roundwatch.bench.tracking import assign  # min-cost matching (lap), as the tracking evaluator

    (cx, cy), radius = roi

    def inside(p: Point2) -> bool:
        return math.hypot(p[0] - cx, p[1] - cy) <= radius

    n_gt = misses = false_pos = switches = matches = 0
    err_sum = 0.0
    last_track: Dict[Any, Any] = {}
    seen_vehicles, tracked_vehicles = set(), set()
    for f in frames:
        g = {k: p for k, p in gt.get(f, {}).items() if inside(p)}
        t = {k: p for k, p in trk.get(f, {}).items() if inside(p)}
        n_gt += len(g)
        seen_vehicles.update(g)
        gk, tk = list(g), list(t)
        pairs: List[Tuple[int, int]] = []
        if gk and tk:
            cost = np.array([[math.dist(g[a], t[b]) for b in tk] for a in gk])
            pairs = assign(cost, gate_m + 1e-9)
        for i, j in pairs:
            vid, tid = gk[i], tk[j]
            matches += 1
            err_sum += math.dist(g[vid], t[tid])
            tracked_vehicles.add(vid)
            if vid in last_track and last_track[vid] != tid:
                switches += 1
            last_track[vid] = tid
        misses += len(gk) - len(pairs)
        false_pos += len(tk) - len(pairs)
    if n_gt == 0:
        return {"status": "no ground-truth positions inside the tracking area"}
    return {
        "status": "measured",
        "mota": round(1.0 - (misses + false_pos + switches) / n_gt, 4),
        "id_switches": switches,
        "misses": misses,
        "false_positives": false_pos,
        "true_positions": n_gt,
        "matches": matches,
        "mean_position_error_m": round(err_sum / matches, 2) if matches else None,
        "vehicles_in_area": len(seen_vehicles),
        "vehicles_tracked": len(tracked_vehicles),
        "gate_m": gate_m,
        "tracking_area": {"centre": [cx, cy], "radius_m": radius},
    }


def run_benchmark_report(
    tracks_path: str | Path,
    compliance_path: str | Path,
    output_report_path: str | Path,
    map_name: str,
    tracking_roi: Tuple[Point2, float],
    video: str = "",
    fps: float = 20.0,
    frames_processed: int = 0,
    processing_fps: Optional[float] = None,
    gt_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Write ``benchmark_report.json`` for one pipeline run and print a short summary."""
    with open(tracks_path, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    verdicts: Counter = Counter()
    if Path(compliance_path).exists():
        with open(compliance_path, "r", encoding="utf-8") as f:
            verdicts = Counter(v.get("label", "?") for v in json.load(f).values())

    if gt_path and Path(gt_path).exists():
        tracking = road_mot(load_ground_truth(gt_path), tracks_by_frame(tracks, fps), range(frames_processed),
                            tracking_roi)
        tracking["ground_truth"] = str(gt_path)
    else:
        tracking = {"status": "no ground truth"}

    report = {
        "run": {
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "video": str(video),
            "map": map_name,
            "frames": frames_processed,
            "processing_fps": processing_fps,
        },
        "vehicles": len(tracks),
        "verdicts": dict(sorted(verdicts.items())),
        "tracking": tracking,
    }
    Path(output_report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print(f"RUN REPORT: {map_name}, {frames_processed} frames, {len(tracks)} vehicles")
    print("-" * 65)
    for label, n in report["verdicts"].items():
        print(f"  {label:<26} {n}")
    if tracking.get("status") == "measured":
        print(f"Tracking (road plane, {tracking['gate_m']} m gate, vs {Path(str(gt_path)).name}):")
        print(f"  MOTA {tracking['mota']:.3f} | ID switches {tracking['id_switches']} | misses {tracking['misses']} | "
              f"false positives {tracking['false_positives']} | of {tracking['true_positions']} true positions")
        print(f"  vehicles tracked {tracking['vehicles_tracked']}/{tracking['vehicles_in_area']} | "
              f"mean position error {tracking['mean_position_error_m']} m")
    else:
        print(f"Tracking: {tracking['status']} (pass --gt to score it)")
    print("=" * 65)
    print(f"Report saved to: {output_report_path}\n")
    return report
