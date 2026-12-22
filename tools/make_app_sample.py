"""Build the Android app's sample data from GT recordings (roundwatch/simulation/record_dataset.py).

One recording per roundabout. For each, writes to ``assets/roundabouts/<map>/`` the same data the live feed
serves (roundwatch/app_feed.py):
    compliance_results.json, tracks.json   same format as the pipeline's
    roundabout.json                        lanes, roads and cameras, for the top-down map
    infractions.json                       legal path of each infraction
    snapshots/<id>.jpg                     one image per infraction: driven path in red, legal path in green
Positions and boxes are the recording's ground truth, not perception output.

Usage:
    python tools/make_app_sample.py --recordings data/eval/roundabout_2lane work/eval/app_town03
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2

from roundwatch.app_feed import describe_roundabout, vehicle_entry
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.paths import PROJECT_ROOT
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import CameraPose
from roundwatch.visualization.snapshot import fully_visible, render_snapshot

APP_MAIN = PROJECT_ROOT / "android" / "app" / "src" / "main"
CAMERAS = ("south", "north")  # CAM 1 and CAM 2, as in the live view


def vehicle_class(blueprint: str) -> str:
    if any(name in blueprint for name in ("yamaha", "harley", "kawasaki", "vespa")):
        return "motorcycle"
    return "truck" if any(name in blueprint for name in ("carlacola", "firetruck")) else "car"


def add_roundabout(recording: Path, app: Path) -> None:
    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    engine = LaneRuleEngine.for_map(meta["map"])
    cameras = {cam: PinholeCamera.from_pose(CameraPose(**meta["cameras"][cam]), meta["width"], meta["height"], meta["fov"])
               for cam in CAMERAS}

    samples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for line in (recording / "gt.jsonl").read_text(encoding="utf-8").splitlines():
        frame = json.loads(line)
        for vehicle in frame["vehicles"]:
            samples[vehicle["sumo_id"]].append({**vehicle, "frame": frame["frame"]})

    folder = app / "assets" / "roundabouts" / meta["map"]
    (folder / "snapshots").mkdir(parents=True)
    results, tracks, infractions = {}, {}, {}
    for tid, track in enumerate(samples.values(), 1):
        driven = [(s["x"], s["y"]) for s in track]
        verdict = engine.verdict(driven)
        results[str(tid)], tracks[str(tid)] = vehicle_entry(
            tid, verdict, vehicle_class(track[0]["type"]), [(s["x"], s["y"], s["frame"] / fps) for s in track], fps)
        if not verdict["label"].startswith("INFRACTION"):
            continue
        # The frame in which the car, on the ring, is most visible
        on_ring = [s for s in track if engine.lane_map.locate(s["x"], s["y"]).zone == "ring"]
        def view(sample_cam):
            box = sample_cam[0][sample_cam[1]]
            whole = box["full_box"] or box["vis_box"]
            return box["vis_box"] is not None, fully_visible(whole, meta["width"], meta["height"]), box.get("vis_px") or 0

        sample, cam = max(((s, c) for s in on_ring for c in CAMERAS if s.get(c)), key=view)
        image = cv2.imread(str(recording / cam / f"{sample['frame']:06d}.jpg"))
        legal = engine.legal_path(verdict["features"]["entry_leg"], verdict["features"]["exit_leg"])
        # vis_box comes from the segmentation image, so it fits what is visible
        snapshot = render_snapshot(image, cameras[cam], driven, legal, sample[cam].get("vis_box"), CAMERAS.index(cam) + 1)
        cv2.imwrite(str(folder / "snapshots" / f"{tid}.jpg"), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 85])
        infractions[str(tid)] = {"legal_path": [[round(float(x), 2), round(float(y), 2)] for x, y in legal],
                                 "snapshot": True}

    positions = [meta["cameras"][cam]["position"][:2] for cam in CAMERAS]
    for name, data in (("compliance_results", results), ("tracks", tracks), ("infractions", infractions),
                       ("roundabout", describe_roundabout(engine.lane_map, meta["map"], positions))):
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in (folder / "snapshots").iterdir()) / 1e6
    print(meta["map"], dict(Counter(r["label"] for r in results.values())), f"images {size:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True,
                        help="folders with gt.jsonl, meta.json, south/, north/; one per roundabout")
    parser.add_argument("--app", type=Path, default=APP_MAIN, help="app source folder (default: %(default)s)")
    args = parser.parse_args()

    # The sample is rebuilt as a whole, so nothing from an earlier run is left behind
    shutil.rmtree(args.app / "assets" / "roundabouts", ignore_errors=True)
    for old in (args.app / "res" / "raw").glob("clip_*.mp4"):  # videos of earlier versions of the app
        old.unlink()
    for recording in args.recordings:
        add_roundabout(recording, args.app)


if __name__ == "__main__":
    main()
