"""Build the Android app's sample data from GT recordings (roundwatch/simulation/record_dataset.py).

One recording per roundabout. For each, writes to ``assets/roundabouts/<map>/``:
    compliance_results.json, tracks.json   same format as the pipeline's
    roundabout.json                        lanes, roads and cameras, for the top-down map
    clips.json                             start time and legal path of each infraction's clip
and one short H.264 clip per infraction (``res/raw/clip_<map>_<id>.mp4``), cropped around the car, with
the legal path in green and the driven path in red. Positions and boxes are the recording's ground
truth, not perception output.

Usage:
    python tools/make_app_sample.py --recordings data/eval/roundabout_2lane work/eval/app_town03
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import box as rectangle

from roundwatch.compliance.lane_map import LaneMap
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.paths import PROJECT_ROOT
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import CameraPose

APP_MAIN = PROJECT_ROOT / "android" / "app" / "src" / "main"
CAMERAS = ("south", "north")  # shown as CAM 1 and CAM 2, as in the live view
CLIP_SIZE = (512, 288)
# The Windows encoder's bitrate grows with pixels x fps, so half the frame rate halves the file
FRAME_STEP = 2
RED, GREEN = (40, 40, 230), (80, 200, 80)  # BGR
MAP_HALF_SIZE = 90.0  # m of road kept around the centre for the top-down map
PATH_STEP = 5         # frames between trajectory points
VERDICT_KEYS = ("is_compliant", "label", "citation", "confidence", "reason", "features")


def vehicle_class(blueprint: str) -> str:
    if any(name in blueprint for name in ("yamaha", "harley", "kawasaki", "vespa")):
        return "motorcycle"
    return "truck" if any(name in blueprint for name in ("carlacola", "firetruck")) else "car"


def choose_cameras(samples: Sequence[Dict[str, Any]], hold: int = 20) -> List[str]:
    """Camera per frame: the one that sees more of the car, switching at most every ``hold`` frames."""
    def visible(sample: Dict[str, Any], cam: str) -> int:
        return (sample.get(cam) or {}).get("vis_px") or 0

    current = max(CAMERAS, key=lambda c: visible(samples[0], c))
    chosen, since = [], hold
    for sample in samples:
        other = CAMERAS[1 - CAMERAS.index(current)]
        if since >= hold and visible(sample, other) > 1.5 * visible(sample, current):
            current, since = other, 0
        chosen.append(current)
        since += 1
    return chosen


def smooth(values: np.ndarray, window: int = 15) -> np.ndarray:
    """Centred moving average over the rows, with the ends repeated."""
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.column_stack([np.convolve(col, kernel, mode="valid") for col in padded.T])


def draw_path(image: np.ndarray, camera: PinholeCamera, path: Sequence[Tuple[float, float]], color, width: int) -> None:
    if len(path) < 2:
        return
    pixels, depth = camera.project(np.asarray(path))
    for a, b, da, db in zip(pixels, pixels[1:], depth, depth[1:]):
        if min(da, db) > 1.0 and max(np.abs(a).max(), np.abs(b).max()) < 10_000:
            cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), color, width, cv2.LINE_AA)


def polylines(shape) -> List[List[List[float]]]:
    """Point lists of a (multi) polygon's outlines or a (multi) line, in metres."""
    parts = [p for p in getattr(shape, "geoms", [shape]) if not p.is_empty]
    parts = [p.exterior if p.geom_type == "Polygon" else p for p in parts if p.geom_type in ("Polygon", "LineString")]
    return [[[round(x, 2), round(y, 2)] for x, y in p.coords] for p in parts]


def describe_roundabout(lane_map: LaneMap, meta: Dict[str, Any]) -> Dict[str, Any]:
    cx, cy = lane_map.centre
    area = rectangle(cx - MAP_HALF_SIZE, cy - MAP_HALF_SIZE, cx + MAP_HALF_SIZE, cy + MAP_HALF_SIZE)
    return {
        "centre": [round(cx, 2), round(cy, 2)],
        "legs": [{"name": leg.name, "angle_deg": round(leg.angle_deg, 1)} for leg in lane_map.legs],
        "cameras": [meta["cameras"][cam]["position"][:2] for cam in CAMERAS],
        "lanes": [line for lane in lane_map.lanes for line in polylines(lane.polygon.intersection(area))],
        "lines": [line for mark in lane_map.lines for line in polylines(mark.line.intersection(area))],
    }


def write_clip(recording: Path, samples: Sequence[Dict[str, Any]], legal: Sequence[Tuple[float, float]],
               cameras: Dict[str, PinholeCamera], fps: float, out: Path) -> None:
    chosen = choose_cameras(samples)
    # Crop centre and width per frame, smoothed within each stretch filmed by one camera
    views = np.zeros((len(samples), 3))
    for i, (sample, cam) in enumerate(zip(samples, chosen)):
        box = (sample.get(cam) or {}).get("full_box")
        if box:
            views[i] = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, np.clip(4 * (box[2] - box[0]), 640, 1280))
        elif i:
            views[i] = views[i - 1]
    start = 0
    for i in range(1, len(samples) + 1):
        if i == len(samples) or chosen[i] != chosen[start]:
            views[start:i] = smooth(views[start:i])
            start = i

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps / FRAME_STEP, CLIP_SIZE)
    if not writer.isOpened():
        raise RuntimeError("No H.264 encoder available (Windows Media Foundation)")
    driven: List[Tuple[float, float]] = []
    for i, (sample, cam, (cx, cy, crop_w)) in enumerate(zip(samples, chosen, views)):
        driven.append((sample["x"], sample["y"]))
        if i % FRAME_STEP:
            continue
        image = cv2.imread(str(recording / cam / f"{sample['frame']:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(recording / cam / f"{sample['frame']:06d}.jpg")
        draw_path(image, cameras[cam], legal, GREEN, 5)
        draw_path(image, cameras[cam], driven, RED, 5)
        box = (sample.get(cam) or {}).get("vis_box")  # from the segmentation image, so it fits the frame
        if box:
            cv2.rectangle(image, tuple(map(int, box[:2])), tuple(map(int, box[2:])), RED, 3)
        h, w = image.shape[:2]
        cw, ch = int(crop_w), int(crop_w * CLIP_SIZE[1] / CLIP_SIZE[0])
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        view = cv2.resize(image[y0:y0 + ch, x0:x0 + cw], CLIP_SIZE, interpolation=cv2.INTER_AREA)
        cv2.rectangle(view, (0, 0), (78, 26), (30, 30, 30), -1)
        cv2.putText(view, f"CAM {CAMERAS.index(cam) + 1}", (9, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        writer.write(view)
    writer.release()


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

    results, tracks, clips = {}, {}, {}
    for tid, track in enumerate(samples.values(), 1):
        verdict = engine.verdict([(s["x"], s["y"]) for s in track])
        results[str(tid)] = {key: verdict[key] for key in VERDICT_KEYS}
        tracks[str(tid)] = {"track_id": tid, "class_name": vehicle_class(track[0]["type"]),
                            "first_frame": track[0]["frame"], "last_frame": track[-1]["frame"],
                            "trajectory_road": [[round(s["x"], 2), round(s["y"], 2), round(s["frame"] / fps, 2)]
                                                for s in track[::PATH_STEP]]}
        if not verdict["label"].startswith("INFRACTION"):
            continue
        ring = [i for i, s in enumerate(track) if engine.lane_map.locate(s["x"], s["y"]).zone == "ring"]
        margin = int(fps)  # 1 s before entering and after leaving the ring
        window = track[max(0, ring[0] - margin):ring[-1] + margin + 1]
        legal = engine.legal_path(verdict["features"]["entry_leg"], verdict["features"]["exit_leg"])
        clip = app / "res" / "raw" / f"clip_{meta['map']}_{tid}.mp4"
        write_clip(recording, window, legal, cameras, fps, clip)
        clips[str(tid)] = {"start": round(window[0]["frame"] / fps, 2),
                           "legal_path": [[round(float(x), 2), round(float(y), 2)] for x, y in legal]}
        print(f"{clip.name}: {len(window) / fps:.1f} s, {clip.stat().st_size / 1e6:.2f} MB")

    folder = app / "assets" / "roundabouts" / meta["map"]
    folder.mkdir(parents=True)
    for name, data in (("compliance_results", results), ("tracks", tracks), ("clips", clips),
                       ("roundabout", describe_roundabout(engine.lane_map, meta))):
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    print(meta["map"], dict(Counter(r["label"] for r in results.values())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True,
                        help="folders with gt.jsonl, meta.json, south/, north/; one per roundabout")
    parser.add_argument("--app", type=Path, default=APP_MAIN, help="app source folder (default: %(default)s)")
    args = parser.parse_args()

    # The sample is rebuilt as a whole, so no roundabout or clip from an earlier run is left behind
    shutil.rmtree(args.app / "assets" / "roundabouts", ignore_errors=True)
    for old in (args.app / "res" / "raw").glob("clip_*.mp4"):
        old.unlink()
    for recording in args.recordings:
        add_roundabout(recording, args.app)


if __name__ == "__main__":
    main()
