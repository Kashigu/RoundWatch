"""How well does the real-time lane change detector (roundwatch/blinkers/runtime.py) find the true lane changes and ring exits?

Plan step 3 (docs/blinkers/cnn_plan.md). Reads one run of a blinker recording (record_pair.py: <run>/gt.jsonl and the
south/north frames) and compares the detector's lane changes with the true ones.

The true lane changes are SUMO's: each car's SUMO lane, looked up in the lane map, which knows which ring lane every
junction lane belongs to. The dataset's finder (roundwatch/blinkers/lane_changes.py) compares lane numbers on one
SUMO edge only, so it misses a change made as the car moves onto the next edge; the report counts how many. A true
ring exit is a car whose SUMO lane goes from a ring lane to an exit lane, dated to the first frame its true position is
off the ring: SUMO gives it the exit's lane where the junction starts, 1 to 3 s earlier. Exits get their own row.

    --positions gt       the detector gets the simulator's true positions: tests the detector and the lane map alone
    --positions tracked  YOLO + BoT-SORT + the cross-camera fusion, set up as in roundwatch/pipeline.py, give the
                         positions; the first run saves them in work/blinkers/lane_changes/, later runs reuse them

A tracked vehicle is taken to be the true car nearest to it in the same frame (within MATCH_DISTANCE_M). A detected
change is right when its car has a true lane change within MATCH_WINDOW_FRAMES of it. A true change that was not
found is "not tracked" when no track was that car around that time, otherwise "missed". Several values of
--settle-frames and --line-distance print one row each; with one of each, the misses and false changes are listed.

Usage (repo root):
    python tools/blinkers/lane_change_accuracy.py data/blinkers/recordings/<recording> --positions gt
    python tools/blinkers/lane_change_accuracy.py data/blinkers/recordings/<recording> --positions tracked
    python tools/blinkers/lane_change_accuracy.py <recording> --positions tracked --settle-frames 3 5 8 --line-distance 0.3 0.5
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2

from roundwatch.blinkers.lane_changes import LaneChange, find_lane_changes
from roundwatch.blinkers.rule import LANE_CHANGE, RING_EXIT
from roundwatch.blinkers.runtime import (MAX_GAP_FRAMES, MIN_FRAMES_IN_OLD_LANE, MIN_LINE_DISTANCE_M, SETTLE_FRAMES,
                                         DetectedLaneChange, LaneChangeDetector)
from roundwatch.compliance.lane_map import LaneMap, load_lane_map
from roundwatch.paths import WORK_DIR
from roundwatch.perception.detector import VehicleDetector
from roundwatch.perception.tracker import DynamicMultiCameraTracker
from roundwatch.simulation.maps import get_map

# Constants
OUTPUT_DIR = WORK_DIR / "blinkers" / "lane_changes"  # saved tracked positions
CAMERA_NAMES = ("south", "north")
FRAME_FILE = "{frame:06d}.jpg"
YOLO_MODEL, DEVICE, CONFIDENCE = "yolo11s.pt", "cuda:0", 0.25  # as roundwatch/pipeline.py
TRACKER_MAX_AGE_S, TRACKER_MIN_HITS, TRACKER_MIN_CONFIRM_DISP_M = 2.25, 3, 1.8  # as roundwatch/pipeline.py
MATCH_DISTANCE_M = 3.0  # a tracked vehicle is the true car nearest to it, if this close
MATCH_WINDOW_FRAMES = 40  # frames between a detected change and the true one it is matched to (2 s at 20 FPS):
                          # SUMO numbers the new lane when the move starts, the car crosses the line ~1 s later
SAME_CHANGE_FRAMES = 5  # the two ground truths date one change this close
PROGRESS_EVERY_FRAMES = 500


# ---------------------------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------------------------

def read_ground_truth(run_dir: Path) -> list[dict]:
    with open(run_dir / "gt.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def true_positions(frames: list[dict]) -> dict[str, list[tuple[int, float, float]]]:
    """sumo id -> (frame, x, y) of every frame."""
    positions: dict = defaultdict(list)
    for record in frames:
        for vehicle in record["vehicles"]:
            positions[vehicle["sumo_id"]].append((record["frame"], vehicle["x"], vehicle["y"]))
    return positions


def track_run(run_dir: Path, meta: dict, map_name: str, frame_count: int) -> list[dict]:
    """(frame, id, x, y) of every confirmed vehicle in every frame, from YOLO + BoT-SORT + the fusion."""
    spec, cameras = get_map(map_name), meta["cameras"]
    fps = meta["fps"]
    tracker = DynamicMultiCameraTracker(
        cam_pos_s=cameras["south"]["position"], cam_rot_s=cameras["south"]["rotation"],
        cam_pos_n=cameras["north"]["position"], cam_rot_n=cameras["north"]["rotation"],
        max_age_frames=int(round(TRACKER_MAX_AGE_S * fps)), min_hits=TRACKER_MIN_HITS,
        roi_center=spec.tracking_roi[0], roi_radius=spec.tracking_roi[1],
        min_confirm_disp_m=TRACKER_MIN_CONFIRM_DISP_M)
    detectors = {camera: VehicleDetector(model_name=YOLO_MODEL, confidence_thresh=CONFIDENCE, device=DEVICE)
                 for camera in CAMERA_NAMES}  # one each: BoT-SORT keeps its state in the model

    rows, start_time = [], time.time()
    for frame in range(frame_count):
        images = {camera: cv2.imread(str(run_dir / camera / FRAME_FILE.format(frame=frame))) for camera in CAMERA_NAMES}
        if any(image is None for image in images.values()):
            raise FileNotFoundError(f"frame {frame} is missing in {run_dir}")
        camera_tracks = {camera: detectors[camera].track(images[camera]) for camera in CAMERA_NAMES}
        active = tracker.update(tracks_s=camera_tracks["south"], tracks_n=camera_tracks["north"], frame_idx=frame,
                                dt=1.0 / fps, pane_w=meta["width"], height=meta["height"])
        rows += [{"frame": frame, "id": vehicle["id"], "x": round(vehicle["road"][0], 3),
                  "y": round(vehicle["road"][1], 3)} for vehicle in active]
        if (frame + 1) % PROGRESS_EVERY_FRAMES == 0:
            print(f"[track] {frame + 1}/{frame_count} frames, {(frame + 1) / (time.time() - start_time):.1f} FPS",
                  flush=True)
    return rows


def load_or_track(recording: Path, run: str, meta: dict, map_name: str, frame_count: int, retrack: bool) -> list[dict]:
    cache = OUTPUT_DIR / f"{recording.name}__{run}__{frame_count}f_tracked.json"
    if cache.is_file() and not retrack:
        print(f"[track] reusing {cache}")
        return json.loads(cache.read_text(encoding="utf-8"))
    rows = track_run(recording / run, meta, map_name, frame_count)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    print(f"[track] saved {cache}")
    return rows


def true_lane_changes(frames: list[dict], lane_map: LaneMap) -> list[LaneChange]:
    """Every change of a car's SUMO lane on one stretch of road (zone, leg, lanes), and every move from the ring to an
    exit, looked up in the lane map."""
    lanes_by_id = {lane.lane_id: lane for lane in lane_map.lanes}
    last_lane: dict = {}
    leaving = set()  # cars on an exit's SUMO lane that are still on the ring's surface
    changes = []
    for record in frames:
        for vehicle in record["vehicles"]:
            lane = lanes_by_id.get(f"{vehicle['sumo_edge']}_{vehicle['sumo_lane']}")
            if lane is None:
                last_lane.pop(vehicle["sumo_id"], None)
                continue
            previous = last_lane.get(vehicle["sumo_id"])
            if (previous is not None and (previous.zone, previous.leg, previous.lanes_here) == (lane.zone, lane.leg, lane.lanes_here)
                    and previous.lane_from_inside != lane.lane_from_inside):
                direction = "right" if lane.lane_from_inside > previous.lane_from_inside else "left"
                changes.append(LaneChange(vehicle["sumo_id"], record["frame"], direction))
            elif previous is not None and (previous.zone, lane.zone) == ("ring", "exit"):
                leaving.add(vehicle["sumo_id"])
            if vehicle["sumo_id"] in leaving and lane_map.locate(vehicle["x"], vehicle["y"]).zone == "exit":
                leaving.remove(vehicle["sumo_id"])
                changes.append(LaneChange(vehicle["sumo_id"], record["frame"], "right", RING_EXIT))
            last_lane[vehicle["sumo_id"]] = lane
    return changes


def shared_changes(changes: list[LaneChange], others: list[LaneChange]) -> int:
    """How many of ``changes`` are also in ``others`` (same car, same direction, within SAME_CHANGE_FRAMES)."""
    return sum(any(other.sumo_id == change.sumo_id and other.direction == change.direction
                   and abs(other.frame - change.frame) <= SAME_CHANGE_FRAMES for other in others)
               for change in changes)


def match_tracks_to_cars(rows: list[dict], frames: list[dict]) -> dict[int, dict[int, str]]:
    """tracked id -> {frame: sumo id of the true car it is}, nearest first, one track per car and frame."""
    true_by_frame = {record["frame"]: record["vehicles"] for record in frames}
    rows_by_frame: dict = defaultdict(list)
    for row in rows:
        rows_by_frame[row["frame"]].append(row)
    matches: dict = defaultdict(dict)
    for frame, frame_rows in rows_by_frame.items():
        pairs = sorted((math.hypot(row["x"] - car["x"], row["y"] - car["y"]), row["id"], car["sumo_id"])
                       for row in frame_rows for car in true_by_frame.get(frame, []))
        used_ids, used_cars = set(), set()
        for distance, track_id, sumo_id in pairs:
            if distance > MATCH_DISTANCE_M:
                break
            if track_id not in used_ids and sumo_id not in used_cars:
                matches[track_id][frame] = sumo_id
                used_ids.add(track_id)
                used_cars.add(sumo_id)
    return matches


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------

def detect_all(lane_map: LaneMap, positions: dict, settle_frames: int, line_distance_m: float) -> list[DetectedLaneChange]:
    detector = LaneChangeDetector(lane_map, settle_frames, line_distance_m, MAX_GAP_FRAMES, MIN_FRAMES_IN_OLD_LANE)
    changes = []
    for vehicle_id, vehicle_positions in positions.items():
        for frame, x, y in vehicle_positions:
            change = detector.update(vehicle_id, frame, x, y)
            if change is not None:
                changes.append(change)
    return sorted(changes, key=lambda change: change.frame)


def score(true_changes: list[LaneChange], detected: list[DetectedLaneChange],
          car_of: Callable[[DetectedLaneChange], Optional[str]], tracked_at: Callable[[str, int], bool]) -> dict:
    """Pair each detected change with the nearest unpaired true change of the same car and kind."""
    unpaired = list(true_changes)
    found, false = [], []
    for change in detected:
        car = car_of(change)
        candidates = [true for true in unpaired
                      if true.sumo_id == car and true.kind == change.kind
                      and abs(change.frame - true.frame) <= MATCH_WINDOW_FRAMES]
        if not candidates:
            false.append((change, car))
            continue
        true = min(candidates, key=lambda candidate: abs(change.frame - candidate.frame))
        unpaired.remove(true)
        found.append((true, change))
    not_tracked = [true for true in unpaired if not tracked_at(true.sumo_id, true.frame)]
    missed = [true for true in unpaired if tracked_at(true.sumo_id, true.frame)]
    return {"found": found, "false": false, "missed": missed, "not_tracked": not_tracked}


def spread(values: Sequence[int]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):+.0f} ({min(values):+d}..{max(values):+d})"


def of_kind(changes: Sequence, kind: str) -> list:
    return [change for change in changes if change.kind == kind]


def print_row(kind: str, settle_frames: int, line_distance_m: float, true_count: int, result: dict) -> None:
    offsets = [change.frame - true.frame for true, change in result["found"]]
    lags = [change.confirmed_frame - change.frame for _, change in result["found"]]
    wrong_side = sum(true.direction != change.direction for true, change in result["found"])
    seen = true_count - len(result["not_tracked"])
    print(f"{kind:<11} {settle_frames:>6} {line_distance_m:>7.2f} | {true_count:>4} {len(result['not_tracked']):>7} "
          f"{len(result['found']):>4}/{seen:<4} {len(result['missed']):>6} {len(result['false']):>5} "
          f"{wrong_side:>5} | {spread(offsets):>16} {spread(lags):>14}")


def print_details(lane_map: LaneMap, result: dict, true_position: Callable[[str, int], Optional[tuple]]) -> None:
    def where(sumo_id: str, frame: int) -> str:
        position = true_position(sumo_id, frame)
        if position is None:
            return "?"
        located = lane_map.locate(*position)
        return f"{located.zone}{'/' + located.leg if located.leg else ''}"

    for title, items in (("Missed (tracked, no change found)", result["missed"]),
                         ("Not tracked at the time", result["not_tracked"])):
        if items:
            print(f"\n{title}")
        for true in items:
            print(f"  {true.sumo_id} frame {true.frame} {true.kind} {true.direction}, {where(true.sumo_id, true.frame)}")
    if result["false"]:
        print("\nFalse changes")
    for change, car in result["false"]:
        print(f"  vehicle {change.vehicle_id} ({car or 'no true car'}) frame {change.frame} {change.kind} "
              f"{change.direction} "
              f"lane {change.from_lane}->{change.to_lane}, {change.zone}{'/' + change.leg if change.leg else ''}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="a record_pair.py folder (holds on/ and off/)")
    parser.add_argument("--run", default="on", choices=("on", "off"), help="lane changes are the same in both")
    parser.add_argument("--positions", default="gt", choices=("gt", "tracked"))
    parser.add_argument("--settle-frames", type=int, nargs="+", default=[SETTLE_FRAMES])
    parser.add_argument("--line-distance", type=float, nargs="+", default=[MIN_LINE_DISTANCE_M], help="metres")
    parser.add_argument("--max-frames", type=int, default=None, help="only the first frames (quick tests)")
    parser.add_argument("--retrack", action="store_true", help="run YOLO again instead of reusing saved positions")
    args = parser.parse_args(argv)

    run_dir = args.recording / args.run
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    frames = read_ground_truth(run_dir)[:args.max_frames]
    lane_map = load_lane_map(meta["map"])
    true_changes = true_lane_changes(frames, lane_map)
    dataset_changes = find_lane_changes(frames)
    car_positions = true_positions(frames)
    car_position_at = {(sumo_id, frame): (x, y) for sumo_id, rows in car_positions.items() for frame, x, y in rows}

    if args.positions == "gt":
        numbers = {sumo_id: number for number, sumo_id in enumerate(sorted(car_positions))}
        names = {number: sumo_id for sumo_id, number in numbers.items()}
        positions = {numbers[sumo_id]: rows for sumo_id, rows in car_positions.items()}
        car_of: Callable = lambda change: names[change.vehicle_id]  # noqa: E731
        tracked_at: Callable = lambda sumo_id, frame: True  # noqa: E731
    else:
        rows = load_or_track(args.recording, args.run, meta, meta["map"], len(frames), args.retrack)
        positions = defaultdict(list)
        for row in rows:
            positions[row["id"]].append((row["frame"], row["x"], row["y"]))
        matches = match_tracks_to_cars(rows, frames)
        frames_of_car: dict = defaultdict(list)
        for track_frames in matches.values():
            for frame, sumo_id in track_frames.items():
                frames_of_car[sumo_id].append(frame)

        def car_of(change: DetectedLaneChange) -> Optional[str]:
            track_frames = matches.get(change.vehicle_id, {})
            if not track_frames:
                return None
            return track_frames[min(track_frames, key=lambda frame: abs(frame - change.frame))]

        def tracked_at(sumo_id: str, frame: int) -> bool:
            return any(abs(seen - frame) <= MATCH_WINDOW_FRAMES for seen in frames_of_car.get(sumo_id, []))

    print(f"{args.recording.name}, run {args.run}, {len(frames)} frames, {args.positions} positions, "
          f"{len(of_kind(true_changes, LANE_CHANGE))} true lane changes, {len(of_kind(true_changes, RING_EXIT))} ring exits")
    print(f"dataset's finder: {len(dataset_changes)} lane changes, {shared_changes(true_changes, dataset_changes)} of "
          f"the true ones (it misses changes made while moving onto the next SUMO edge)")
    print("kind        settle  line m |  true not_trk found/seen missed false wrong | offset (frames)     lag (frames)")
    results = []
    for settle_frames in args.settle_frames:
        for line_distance_m in args.line_distance:
            detected = detect_all(lane_map, positions, settle_frames, line_distance_m)
            for kind in (LANE_CHANGE, RING_EXIT):
                true_of_kind = of_kind(true_changes, kind)
                result = score(true_of_kind, of_kind(detected, kind), car_of, tracked_at)
                print_row(kind, settle_frames, line_distance_m, len(true_of_kind), result)
                results.append(result)
    print("offset = detected first frame in the new lane or on the exit - the true one; lag = frames until the change was known; "
          "median (min..max)")
    if len(args.settle_frames) == len(args.line_distance) == 1:
        for result in results:
            print_details(lane_map, result, lambda sumo_id, frame: car_position_at.get((sumo_id, frame)))


if __name__ == "__main__":
    main()
