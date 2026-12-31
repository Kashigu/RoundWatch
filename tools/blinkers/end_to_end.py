"""The whole blinker check on a paired recording, against what the cars really did.

Plan step 6 (docs/blinkers/cnn_plan.md). YOLO + BoT-SORT boxes -> cross-camera fusion -> lane changes, CNN and rule
(roundwatch/blinkers/checker.py), with nothing taken from the simulator. Both runs are judged: with blinkers (right
answer: signalled) and without (right answer: not signalled, an infraction). Every true lane change and ring exit ends
up right, wrong, "can't tell" or not detected; lane changes that never happened are listed with the verdict they got.

The YOLO boxes are saved by roundwatch/blinkers/yolo_boxes.py, so only the first test of a recording runs YOLO.

Usage (repo root):
    python tools/blinkers/end_to_end.py data/blinkers/recordings/<recording> --weights models/<weights>.pt
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

import cv2
import torch

from lane_change_accuracy import (TRACKER_MAX_AGE_S, TRACKER_MIN_CONFIRM_DISP_M, TRACKER_MIN_HITS,
                                  match_tracks_to_cars, of_kind, read_ground_truth, score, true_lane_changes)
from roundwatch.blinkers.checker import BlinkerChecker, BlinkerVerdict
from roundwatch.blinkers.model import DEFAULT_WEIGHTS, load_model, pick_device
from roundwatch.blinkers.rule import (CANNOT_TELL, DEFAULT_MIN_BOX_AREA, LANE_CHANGE, NOT_SIGNALLED, RING_EXIT, SIGNALLED,
                                      WINDOW_FRAMES, judge_lane_change)
from roundwatch.blinkers.yolo_boxes import CAMERA_NAMES, YoloBox, _images, tracked_boxes
from roundwatch.compliance.lane_map import load_lane_map
from roundwatch.perception.tracker import DynamicMultiCameraTracker
from roundwatch.simulation.maps import get_map

# Constants
RUNS = ("on", "off")
LIT_FRAMES_TO_COMPARE = (1, 2, 3)
CLOSE_FRAMES = 40  # a true change counts as tracked when its car was tracked this close to it


def make_tracker(meta: dict) -> DynamicMultiCameraTracker:
    """Set up as in roundwatch/pipeline.py, with the recording's camera poses."""
    spec, cameras = get_map(meta["map"]), meta["cameras"]
    return DynamicMultiCameraTracker(
        cam_pos_s=cameras["south"]["position"], cam_rot_s=cameras["south"]["rotation"],
        cam_pos_n=cameras["north"]["position"], cam_rot_n=cameras["north"]["rotation"],
        max_age_frames=int(round(TRACKER_MAX_AGE_S * meta["fps"])), min_hits=TRACKER_MIN_HITS,
        roi_center=spec.tracking_roi[0], roi_radius=spec.tracking_roi[1], min_confirm_disp_m=TRACKER_MIN_CONFIRM_DISP_M)


def _as_detections(boxes: list[YoloBox]) -> list[dict]:
    return [{"bbox": item.box, "track_id": item.track_id, "conf": item.confidence} for item in boxes]


def check_run(recording: Path, run: str, weights: Path) -> tuple[list[dict], list[BlinkerVerdict], float]:
    """(tracked positions, verdicts, seconds per frame in the checker) of one run."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run_dir = recording / run
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    frame_count = len(read_ground_truth(run_dir))
    boxes = {camera: tracked_boxes(recording, camera, frame_count, run) for camera in CAMERA_NAMES}
    device = pick_device()
    model, threshold = load_model(weights, device)
    checker, tracker = BlinkerChecker(load_lane_map(meta["map"]), model, threshold, device), make_tracker(meta)
    positions, verdicts, checker_s = [], [], 0.0
    image_pairs = zip(*(_images(run_dir / camera, range(frame_count)) for camera in CAMERA_NAMES))
    for (frame, image_s), (_, image_n) in image_pairs:
        active = tracker.update(tracks_s=_as_detections(boxes["south"][frame]),
                                tracks_n=_as_detections(boxes["north"][frame]), frame_idx=frame, dt=1.0 / meta["fps"],
                                pane_w=meta["width"], height=meta["height"])
        positions += [{"frame": frame, "id": car["id"], "x": car["road"][0], "y": car["road"][1]} for car in active]
        start = time.perf_counter()
        verdicts += checker.update(frame, {"south": image_s, "north": image_n}, active)
        checker_s += time.perf_counter() - start
    return positions, verdicts, checker_s / frame_count


def report_run(recording: Path, run: str, positions: list[dict], verdicts: list[BlinkerVerdict],
               kind: str) -> dict:
    """Print the details of one run's lane changes or ring exits; returns lit frames needed -> counts."""
    frames = read_ground_truth(recording / run)
    lane_map = load_lane_map(json.loads((recording / run / "meta.json").read_text(encoding="utf-8"))["map"])
    cars_of_track = match_tracks_to_cars(positions, frames)
    verdict_of = {(verdict.change.vehicle_id, verdict.change.frame): verdict for verdict in verdicts
                  if verdict.change.kind == kind}
    frames_of_car: dict[str, set[int]] = {}
    for track in cars_of_track.values():
        for frame, sumo_id in track.items():
            frames_of_car.setdefault(sumo_id, set()).add(frame)
    signalling = {(car["sumo_id"], record["frame"]) for record in frames for car in record["vehicles"]
                  if car["blinker_shown"]}

    def car_of(change) -> Optional[str]:
        track = cars_of_track.get(change.vehicle_id)
        return track[min(track, key=lambda frame: abs(frame - change.frame))] if track else None

    def tracked_at(sumo_id: str, frame: int) -> bool:
        return any(abs(seen - frame) <= CLOSE_FRAMES for seen in frames_of_car.get(sumo_id, ()))

    def right_answer(sumo_id: Optional[str], frame: int) -> str:
        shown = any((sumo_id, before) in signalling for before in range(frame - WINDOW_FRAMES, frame))
        return SIGNALLED if shown else NOT_SIGNALLED

    changes = of_kind(true_lane_changes(frames, lane_map), kind)
    result = score(changes, [verdict.change for verdict in verdict_of.values()], car_of, tracked_at)
    counts = {needed: Counter(true=len(changes), undetected=len(result["missed"]) + len(result["not_tracked"]))
              for needed in LIT_FRAMES_TO_COMPARE}
    print(f"\nRun {run}: {len(changes)} true {kind}s, {len(result['found'])} detected")
    for true in result["missed"] + result["not_tracked"]:
        print(f"  not detected: {true.sumo_id} frame {true.frame}")
    for true, change in [*result["found"], *((None, change) for change, _ in result["false"])]:
        verdict = verdict_of[change.vehicle_id, change.frame]
        sumo_id = true.sumo_id if true else car_of(change)
        right = right_answer(sumo_id, true.frame if true else change.frame)
        answers = {needed: judge_lane_change(verdict.views, DEFAULT_MIN_BOX_AREA, min_lit_frames=needed)
                   for needed in LIT_FRAMES_TO_COMPARE}
        for needed, answer in answers.items():
            outcome = "cannot_tell" if answer == CANNOT_TELL else "right" if answer == right else "wrong"
            counts[needed][outcome if true else f"false_change_{answer}"] += 1
        seen = " + ".join(f"{sum(lit for _, lit in view)}/{len(view)}" for view in verdict.views if view) or "nothing"
        if not true or any(answer != right for answer in answers.values()):
            print(f"  {'' if true else 'FALSE CHANGE '}{sumo_id} frame {change.frame}: should be {right!r}; lit frames "
                  f"{seen}; " + ", ".join(f"{needed}+ lit: {answer}" for needed, answer in answers.items()))
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="a record_pair.py folder (holds on/ and off/)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(len(RUNS), multiprocessing.get_context("spawn")) as workers:
        jobs = {run: workers.submit(check_run, args.recording, run, args.weights) for run in RUNS}
        results = {run: job.result() for run, job in jobs.items()}
    print(f"{args.recording.name} | {args.weights.name}")
    for kind in (LANE_CHANGE, RING_EXIT):
        print_counts(kind, {run: report_run(args.recording, run, *results[run][:2], kind) for run in RUNS})
    print(f"checker: {max(result[2] for result in results.values()) * 1000:.1f} ms per frame (two runs at once)")


def print_counts(kind: str, counts: dict[str, dict]) -> None:
    print(f"\n{kind}s\n{'lit frames':>10} {'cars that':>14} | {'right':>5} {'wrong':>5} {'cannot tell':>11} {'undetected':>10} "
          f"| false changes called an infraction")
    for needed in LIT_FRAMES_TO_COMPARE:
        for run in RUNS:
            row = counts[run][needed]
            print(f"{needed:>10} {'signalled' if run == 'on' else 'did not':>14} | {row['right']:>5} {row['wrong']:>5} "
                  f"{row['cannot_tell']:>11} {row['undetected']:>10} | {row[f'false_change_{NOT_SIGNALLED}']}")


if __name__ == "__main__":
    main()
