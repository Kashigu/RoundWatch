"""How much worse does the blinker CNN do on YOLO's crops than on the simulator's exact ones?

Plan step 2 (docs/blinkers/cnn_plan.md). Takes a paired recording (record_pair.py) and, for the same cars in the
same frames, cuts one crop with the exact box and one with the YOLO + BoT-SORT box, and runs the CNN on both.
The lamp's true state comes from comparing the two runs inside each crop, as in the dataset. The boxes are YOLO's on
the run with blinkers, used on both runs. Reports:

1. Single crops: lit crops found and false alarms, exact next to YOLO, and how often YOLO's box cuts the lamp off.
2. The size limit in YOLO box area that agrees best with DEFAULT_MIN_CAR_PX visible pixels.
3. The 20-frame rule on every lane change (the true one: finding it is step 3 of the real-time check).
4. Frames before the lane changes where YOLO or the tracker lost a car that is large enough.

The rule uses --min-box-area, not the tested recording's own best limit, which would flatter the result.

Usage (repo root):
    python tools/blinkers/yolo_crop_test.py data/blinkers/recordings/<recording> --weights models/<weights>.pt
    python tools/blinkers/yolo_crop_test.py <recording> --size-limit-only
"""
from __future__ import annotations

import argparse
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
import torch

from roundwatch.blinkers import dataset
from roundwatch.blinkers.crops import with_margin
from roundwatch.blinkers.evaluate import print_rule_report, share
from roundwatch.blinkers.lane_changes import find_lane_changes
from roundwatch.blinkers.model import DEFAULT_WEIGHTS, load_model, pad_crop, pick_device, to_tensor
from roundwatch.blinkers.rule import (CANNOT_TELL, DEFAULT_MIN_BOX_AREA, DEFAULT_MIN_CAR_PX, NOT_SIGNALLED, SIGNALLED,
                                      WINDOW_FRAMES, judge_lane_change)
from roundwatch.blinkers.yolo_boxes import CONFIDENCE, match_boxes, raw_boxes, tracked_boxes

# Constants
WORKERS = 14
CHUNK_FRAMES = 100
PREDICT_BATCH = 64
BOX_KINDS = ("exact", "yolo")


# ---------------------------------------------------------------------------------------------
# One stretch of frames, in its own process
# ---------------------------------------------------------------------------------------------

_models: list = []  # (model, threshold) of each weights file, loaded once per process


def _start_worker(weights: Sequence[Path]) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _models.extend(load_model(path, pick_device()) for path in weights)


@torch.no_grad()
def _is_lit(crops: list[np.ndarray]) -> list[list[bool]]:
    """Per model, whether it calls each crop lit."""
    answers: list[list[bool]] = [[] for _ in _models]
    for start in range(0, len(crops), PREDICT_BATCH):
        batch = torch.stack([to_tensor(pad_crop(crop)) for crop in crops[start:start + PREDICT_BATCH]]).to(pick_device())
        for answer, (model, threshold) in zip(answers, _models):
            answer += (torch.sigmoid(model(batch)) >= threshold).tolist()
    return answers


def _check_frames(recording: Path, frame_pairs: list[tuple[dict, dict]], wanted_windows: dict, boxes: dict) -> list[dict]:
    """One row per car, camera and frame: its size, its lamp and the CNN's answers, for both kinds of box."""
    rows, crops, crop_keys = [], [], []
    for frame_on, frame_off in frame_pairs:
        frame = frame_on["frame"]
        vehicles = dataset._matching_vehicles(frame_on, frame_off)
        to_check = dataset._crops_to_check(vehicles, frame, wanted_windows, DEFAULT_MIN_CAR_PX)
        for camera in {camera for _, camera, _ in to_check}:
            images = [cv2.imread(str(recording / run / camera / f"{frame:06d}.jpg")) for run in dataset.RUNS]
            matches = match_boxes(boxes[camera][frame], frame_on["vehicles"], camera)
            for vehicle, _, changes in (item for item in to_check if item[1] == camera):
                yolo_box = matches.get(vehicle["sumo_id"])
                other_boxes = [dataset._visible_box(other, camera) for other in frame_on["vehicles"]
                               if other["sumo_id"] != vehicle["sumo_id"] and other["blinker_shown"]
                               and dataset._visible_box(other, camera)]
                row = {"sumo_id": vehicle["sumo_id"], "camera": camera, "frame": frame,
                       "blinker": bool(vehicle["blinker_shown"]), "vis_px": vehicle[camera]["vis_px"],
                       "box_area": yolo_box.area if yolo_box else None,
                       "track_id": yolo_box.track_id if yolo_box else None, "lamp": {}, "lamp_px": {}, "cnn": {}}
                for kind, box in (("exact", vehicle[camera]["vis_box"]), ("yolo", yolo_box.box if yolo_box else None)):
                    if box is None:
                        continue
                    crop_box = with_margin(box, images[0].shape[1], images[0].shape[0])
                    left, top, right, bottom = crop_box
                    pair = [image[top:bottom, left:right] for image in images]
                    row["lamp"][kind], row["lamp_px"][kind] = dataset._compare_crops(
                        *pair, crop_box, row["blinker"], other_boxes)
                    for run, crop in zip(dataset.RUNS, pair):
                        crops.append(crop)
                        crop_keys.append((len(rows), kind, run))
                rows.append(row)
    for model_index, answers in enumerate(_is_lit(crops)):
        for (row_index, kind, run), lit in zip(crop_keys, answers):
            rows[row_index]["cnn"][model_index, kind, run] = lit
    return rows


# ---------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------

def best_area_limit(vis_px: Sequence[int], box_areas: Sequence[int], min_car_px: int = DEFAULT_MIN_CAR_PX) -> tuple[int, float]:
    """(box area from which a car counts as large enough, share of boxes where that agrees with ``min_car_px``)."""
    order = np.argsort(box_areas, kind="stable")
    areas, large = np.asarray(box_areas)[order], np.asarray(vis_px)[order] >= min_car_px
    # Limit at areas[i]: wrong are the large cars below it and the small ones from it on
    wrong = np.concatenate([[0], np.cumsum(large)[:-1]]) + np.cumsum(~large[::-1])[::-1]
    first_of_equal = np.concatenate([[True], areas[1:] != areas[:-1]])
    best = int(np.argmin(np.where(first_of_equal, wrong, len(areas) + 1)))
    return int(areas[best]), 1.0 - float(wrong[best]) / len(areas)


def size_pairs(frames: list[dict], boxes: dict) -> tuple[list[int], list[int]]:
    """(visible pixels, YOLO box area) of every car YOLO found, in both cameras."""
    vis_px, areas = [], []
    for record in frames:
        cars = {vehicle["sumo_id"]: vehicle for vehicle in record["vehicles"]}
        for camera, camera_boxes in boxes.items():
            for sumo_id, yolo_box in match_boxes(camera_boxes[record["frame"]], record["vehicles"], camera).items():
                vis_px.append(cars[sumo_id][camera]["vis_px"])
                areas.append(yolo_box.area)
    return vis_px, areas


def dataset_like_samples(rows: list[dict]) -> list[dict]:
    """The rows the dataset would keep: large enough, a clear label, and frames some distance apart."""
    last_saved: dict = {}
    kept = []
    for row in sorted(rows, key=lambda row: row["frame"]):
        lamp = row["lamp"]["exact"]
        if row["vis_px"] < DEFAULT_MIN_CAR_PX or lamp not in ("lit", "unlit"):
            continue
        key = (row["sumo_id"], row["camera"], lamp)
        frame_gap = dataset.LIT_FRAME_GAP if lamp == "lit" else dataset.UNLIT_FRAME_GAP
        if key in last_saved and row["frame"] - last_saved[key] < frame_gap:
            continue
        last_saved[key] = row["frame"]
        kept.append(row)
    return kept


def print_crop_report(samples: list[dict], model_index: int) -> None:
    """Only frames where YOLO has the car, so that both kinds of box are tested on the same ones."""
    lit = [row for row in samples if row["lamp"]["exact"] == "lit" and "yolo" in row["lamp"]]
    # Unlit: no blinker on (in the run with blinkers), and the lit crops' twins from the run without
    unlit = [(row, "on") for row in samples if row["lamp"]["exact"] == "unlit" and "yolo" in row["lamp"]]
    unlit += [(row, "off") for row in lit]
    for kind in BOX_KINDS:
        found = sum(row["cnn"][model_index, kind, "on"] for row in lit)
        false_alarms = sum(row["cnn"][model_index, kind, run] for row, run in unlit)
        print(f"  {kind:6} lit crops found {share(found, len(lit)):18} | false alarms {share(false_alarms, len(unlit))}")


def print_box_report(samples: list[dict]) -> None:
    lit = [row for row in samples if row["lamp"]["exact"] == "lit"]
    with_box = [row for row in lit if "yolo" in row["lamp"]]
    states = Counter(row["lamp"]["yolo"] for row in with_box)
    print(f"  no YOLO box: {share(len(samples) - sum('yolo' in row['lamp'] for row in samples), len(samples))} of the cars")
    print(f"  lit lamp cut off by YOLO's box: {share(states['unlit'], len(with_box))}; "
          f"only partly in it or not clear: {share(states['unclear'], len(with_box))}; "
          f"runs not comparable: {share(states['out_of_step'], len(with_box))}")


def judge_changes(rows: list[dict], changes: list, is_lit: Callable[[dict, str], Optional[bool]],
                  size_of: Callable[[dict], Optional[int]], min_size: int) -> dict:
    """(sumo id, change frame, run) -> answer of the rule."""
    by_car: dict = defaultdict(list)
    for row in rows:
        by_car[row["sumo_id"]].append(row)
    answers = {}
    for change in changes:
        window = [row for row in by_car[change.sumo_id] if change.frame - WINDOW_FRAMES <= row["frame"] < change.frame]
        for run in dataset.RUNS:
            views = [[(size_of(row), is_lit(row, run)) for row in window
                      if row["camera"] == camera and size_of(row) is not None] for camera in dataset.CAMERA_NAMES]
            answers[change.sumo_id, change.frame, run] = judge_lane_change(views, min_size)
    return answers


def print_wrong(title: str, answers: dict) -> None:
    for (sumo_id, frame, run), answer in answers.items():
        right = SIGNALLED if run == "on" else NOT_SIGNALLED
        if answer not in (right, CANNOT_TELL):
            print(f"    wrong, {title}: {sumo_id} frame {frame}, {'signalled' if run == 'on' else 'did not signal'}, "
                  f"judged {answer}")


def print_gap_report(recording: Path, frames: list[dict], changes: list, boxes: dict, before: int, after: int) -> None:
    """Frames around the lane changes where a large car has no box: lost by YOLO, or by BoT-SORT?"""
    by_frame = {record["frame"]: record["vehicles"] for record in frames}
    wanted = sorted({frame for change in changes for frame in range(change.frame - before, change.frame + after)
                     if frame in by_frame})
    counts: Counter = Counter()
    gaps = []
    for camera in dataset.CAMERA_NAMES:
        raw = raw_boxes(recording, camera, wanted)
        for change in changes:
            state = Counter()
            ids = set()
            for frame in range(change.frame - before, change.frame + after):
                car = next((item for item in by_frame.get(frame, []) if item["sumo_id"] == change.sumo_id), None)
                if car is None or not car[camera] or car[camera]["vis_px"] < DEFAULT_MIN_CAR_PX:
                    continue
                state["large"] += 1
                tracked = match_boxes(boxes[camera][frame], by_frame[frame], camera).get(change.sumo_id)
                detected = match_boxes(raw[frame], by_frame[frame], camera).get(change.sumo_id)
                if tracked:
                    state["tracked"] += 1
                    ids.add(tracked.track_id)
                elif detected is None:
                    state["yolo_nothing"] += 1
                elif detected.confidence < CONFIDENCE:
                    state["yolo_unsure"] += 1
                else:
                    state["tracker_lost"] += 1
            counts.update(state)
            counts["id_changes"] += max(0, len(ids) - 1)
            if state["large"] - state["tracked"] >= WINDOW_FRAMES // 2:
                gaps.append((change, camera, dict(state)))
    large = counts["large"]
    print(f"\nLarge cars from {before} frames before to {after} after their lane change ({large} views)")
    print(f"  tracked {share(counts['tracked'], large)} | YOLO finds nothing {share(counts['yolo_nothing'], large)} | "
          f"YOLO below {CONFIDENCE} confidence {share(counts['yolo_unsure'], large)} | "
          f"found but not tracked {share(counts['tracker_lost'], large)} | track id changes {counts['id_changes']}")
    for change, camera, state in gaps:
        print(f"    {change.sumo_id} frame {change.frame}, {camera}: {state}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="a record_pair.py folder (holds on/ and off/)")
    parser.add_argument("--weights", type=Path, nargs="+", default=[DEFAULT_WEIGHTS], help="one report for each")
    parser.add_argument("--min-box-area", type=int, default=DEFAULT_MIN_BOX_AREA, help="size limit in the rule")
    parser.add_argument("--size-limit-only", action="store_true", help="only report the size limit")
    parser.add_argument("--after", type=int, default=40, help="frames after each lane change in the gap report")
    args = parser.parse_args(argv)

    frames = {run: dataset._read_frames(args.recording / run) for run in dataset.RUNS}
    dataset._check_pair(args.recording, frames)
    boxes = {camera: tracked_boxes(args.recording, camera, len(frames["on"])) for camera in dataset.CAMERA_NAMES}
    vis_px, areas = size_pairs(frames["on"], boxes)
    own_limit, agreement = best_area_limit(vis_px, areas)
    min_box_area = args.min_box_area
    given = float(np.mean((np.asarray(areas) >= min_box_area) == (np.asarray(vis_px) >= DEFAULT_MIN_CAR_PX)))
    print(f"{args.recording.name}\n\nSize limit: {DEFAULT_MIN_CAR_PX} visible pixels = {own_limit} px of YOLO box area "
          f"(same answer for {agreement:.1%} of {len(areas)} boxes); used: {min_box_area} ({given:.1%})")
    if args.size_limit_only:
        return

    changes = find_lane_changes(frames["on"])
    wanted_windows = dataset._changes_by_window_frame(changes)
    pairs = list(zip(frames["on"], frames["off"]))
    rows = []
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn"), _start_worker, (args.weights,)) as workers:
        jobs = []
        for start in range(0, len(pairs), CHUNK_FRAMES):
            chunk = pairs[start:start + CHUNK_FRAMES]
            numbers = [frame_on["frame"] for frame_on, _ in chunk]
            chunk_boxes = {camera: {number: boxes[camera][number] for number in numbers} for camera in boxes}
            jobs.append(workers.submit(_check_frames, args.recording, chunk, wanted_windows, chunk_boxes))
        for job in jobs:
            rows += job.result()

    samples = dataset_like_samples(rows)
    print(f"\nSingle crops ({len(samples)} car views picked as the dataset does)")
    print_box_report(samples)
    for model_index, weights in enumerate(args.weights):
        print(f"\n{weights.name}")
        print_crop_report(samples, model_index)
        for kind, size_of, min_size in (("exact", lambda row: row["vis_px"], DEFAULT_MIN_CAR_PX),
                                        ("yolo", lambda row: row["box_area"], min_box_area)):
            answers = judge_changes(rows, changes, lambda row, run: row["cnn"].get((model_index, kind, run)),
                                    size_of, min_size)
            print_rule_report(f"  20-frame rule, {kind} crops", answers)
            print_wrong(kind, answers)
    best = judge_changes(rows, changes, lambda row, run: run == "on" and row["lamp"]["exact"] == "lit",
                         lambda row: row["vis_px"], DEFAULT_MIN_CAR_PX)
    print_rule_report("20-frame rule with the true lamp state (best possible)", best)
    print_wrong("true lamp", best)
    print_gap_report(args.recording, frames["on"], changes, boxes, WINDOW_FRAMES, args.after)


if __name__ == "__main__":
    main()
