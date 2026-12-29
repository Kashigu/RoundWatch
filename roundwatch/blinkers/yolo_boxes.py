"""The boxes YOLO and BoT-SORT give in a blinker recording, and which true car each one is.

The real pipeline cuts its crops with these boxes, not with the simulator's. One camera of one run is tracked from
start to end with the settings of roundwatch/pipeline.py and saved in work/blinkers/yolo_boxes/, so that YOLO runs
only once per recording. The cameras do not depend on each other here (cross-camera fusion comes later in the
pipeline), so they can run at the same time, each in its own process.

Usage:
    python -m roundwatch.blinkers.yolo_boxes data/blinkers/recordings/<recording> --camera south
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np

from roundwatch.paths import WORK_DIR

# Constants
BOXES_DIR = WORK_DIR / "blinkers" / "yolo_boxes"
CAMERA_NAMES = ("south", "north")
YOLO_MODEL, DEVICE, CONFIDENCE = "yolo11s.pt", "cuda:0", 0.25  # as roundwatch/pipeline.py
RAW_CONFIDENCE = 0.1  # detections without the tracker: down to what BoT-SORT gets to see
MIN_IOU = 0.3  # a box overlapping every true car less than this is none of them
PREFETCH_IMAGES = 8
PROGRESS_EVERY_FRAMES = 1000


@dataclass(frozen=True)
class YoloBox:
    box: tuple[int, int, int, int]  # left, top, right, bottom
    confidence: float
    track_id: Optional[int] = None  # BoT-SORT's id in this camera; None for a detection without the tracker

    @property
    def area(self) -> int:
        left, top, right, bottom = self.box
        return (right - left) * (bottom - top)


# ---------------------------------------------------------------------------------------------
# Matching boxes to true cars
# ---------------------------------------------------------------------------------------------

def iou(box: Sequence[float], other: Sequence[float]) -> float:
    """Shared area of two boxes, as a share of the area they cover together."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((box[2] - box[0]) * (box[3] - box[1]) + (other[2] - other[0]) * (other[3] - other[1]) - shared)


def match_boxes(yolo_boxes: Sequence[YoloBox], vehicles: Sequence[dict], camera: str) -> dict[str, YoloBox]:
    """sumo id -> its YOLO box in this frame: largest overlap first, one box per car."""
    pairs = []
    for index, yolo_box in enumerate(yolo_boxes):
        for vehicle in vehicles:
            true_box = (vehicle.get(camera) or {}).get("vis_box")
            overlap = iou(yolo_box.box, true_box) if true_box else 0.0
            if overlap >= MIN_IOU:
                pairs.append((overlap, index, vehicle["sumo_id"]))
    matches: dict[str, YoloBox] = {}
    used = set()
    for _, index, sumo_id in sorted(pairs, reverse=True):
        if index not in used and sumo_id not in matches:
            used.add(index)
            matches[sumo_id] = yolo_boxes[index]
    return matches


# ---------------------------------------------------------------------------------------------
# Running YOLO, and the saved results
# ---------------------------------------------------------------------------------------------

def _images(folder: Path, frames: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
    """(frame, image) in order, read a few ahead."""
    with ThreadPoolExecutor(PREFETCH_IMAGES) as readers:
        waiting: deque = deque()
        for frame in frames:
            waiting.append((frame, readers.submit(cv2.imread, str(folder / f"{frame:06d}.jpg"))))
            if len(waiting) >= PREFETCH_IMAGES:
                ready_frame, image = waiting.popleft()
                yield ready_frame, image.result()
        for ready_frame, image in waiting:
            yield ready_frame, image.result()


def _run_yolo(folder: Path, frames: Sequence[int], tracked: bool) -> dict[int, list[YoloBox]]:
    from roundwatch.perception.detector import VehicleDetector

    detector = VehicleDetector(model_name=YOLO_MODEL, device=DEVICE,
                               confidence_thresh=CONFIDENCE if tracked else RAW_CONFIDENCE)
    boxes, start_time = {}, time.time()
    for count, (frame, image) in enumerate(_images(folder, frames), start=1):
        if image is None:
            raise FileNotFoundError(folder / f"{frame:06d}.jpg")
        found = detector.track(image) if tracked else detector.detect(image)
        boxes[frame] = [YoloBox(tuple(int(value) for value in item["bbox"]), item["conf"], item.get("track_id"))
                        for item in found]
        if count % PROGRESS_EVERY_FRAMES == 0:
            print(f"[yolo] {folder.parent.parent.name} {folder.name} {count}/{len(frames)} frames, "
                  f"{count / (time.time() - start_time):.0f} FPS", flush=True)
    return boxes


def _load_or_run(cache: Path, folder: Path, frames: Sequence[int], tracked: bool) -> dict[int, list[YoloBox]]:
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        boxes = {int(frame): [YoloBox(tuple(item["box"]), item["confidence"], item["track_id"]) for item in items]
                 for frame, items in saved.items()}
        if set(frames) <= set(boxes):
            return boxes
    boxes = _run_yolo(folder, frames, tracked)
    cache.parent.mkdir(parents=True, exist_ok=True)
    unfinished = cache.with_suffix(".unfinished")
    unfinished.write_text(json.dumps({frame: [asdict(item) for item in items] for frame, items in boxes.items()}),
                          encoding="utf-8")
    unfinished.rename(cache)
    return boxes


def tracked_boxes(recording: Path, camera: str, frame_count: int, run: str = "on") -> dict[int, list[YoloBox]]:
    """frame -> BoT-SORT's boxes, for every frame of the run."""
    return _load_or_run(BOXES_DIR / f"{recording.name}__{run}__{camera}.json", recording / run / camera,
                        range(frame_count), tracked=True)


def raw_boxes(recording: Path, camera: str, frames: Sequence[int], run: str = "on") -> dict[int, list[YoloBox]]:
    """frame -> YOLO's own detections, before the tracker, for these frames."""
    return _load_or_run(BOXES_DIR / f"{recording.name}__{run}__{camera}__raw.json", recording / run / camera,
                        sorted(frames), tracked=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--camera", choices=CAMERA_NAMES, required=True)
    args = parser.parse_args(argv)
    with open(args.recording / "on" / "gt.jsonl", encoding="utf-8") as handle:
        frame_count = sum(1 for line in handle if line.strip())
    boxes = tracked_boxes(args.recording, args.camera, frame_count)
    print(f"[yolo] {args.recording.name} {args.camera}: {sum(map(len, boxes.values()))} boxes in {len(boxes)} frames")


if __name__ == "__main__":
    main()
