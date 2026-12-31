"""The whole real-time blinker check: tracked cars and camera images in, a verdict for every lane change out.

Each frame, the CNN looks at every tracked car that is large enough, in each camera that sees it, and the answers go
into the car's BlinkerHistory. When the LaneChangeDetector reports a lane change, the rule judges the frames before
it. Works on the output of DynamicMultiCameraTracker, with no help from the simulator.

Usage:
    model, threshold = load_model(weights, device)
    checker = BlinkerChecker(load_lane_map("roundabout_2lane"), model, threshold, device)
    for each frame:
        active = tracker.update(...)
        for verdict in checker.update(frame, {"south": image_s, "north": image_n}, active):
            verdict.answer    # "signalled", "not signalled" or "can't tell"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from roundwatch.blinkers.crops import cut_crop
from roundwatch.blinkers.model import DEFAULT_WEIGHTS, BlinkerCNN, load_model, pad_crop, pick_device, to_tensor
from roundwatch.blinkers.rule import DEFAULT_MIN_BOX_AREA, MIN_LIT_FRAMES, judge_lane_change
from roundwatch.blinkers.runtime import BlinkerHistory, DetectedLaneChange, LaneChangeDetector
from roundwatch.compliance.lane_map import LaneMap, load_lane_map

# Constants
ACTIVE_BOX_KEYS = {"south": "active_s", "north": "active_n"}  # the tracker's names for a car's box in each camera
FORGET_AFTER_FRAMES = 200  # unseen this long, a vehicle's ID is not coming back (the tracker drops it much sooner)


@dataclass(frozen=True)
class BlinkerVerdict:
    change: DetectedLaneChange
    answer: str  # SIGNALLED, NOT_SIGNALLED or CANNOT_TELL (rule.py)
    views: tuple[tuple[tuple[int, bool], ...], ...]  # what it was judged on: per camera, (box area, lamp lit)

    def as_dict(self, fps: float) -> dict:
        """For the pipeline's blinker_results.json."""
        change = self.change
        return {"vehicle_id": change.vehicle_id, "frame": change.frame, "time_s": round(change.frame / fps, 2),
                "known_at_frame": change.confirmed_frame, "kind": change.kind, "direction": change.direction,
                "from_lane": change.from_lane, "to_lane": change.to_lane, "zone": change.zone, "leg": change.leg,
                "blinker": self.answer, "lit_frames": sum(lit for view in self.views for _, lit in view),
                "frames_seen": [len(view) for view in self.views]}


class BlinkerChecker:
    def __init__(self, lane_map: LaneMap, model: BlinkerCNN, threshold: float, device: torch.device,
                 min_box_area: int = DEFAULT_MIN_BOX_AREA, min_lit_frames: int = MIN_LIT_FRAMES) -> None:
        self.model, self.threshold, self.device = model.eval(), threshold, device
        self.min_box_area = min_box_area
        self.min_lit_frames = min_lit_frames
        self.lane_changes = LaneChangeDetector(lane_map)
        self.history = BlinkerHistory()
        self._last_seen: dict[int, int] = {}

    def update(self, frame: int, images: Mapping[str, np.ndarray], vehicles: Sequence[dict]) -> list[BlinkerVerdict]:
        """``vehicles``: what DynamicMultiCameraTracker.update returned for this frame."""
        changes = []
        for vehicle in vehicles:
            vehicle_id = vehicle["id"]
            self._last_seen[vehicle_id] = frame
            change = self.lane_changes.update(vehicle_id, frame, *vehicle["road"])
            if self.lane_changes.handed_over(vehicle_id, frame):
                self.history.forget(vehicle_id)
            if change is not None:
                changes.append(change)
        self._look_at_lamps(frame, images, vehicles)
        self._forget_old_vehicles(frame)
        return [self._judge(change) for change in changes]

    def _look_at_lamps(self, frame: int, images: Mapping[str, np.ndarray], vehicles: Sequence[dict]) -> None:
        seen, crops = [], []
        for vehicle in vehicles:
            for camera, key in ACTIVE_BOX_KEYS.items():
                box = vehicle[key]
                area = (box[2] - box[0]) * (box[3] - box[1]) if box is not None else 0
                if area >= self.min_box_area:  # the rule ignores smaller ones
                    seen.append((vehicle["id"], camera, area))
                    crops.append(to_tensor(pad_crop(cut_crop(images[camera], box))))
        if not crops:
            return
        with torch.no_grad():
            lit = (torch.sigmoid(self.model(torch.stack(crops).to(self.device))) >= self.threshold).tolist()
        for (vehicle_id, camera, area), is_lit in zip(seen, lit):
            self.history.add(vehicle_id, frame, camera, area, is_lit)

    def _judge(self, change: DetectedLaneChange) -> BlinkerVerdict:
        views = self.history.before(change.vehicle_id, change.frame)
        answer = judge_lane_change(views, self.min_box_area, min_lit_frames=self.min_lit_frames)
        return BlinkerVerdict(change, answer, tuple(tuple(view) for view in views))

    def _forget_old_vehicles(self, frame: int) -> None:
        for vehicle_id in [key for key, seen in self._last_seen.items() if frame - seen > FORGET_AFTER_FRAMES]:
            del self._last_seen[vehicle_id]
            self.lane_changes.forget(vehicle_id)
            self.history.forget(vehicle_id)


def load_checker(map_name: str, weights: Optional[Path] = None, device: str = "auto") -> Optional[BlinkerChecker]:
    """The checker for one map, or None (with a message) when the default weights are not there.

    Weights asked for by name must exist.
    """
    path = Path(weights or DEFAULT_WEIGHTS)
    if not path.is_file():
        if weights is not None:
            raise FileNotFoundError(f"blinker weights not found: {path}")
        print(f"[blinkers] {path} not found: blinkers are not checked (weights are not in git)")
        return None
    torch_device = pick_device(device)
    model, threshold = load_model(path, torch_device)
    return BlinkerChecker(load_lane_map(map_name), model, threshold, torch_device)
