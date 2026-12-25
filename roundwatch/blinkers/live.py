"""Blinkers in the live loop (roundwatch/live.py): did each car signal before changing lanes on the ring? EXPERIMENTAL.

Step 6 of docs/blinkers/cnn_plan.md, in its first form. Every frame, the CNN judges the crop of each tracked car
that is on an entry or the ring, in each camera that sees it, and each car keeps a short history per camera
(box area, lit). A lane change is the car's lane on the lane map (``LaneMap.locate``) changing while it stays on
the ring, once the new lane has held for HOLD_FRAMES. The 20-frame rule (rule.py) then judges the frames
before it.

Not measured yet (the plan's steps 2 and 6): the CNN was trained on the simulator's exact crops, and here it
sees YOLO boxes; and the size limit, DEFAULT_MIN_CAR_PX, counts visible pixels, while a YOLO box's area is
always larger, so this lets smaller cars count as "seen".

First live run (roundabout_2lane, 2026-12-25): every answer was "can't tell". The map's traffic uses car
models whose blinkers CARLA barely shows (not the four of BLINKER_MODELS in lane_compliance/scenario.py), the
live cameras are 1280x720 while the dataset was recorded at 1920x1080 (cars and lamps about 2.25x smaller
in pixels), and cars near the line between the ring lanes give 2-4 "lane changes" each.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roundwatch.blinkers.dataset import DEFAULT_MIN_CAR_PX, WINDOW_FRAMES
from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED, judge_lane_change
from roundwatch.compliance.lane_map import LaneMap
from roundwatch.paths import MODELS_DIR

# The best of the trained models on the validation recordings (models/training_reports/): 97.7 % of lit
# crops found, 0.5 % false alarms
DEFAULT_LIVE_WEIGHTS = MODELS_DIR / "blinker_cnn_faint_seed2.pt"
HOLD_FRAMES = 5         # frames the new lane must hold, so tracking jitter is not a lane change
HISTORY_FRAMES = 60     # kept per car and camera
JUDGED_ZONES = ("entry", "ring")
CAMERA_BOXES = ((1, "active_s"), (2, "active_n"))

Predict = Callable[[List[np.ndarray]], List[bool]]


def cnn_predictor(weights: Path = DEFAULT_LIVE_WEIGHTS) -> Predict:
    """The CNN as a function: BGR crops in, lit or not out, in one batch on the GPU if there is one."""
    import torch

    from roundwatch.blinkers.model import load_model, pad_crop, to_tensor

    model, threshold = load_model(weights)
    device = next(model.parameters()).device

    @torch.no_grad()
    def predict(crops: List[np.ndarray]) -> List[bool]:
        if not crops:
            return []
        batch = torch.stack([to_tensor(pad_crop(crop)) for crop in crops]).to(device)
        return (torch.sigmoid(model(batch)) >= threshold).cpu().tolist()

    return predict


def summarise(answers: Sequence[str]) -> Optional[str]:
    """One answer per car: any unsignalled change counts; None if it never changed lanes."""
    for answer in (NOT_SIGNALLED, CANNOT_TELL, SIGNALLED):
        if answer in answers:
            return answer
    return None


class BlinkerWatcher:
    """Keeps, per tracked car, its lit/unlit history and the verdict of each of its lane changes."""

    def __init__(self, lane_map: LaneMap, predict: Optional[Predict] = None,
                 min_car_px: int = DEFAULT_MIN_CAR_PX) -> None:
        self.lane_map = lane_map
        self.predict = predict or cnn_predictor()
        self.min_car_px = min_car_px
        self._history: Dict[int, Dict[int, Deque[Tuple[int, int, bool]]]] = defaultdict(dict)
        self._lane: Dict[int, int] = {}                     # lane the car settled in
        self._pending: Dict[int, Tuple[int, int, int]] = {}  # (lane, first frame in it, frames held)
        self._answers: Dict[int, List[str]] = defaultdict(list)

    def update(self, step: int, frames: Dict[int, np.ndarray], active_tracks: Sequence[Dict[str, Any]]) -> None:
        """Call once per frame with the raw camera images (by camera number) and the fused tracks."""
        crops, owners = [], []
        for trk in active_tracks:
            position = self.lane_map.locate(*trk["road"][:2])
            if position.zone not in JUDGED_ZONES:
                continue
            for cam, key in CAMERA_BOXES:
                box = trk.get(key)
                if box is None or cam not in frames:
                    continue
                crop = self._crop(frames[cam], box)
                if crop is not None:
                    crops.append(crop)
                    owners.append((trk["id"], cam, crop.shape[0] * crop.shape[1]))
            if position.zone == "ring" and position.lane_from_inside is not None:
                self._follow_lane(trk["id"], position.lane_from_inside, step)
        for (tid, cam, area), lit in zip(owners, self.predict(crops)):
            history = self._history[tid].setdefault(cam, deque(maxlen=HISTORY_FRAMES))
            history.append((step, area, bool(lit)))

    def result(self, track_id: int) -> Optional[Dict[str, Any]]:
        """``{"result": "signalled" | "not signalled" | "can't tell", "lane_changes": n}``; None if no change."""
        answers = self._answers.get(track_id, [])
        answer = summarise(answers)
        return None if answer is None else {"result": answer, "lane_changes": len(answers)}

    def _follow_lane(self, tid: int, lane: int, step: int) -> None:
        settled = self._lane.setdefault(tid, lane)
        if lane == settled:
            self._pending.pop(tid, None)
            return
        pending_lane, first, held = self._pending.get(tid, (lane, step, 0))
        if pending_lane != lane:
            pending_lane, first, held = lane, step, 0
        held += 1
        if held < HOLD_FRAMES:
            self._pending[tid] = (pending_lane, first, held)
            return
        # The car settled in another lane: judge the frames before its first frame there
        self._lane[tid] = lane
        self._pending.pop(tid, None)
        views = [[(area, lit) for frame, area, lit in history if first - WINDOW_FRAMES <= frame < first]
                 for history in self._history.get(tid, {}).values()]
        self._answers[tid].append(judge_lane_change(views, self.min_car_px))

    @staticmethod
    def _crop(image: np.ndarray, box: Sequence[float]) -> Optional[np.ndarray]:
        height, width = image.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(width, int(box[2])), min(height, int(box[3]))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        return image[y1:y2, x1:x2]
