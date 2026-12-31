"""The real-time blinker check: lane changes found from the tracker's road positions, and each car's recent lamps.

The dataset's lane changes (lane_changes.py) come from SUMO's lane numbers, which the real pipeline does not have.
Here a vehicle's fused road position goes through ``LaneMap.locate`` every frame, and a lane change is a new lane
(counted from the inside) on the same stretch of road: the same zone, leg and number of lanes. Entering the ring is
not a lane change, and neither is a road that widens or narrows.

Leaving the ring has to be signalled too, so it is reported as well, with ``kind`` RING_EXIT: a car seen in the ring
for MIN_RING_FRAMES and then on an exit for SETTLE_FRAMES in a row. Its ring lane need not have settled, because a
car that takes the first exit may leave too soon for that. Where the exit's junction lane overlaps the ring the lane
map says "ring", so the exit is dated to the first frame off the ring's lanes.

Projected positions jitter, worst near a lane line, so a new lane counts only once the car has been seen in it,
clear of the line, for SETTLE_FRAMES frames; positions near the line neither settle a lane nor cancel a change.
A change also needs the car to have driven in its old lane for MIN_FRAMES_IN_OLD_LANE: a car entering the ring
for its inner lane first sweeps across the outer one for half a second or so, which SUMO does not count as a
lane change either, and until the car has settled its first ring lane, positions on the entry's junction lane
(which overlaps the ring lanes) do not count, however slowly it enters. Cars already in the ring are not
affected: entry junction lanes cover a quarter to a half of the ring lanes. Each stretch keeps its own state, so a frame located on another stretch (where a junction lane
covers a gap between the ring lanes) does not make the detector forget the car's lane.

The change is dated to the first frame in the new lane, as in lane_changes.py, so the two can be compared. It is
known only SETTLE_FRAMES or more frames later (``confirmed_frame``): whatever keeps frames for the 20-frame
window has to keep that many more. ``BlinkerHistory`` does: it keeps HISTORY_FRAMES frames, of which the rule
judges the WINDOW_FRAMES before the change.

The tracker sometimes passes a vehicle ID on to another car. What was known about the first car must not be used
for the second, so ``HandoverCheck`` looks for moves no car can make: too far for the time passed, or from an exit
to an entry. One such position may be a glitch; a second one near it means another car, and the detector starts
afresh. The caller has to clear the car's lamps too (``handed_over``).

Usage:
    detector, history = LaneChangeDetector(load_lane_map("roundabout_2lane")), BlinkerHistory()
    change = detector.update(vehicle_id, frame, x, y)    # a DetectedLaneChange or None, once per frame
    if detector.handed_over(vehicle_id, frame):
        history.forget(vehicle_id)
    history.add(vehicle_id, frame, camera, car_px, lit)  # once per camera that sees the car
    if change is not None:
        answer = judge_lane_change(history.before(vehicle_id, change.frame))
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Optional

from roundwatch.blinkers.rule import LANE_CHANGE, RING_EXIT, WINDOW_FRAMES
from roundwatch.compliance.lane_map import LaneMap, LanePosition

# Constants
SETTLE_FRAMES = 5  # frames in a lane, clear of its line, before it counts (0.25 s at 20 FPS); step 3 measures it
MIN_LINE_DISTANCE_M = 0.5  # closer to a lane line than this, a position does not say which lane the car is in
MIN_FRAMES_IN_OLD_LANE = 20  # from settling in a lane to leaving it (1 s); the sweep into the ring is shorter
MIN_RING_FRAMES = 10  # frames in the ring before leaving it counts (0.5 s); first-exit cars spend 45 or more there
MAX_GAP_FRAMES = 10  # a vehicle unseen for longer starts settling its new lane again
MAX_JUMP_M = 5.0  # a position may jump this far at once: up to 4.2 m measured when one camera loses the car
MAX_MOVE_M_PER_FRAME = 0.75  # plus this much for each frame passed (15 m/s at 20 FPS)
HISTORY_FRAMES = 60  # lamp frames kept: the 20 judged, plus the wait until a change is known (up to 35 measured)
LANE_ZONES = ("entry", "ring", "exit")  # "island" and "outside" have no lanes


@dataclass(frozen=True)
class DetectedLaneChange:
    vehicle_id: int
    frame: int  # first frame in the new lane
    confirmed_frame: int  # frame at which the change was known
    direction: str  # "left" (towards the inside) or "right" (towards the outside)
    from_lane: Optional[int]  # counted from the inside, 0 = innermost; None: left the ring before its lane had settled
    to_lane: int
    zone: str  # "entry", "ring" or "exit"; for a ring exit, where it went: "exit"
    leg: Optional[str]  # the leg, for entry and exit lanes
    kind: str = LANE_CHANGE  # or RING_EXIT


@dataclass(frozen=True)
class _Sighting:
    frame: int
    x: float
    y: float
    zone: str  # the last lane zone the car was in, when this position is on no lane

    def distance_to(self, other: "_Sighting") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


class HandoverCheck:
    """Finds the frames where a vehicle ID starts to follow another car."""

    SAME_CAR, SUSPECT, HANDED_OVER = "same car", "suspect", "handed over"

    def __init__(self) -> None:
        self._last: dict[int, _Sighting] = {}
        self._suspects: dict[int, _Sighting] = {}

    def update(self, vehicle_id: int, frame: int, x: float, y: float, zone: str) -> str:
        """SUSPECT: do not use this position. HANDED_OVER: from here on it is another car."""
        last, suspect = self._last.get(vehicle_id), self._suspects.pop(vehicle_id, None)
        if zone not in LANE_ZONES and last is not None:
            zone = last.zone
        here = _Sighting(frame, x, y, zone)
        if last is None:
            self._last[vehicle_id] = here
            return self.SAME_CAR
        if suspect is not None and self._can_follow(suspect, here) and suspect.distance_to(here) < last.distance_to(here):
            self._last[vehicle_id] = here
            return self.HANDED_OVER
        if self._can_follow(last, here):
            self._last[vehicle_id] = here
            return self.SAME_CAR
        self._suspects[vehicle_id] = here
        return self.SUSPECT

    def forget(self, vehicle_id: int) -> None:
        self._last.pop(vehicle_id, None)
        self._suspects.pop(vehicle_id, None)

    @staticmethod
    def _can_follow(before: _Sighting, after: _Sighting) -> bool:
        if before.zone == "exit" and after.zone == "entry":
            return False
        return before.distance_to(after) <= MAX_JUMP_M + MAX_MOVE_M_PER_FRAME * (after.frame - before.frame)


class BlinkerHistory:
    """The last HISTORY_FRAMES frames of every vehicle's lamps, per camera."""

    def __init__(self, history_frames: int = HISTORY_FRAMES) -> None:
        self.history_frames = history_frames
        self._views: dict[int, dict[str, deque]] = defaultdict(lambda: defaultdict(deque))

    def add(self, vehicle_id: int, frame: int, camera: str, car_px: int, lit: bool) -> None:
        view = self._views[vehicle_id][camera]
        view.append((frame, car_px, lit))
        while view[0][0] <= frame - self.history_frames:
            view.popleft()

    def before(self, vehicle_id: int, change_frame: int, window_frames: int = WINDOW_FRAMES) -> list[list[tuple[int, bool]]]:
        """Per camera, (car pixels, lamp lit) in the frames before a lane change, as ``judge_lane_change`` takes them."""
        return [[(car_px, lit) for frame, car_px, lit in view if change_frame - window_frames <= frame < change_frame]
                for view in self._views.get(vehicle_id, {}).values()]

    def forget(self, vehicle_id: int) -> None:
        """Drop a vehicle the tracker has finished with, or whose ID now follows another car."""
        self._views.pop(vehicle_id, None)


@dataclass(frozen=True)
class _RoadStretch:
    """Lane numbers can be compared only within one of these."""
    zone: str
    leg: Optional[str]
    lanes_here: int


@dataclass
class _VehicleLanes:
    stretch: _RoadStretch
    settled_lane: Optional[int] = None  # None until the first lane on this stretch has settled
    settled_lane_first_frame: int = 0
    new_lane: Optional[int] = None  # a lane the car has moved to, not settled yet
    new_lane_first_frame: int = 0
    new_lane_clear_frames: int = 0
    last_frame: int = 0


@dataclass
class _RingExit:
    """How far a vehicle has got with leaving the ring."""
    ring_frames: int = 0  # in the ring since its last exit
    exit_leg: Optional[str] = None  # the exit it seems to be on, not settled yet
    exit_first_frame: int = 0
    exit_frames: int = 0
    last_frame: int = 0


class LaneChangeDetector:
    """Feed it every vehicle's road position every frame; it returns each lane change and ring exit once."""

    def __init__(self, lane_map: LaneMap, settle_frames: int = SETTLE_FRAMES,
                 min_line_distance_m: float = MIN_LINE_DISTANCE_M, max_gap_frames: int = MAX_GAP_FRAMES,
                 min_frames_in_old_lane: int = MIN_FRAMES_IN_OLD_LANE) -> None:
        self.lane_map = lane_map
        self.settle_frames = settle_frames
        self.min_line_distance_m = min_line_distance_m
        self.max_gap_frames = max_gap_frames
        self.min_frames_in_old_lane = min_frames_in_old_lane
        self._vehicles: dict[int, dict[_RoadStretch, _VehicleLanes]] = {}
        self._ring_exits: dict[int, _RingExit] = {}
        self._handover_check = HandoverCheck()
        self._handover_frames: dict[int, int] = {}

    def update(self, vehicle_id: int, frame: int, x: float, y: float) -> Optional[DetectedLaneChange]:
        """The lane change or ring exit confirmed by this position, if any."""
        position = self.lane_map.locate(x, y)
        follows = self._handover_check.update(vehicle_id, frame, x, y, position.zone)
        if follows == HandoverCheck.SUSPECT:
            return None
        if follows == HandoverCheck.HANDED_OVER:
            self._vehicles.pop(vehicle_id, None)
            self._ring_exits.pop(vehicle_id, None)
            self._handover_frames[vehicle_id] = frame
        if position.zone not in LANE_ZONES or position.lane_from_inside is None:
            return None
        stretch = _RoadStretch(position.zone, position.leg, position.lanes_here)
        stretches = self._vehicles.setdefault(vehicle_id, {})
        lanes = stretches.get(stretch)
        if lanes is None:
            lanes = stretches[stretch] = _VehicleLanes(stretch, last_frame=frame)
        elif frame - lanes.last_frame > self.max_gap_frames:
            lanes.new_lane = None
        lanes.last_frame = frame
        clear = self._is_clear_of_line(position) and not (lanes.settled_lane is None and self._is_entering(position, x, y))
        lane_change = self._follow(vehicle_id, lanes, position, clear, frame)
        # Never both: a lane change on an exit takes MIN_FRAMES_IN_OLD_LANE there, a ring exit is known before that
        return self._follow_ring_exit(vehicle_id, position, frame) or lane_change

    def forget(self, vehicle_id: int) -> None:
        """Drop a vehicle the tracker has finished with."""
        self._vehicles.pop(vehicle_id, None)
        self._ring_exits.pop(vehicle_id, None)
        self._handover_check.forget(vehicle_id)
        self._handover_frames.pop(vehicle_id, None)

    def handed_over(self, vehicle_id: int, frame: int) -> bool:
        """Whether the ID was found to follow another car at this frame."""
        return self._handover_frames.get(vehicle_id) == frame

    def _is_clear_of_line(self, position: LanePosition) -> bool:
        return position.dist_to_line_m is None or position.dist_to_line_m >= self.min_line_distance_m

    def _is_entering(self, position: LanePosition, x: float, y: float) -> bool:
        """In the ring, but also on an entry's junction lane."""
        return position.zone == "ring" and any(lane.zone == "entry" and lane.is_connection
                                               for lane in self.lane_map.lanes_at(x, y))

    def _follow(self, vehicle_id: int, lanes: _VehicleLanes, position: LanePosition, clear: bool,
                frame: int) -> Optional[DetectedLaneChange]:
        lane = position.lane_from_inside
        if lane == lanes.settled_lane:
            if clear:
                lanes.new_lane = None  # back in its lane: the move did not happen
            return None
        if lane != lanes.new_lane:
            lanes.new_lane, lanes.new_lane_first_frame, lanes.new_lane_clear_frames = lane, frame, 0
        if clear:
            lanes.new_lane_clear_frames += 1
        if lanes.new_lane_clear_frames < self.settle_frames:
            return None

        previous_lane, previous_lane_first_frame = lanes.settled_lane, lanes.settled_lane_first_frame
        lanes.settled_lane, lanes.settled_lane_first_frame, lanes.new_lane = lane, lanes.new_lane_first_frame, None
        if previous_lane is None:
            return None  # the first lane seen on this stretch, not a change
        if lanes.new_lane_first_frame - previous_lane_first_frame < self.min_frames_in_old_lane:
            return None  # only passing through the old lane, as when sweeping into the ring
        return DetectedLaneChange(
            vehicle_id=vehicle_id, frame=lanes.new_lane_first_frame, confirmed_frame=frame,
            direction="right" if lane > previous_lane else "left", from_lane=previous_lane, to_lane=lane,
            zone=lanes.stretch.zone, leg=lanes.stretch.leg)

    def _follow_ring_exit(self, vehicle_id: int, position: LanePosition, frame: int) -> Optional[DetectedLaneChange]:
        state = self._ring_exits.setdefault(vehicle_id, _RingExit())
        unseen_too_long = frame - state.last_frame > self.max_gap_frames
        state.last_frame = frame
        if position.zone == "ring":
            state.ring_frames += 1
        if position.zone != "exit":
            state.exit_frames = 0  # not leaving after all, or only at the edge of the ring
            return None
        if state.exit_frames == 0 or position.leg != state.exit_leg or unseen_too_long:
            state.exit_leg, state.exit_first_frame, state.exit_frames = position.leg, frame, 0
        state.exit_frames += 1
        if state.ring_frames < MIN_RING_FRAMES or state.exit_frames < self.settle_frames:
            return None
        state.ring_frames = 0  # reported once
        return DetectedLaneChange(
            vehicle_id=vehicle_id, frame=state.exit_first_frame, confirmed_frame=frame, direction="right",
            from_lane=self._last_ring_lane(vehicle_id), to_lane=position.lane_from_inside, zone=position.zone,
            leg=position.leg, kind=RING_EXIT)

    def _last_ring_lane(self, vehicle_id: int) -> Optional[int]:
        ring_lanes = [lanes for stretch, lanes in self._vehicles[vehicle_id].items()
                      if stretch.zone == "ring" and lanes.settled_lane is not None]
        return max(ring_lanes, key=lambda lanes: lanes.last_frame).settled_lane if ring_lanes else None


def find_tracked_lane_changes(lane_map: LaneMap, vehicle_id: int, positions: Iterable[tuple[int, float, float]],
                              **detector_settings) -> list[DetectedLaneChange]:
    """Every lane change and ring exit in one vehicle's (frame, x, y) positions, for recorded tracks."""
    detector = LaneChangeDetector(lane_map, **detector_settings)
    changes = (detector.update(vehicle_id, frame, x, y) for frame, x, y in positions)
    return [change for change in changes if change is not None]
