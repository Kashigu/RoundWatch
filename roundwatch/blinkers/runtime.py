"""The real-time blinker check, part 1: lane changes found from the tracker's road positions.

The dataset's lane changes (lane_changes.py) come from SUMO's lane numbers, which the real pipeline does not have.
Here a vehicle's fused road position goes through ``LaneMap.locate`` every frame, and a lane change is a new lane
(counted from the inside) on the same stretch of road: the same zone, leg and number of lanes. Entering the ring or
leaving it is not a lane change, and neither is a road that widens or narrows.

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
window has to keep that many more.

Usage:
    detector = LaneChangeDetector(load_lane_map("roundabout_2lane"))
    change = detector.update(vehicle_id, frame, x, y)    # a DetectedLaneChange or None, once per frame
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from roundwatch.compliance.lane_map import LaneMap, LanePosition

# Constants
SETTLE_FRAMES = 5  # frames in a lane, clear of its line, before it counts (0.25 s at 20 FPS); step 3 measures it
MIN_LINE_DISTANCE_M = 0.5  # closer to a lane line than this, a position does not say which lane the car is in
MIN_FRAMES_IN_OLD_LANE = 20  # from settling in a lane to leaving it (1 s); the sweep into the ring is shorter
MAX_GAP_FRAMES = 10  # a vehicle unseen for longer starts settling its new lane again
LANE_ZONES = ("entry", "ring", "exit")  # "island" and "outside" have no lanes


@dataclass(frozen=True)
class DetectedLaneChange:
    vehicle_id: int
    frame: int  # first frame in the new lane
    confirmed_frame: int  # frame at which the change was known
    direction: str  # "left" (towards the inside) or "right" (towards the outside)
    from_lane: int  # counted from the inside, 0 = innermost
    to_lane: int
    zone: str  # "entry", "ring" or "exit"
    leg: Optional[str]  # the leg, for entry and exit lanes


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


class LaneChangeDetector:
    """Feed it every vehicle's road position every frame; it returns each lane change once."""

    def __init__(self, lane_map: LaneMap, settle_frames: int = SETTLE_FRAMES,
                 min_line_distance_m: float = MIN_LINE_DISTANCE_M, max_gap_frames: int = MAX_GAP_FRAMES,
                 min_frames_in_old_lane: int = MIN_FRAMES_IN_OLD_LANE) -> None:
        self.lane_map = lane_map
        self.settle_frames = settle_frames
        self.min_line_distance_m = min_line_distance_m
        self.max_gap_frames = max_gap_frames
        self.min_frames_in_old_lane = min_frames_in_old_lane
        self._vehicles: dict[int, dict[_RoadStretch, _VehicleLanes]] = {}

    def update(self, vehicle_id: int, frame: int, x: float, y: float) -> Optional[DetectedLaneChange]:
        """The lane change confirmed by this position, if any."""
        position = self.lane_map.locate(x, y)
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
        return self._follow(vehicle_id, lanes, position, clear, frame)

    def forget(self, vehicle_id: int) -> None:
        """Drop a vehicle the tracker has finished with."""
        self._vehicles.pop(vehicle_id, None)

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


def find_tracked_lane_changes(lane_map: LaneMap, vehicle_id: int, positions: Iterable[tuple[int, float, float]],
                              **detector_settings) -> list[DetectedLaneChange]:
    """Every lane change in one vehicle's (frame, x, y) positions, for recorded tracks."""
    detector = LaneChangeDetector(lane_map, **detector_settings)
    changes = (detector.update(vehicle_id, frame, x, y) for frame, x, y in positions)
    return [change for change in changes if change is not None]
