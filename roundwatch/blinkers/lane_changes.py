"""Find the lane changes in a recording's ground truth (gt.jsonl of record_dataset.py)."""

from __future__ import annotations

from typing import NamedTuple

from roundwatch.blinkers.rule import LANE_CHANGE


class LaneChange(NamedTuple):
    sumo_id: str
    frame: int  # first frame in the new lane
    direction: str  # "left" or "right"
    kind: str = LANE_CHANGE  # or RING_EXIT, which find_lane_changes does not look for


def find_lane_changes(frames: list[dict]) -> list[LaneChange]:
    """Every time a car's SUMO lane changes while it stays on the same road, in time order."""
    last_lane: dict = {}
    changes = []
    for record in frames:
        for vehicle in record["vehicles"]:
            edge, lane = vehicle["sumo_edge"], vehicle["sumo_lane"]
            previous_edge, previous_lane = last_lane.get(vehicle["sumo_id"], (None, None))
            if edge is not None and edge == previous_edge and lane != previous_lane:
                direction = "left" if lane > previous_lane else "right"  # SUMO counts lanes from the right
                changes.append(LaneChange(vehicle["sumo_id"], record["frame"], direction))
            last_lane[vehicle["sumo_id"]] = (edge, lane)
    return changes
