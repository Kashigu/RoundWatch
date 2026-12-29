"""Real-time blinker check (roundwatch/blinkers/runtime.py): lane changes from tracked road positions.

Synthetic drives on roundabout_2lane's ring, between legs E and S (20-70 degrees). Positions are given as offsets
from the line between the two ring lanes (negative = inner lane), because the line is not at exactly 18 m all
round. Needs SUMO_HOME for sumolib only.
"""

from __future__ import annotations

import math

import pytest

from roundwatch.blinkers.runtime import (MAX_GAP_FRAMES, SETTLE_FRAMES, LaneChangeDetector,
                                         find_tracked_lane_changes)
from roundwatch.compliance.lane_map import load_lane_map

# Constants
INNER_M, OUTER_M = -2.0, 2.0  # lane centres, from the line between the ring lanes
NEAR_LINE_INNER_M, NEAR_LINE_OUTER_M = -0.3, 0.3  # too close to the line to say which lane
START_DEG, DEG_PER_FRAME = 70.0, 1.0  # the ring is driven with the angle going down (clockwise in CARLA)
VEHICLE = 7


@pytest.fixture(scope="module")
def lane_map():
    return load_lane_map("roundabout_2lane")


def ring_drive(lane_map, offsets_m: list[float], first_frame: int = 0) -> list[tuple[int, float, float]]:
    """(frame, x, y) of a car at these offsets from the lane line, one frame each, along the ring."""
    positions = []
    for step, offset_m in enumerate(offsets_m):
        angle_deg = START_DEG - step * DEG_PER_FRAME
        line_radius_m = (lane_map.ring_lane_radius(0, angle_deg) + lane_map.ring_lane_radius(1, angle_deg)) / 2
        radius_m, angle = line_radius_m + offset_m, math.radians(angle_deg)
        positions.append((first_frame + step, lane_map.centre[0] + radius_m * math.cos(angle),
                          lane_map.centre[1] + radius_m * math.sin(angle)))
    assert all(lane_map.locate(x, y).zone == "ring" for _, x, y in positions)
    return positions


def first_frame_in_lane(lane_map, positions, lane: int) -> int:
    return next(frame for frame, x, y in positions if lane_map.locate(x, y).lane_from_inside == lane)


def test_a_gradual_move_to_the_outer_lane_is_one_change_dated_like_the_ground_truth(lane_map):
    offsets_m = [INNER_M] * 15 + [INNER_M + 0.4 * step for step in range(1, 10)] + [OUTER_M] * 16
    positions = ring_drive(lane_map, offsets_m)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert len(changes) == 1
    change = changes[0]
    assert (change.direction, change.from_lane, change.to_lane, change.zone) == ("right", 0, 1, "ring")
    assert change.frame == first_frame_in_lane(lane_map, positions, 1)  # first frame in the new lane
    assert change.confirmed_frame > change.frame  # known only once settled


def test_a_move_to_the_inner_lane_is_a_left_change(lane_map):
    changes = find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [OUTER_M] * 10 + [INNER_M] * 10))
    assert [(change.direction, change.from_lane, change.to_lane) for change in changes] == [("left", 1, 0)]


def test_jitter_across_the_line_is_not_a_change(lane_map):
    jitter = [NEAR_LINE_INNER_M, NEAR_LINE_OUTER_M] * 15
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [INNER_M] * 10 + jitter + [INNER_M] * 5)) == []


def test_jitter_on_the_old_side_does_not_cancel_a_change(lane_map):
    # Clear in the outer lane, a near-line position back in the inner lane, then clear in the outer lane again
    offsets_m = [INNER_M] * 10 + [OUTER_M] * (SETTLE_FRAMES - 1) + [NEAR_LINE_INNER_M] + [OUTER_M] * 5
    positions = ring_drive(lane_map, offsets_m)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert [change.frame for change in changes] == [positions[10][0]]


def test_a_short_visit_to_the_other_lane_is_not_a_change(lane_map):
    offsets_m = [INNER_M] * 10 + [OUTER_M] * (SETTLE_FRAMES - 1) + [INNER_M] * 10
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, offsets_m)) == []


def test_the_first_lane_seen_is_not_a_change(lane_map):
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [OUTER_M] * 20)) == []


def test_entering_the_ring_is_not_a_change(lane_map):
    entry_lane = next(lane for lane in lane_map.lanes
                      if lane.zone == "entry" and lane.leg == "E" and not lane.is_connection and lane.lane_from_inside == 1)
    entry_points = [entry_lane.centreline.interpolate(share, normalized=True) for share in (0.1, 0.3, 0.5, 0.7, 0.9)]
    on_entry = [(frame, point.x, point.y) for frame, point in enumerate(entry_points * 2)]
    in_ring = ring_drive(lane_map, [INNER_M] * 10, first_frame=len(on_entry))
    assert find_tracked_lane_changes(lane_map, VEHICLE, on_entry + in_ring) == []


def test_a_long_gap_restarts_the_settling(lane_map):
    before_gap = ring_drive(lane_map, [INNER_M] * 10 + [OUTER_M] * (SETTLE_FRAMES - 1))
    first_after_gap = before_gap[-1][0] + MAX_GAP_FRAMES + 1
    after_gap = ring_drive(lane_map, [OUTER_M] * SETTLE_FRAMES, first_frame=first_after_gap)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, before_gap + after_gap)
    assert [change.frame for change in changes] == [first_after_gap]


def test_vehicles_are_followed_apart_and_each_change_is_reported_once(lane_map):
    detector = LaneChangeDetector(lane_map)
    changing = ring_drive(lane_map, [INNER_M] * 10 + [OUTER_M] * 20)
    staying = ring_drive(lane_map, [OUTER_M] * 10 + [OUTER_M] * 20)
    reported = []
    for (frame, x, y), (_, other_x, other_y) in zip(changing, staying):
        reported += [change for change in (detector.update(1, frame, x, y), detector.update(2, frame, other_x, other_y))
                     if change is not None]
    assert [(change.vehicle_id, change.to_lane) for change in reported] == [(1, 1)]
    detector.forget(1)
    assert detector.update(1, 100, *changing[0][1:]) is None  # forgotten: its first lane again
