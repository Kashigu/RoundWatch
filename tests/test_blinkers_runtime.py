"""Real-time blinker check (roundwatch/blinkers/runtime.py): lane changes from tracked road positions.

Synthetic drives on roundabout_2lane's ring, between legs W and S (136 down to about 96 degrees), where no
entry's junction lane overlaps the ring lanes. Positions are given as offsets
from the line between the two ring lanes (negative = inner lane), because the line is not at exactly 18 m all
round. Needs SUMO_HOME for sumolib only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from roundwatch.blinkers.rule import (CANNOT_TELL, LANE_CHANGE, NOT_SIGNALLED, RING_EXIT, SIGNALLED, WINDOW_FRAMES,
                                      judge_lane_change)
from roundwatch.blinkers.runtime import (HISTORY_FRAMES, MAX_GAP_FRAMES, MIN_FRAMES_IN_OLD_LANE,
                                         MIN_RING_FRAMES, SETTLE_FRAMES,
                                         BlinkerHistory, LaneChangeDetector, find_tracked_lane_changes)
from roundwatch.compliance.lane_map import load_lane_map

# Constants
INNER_M, OUTER_M = -2.0, 2.0  # lane centres, from the line between the ring lanes
NEAR_LINE_INNER_M, NEAR_LINE_OUTER_M = -0.3, 0.3  # too close to the line to say which lane
START_DEG, DEG_PER_FRAME = 136.0, 0.4  # the ring is driven with the angle going down (clockwise in CARLA)
LONG_FRAMES = MIN_FRAMES_IN_OLD_LANE + 5  # long enough in a lane for leaving it to count
# Entry S's junction lane overlaps the outer ring lane at 50-84 degrees and the inner one at 50-72
UNDER_ENTRY_S_DEG, PAST_ENTRY_S_DEG = 80.0, 48.0
EXIT_S_DEG, EXIT_M_PER_FRAME = 100.0, 0.5  # exit S leaves the ring about here
VEHICLE = 7


@pytest.fixture(scope="module")
def lane_map():
    return load_lane_map("roundabout_2lane")


def ring_drive(lane_map, offsets_m: list[float], first_frame: int = 0, start_deg: float = START_DEG,
               deg_per_frame: float = DEG_PER_FRAME) -> list[tuple[int, float, float]]:
    """(frame, x, y) of a car at these offsets from the lane line, one frame each, along the ring."""
    positions = []
    for step, offset_m in enumerate(offsets_m):
        angle_deg = start_deg - step * deg_per_frame
        line_radius_m = (lane_map.ring_lane_radius(0, angle_deg) + lane_map.ring_lane_radius(1, angle_deg)) / 2
        radius_m, angle = line_radius_m + offset_m, math.radians(angle_deg)
        positions.append((first_frame + step, lane_map.centre[0] + radius_m * math.cos(angle),
                          lane_map.centre[1] + radius_m * math.sin(angle)))
    return positions


def first_frame_in_lane(lane_map, positions, lane: int) -> int:
    return next(frame for frame, x, y in positions if lane_map.locate(x, y).lane_from_inside == lane)


def test_a_gradual_move_to_the_outer_lane_is_one_change_dated_like_the_ground_truth(lane_map):
    offsets_m = [INNER_M] * LONG_FRAMES + [INNER_M + 0.4 * step for step in range(1, 10)] + [OUTER_M] * 16
    positions = ring_drive(lane_map, offsets_m)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert len(changes) == 1
    change = changes[0]
    assert (change.direction, change.from_lane, change.to_lane, change.zone) == ("right", 0, 1, "ring")
    assert change.frame == first_frame_in_lane(lane_map, positions, 1)  # first frame in the new lane
    assert change.confirmed_frame > change.frame  # known only once settled


def test_a_move_to_the_inner_lane_is_a_left_change(lane_map):
    changes = find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [OUTER_M] * LONG_FRAMES + [INNER_M] * 10))
    assert [(change.direction, change.from_lane, change.to_lane) for change in changes] == [("left", 1, 0)]


def test_jitter_across_the_line_is_not_a_change(lane_map):
    jitter = [NEAR_LINE_INNER_M, NEAR_LINE_OUTER_M] * 15
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [INNER_M] * LONG_FRAMES + jitter + [INNER_M] * 5)) == []


def test_jitter_on_the_old_side_does_not_cancel_a_change(lane_map):
    # Clear in the outer lane, a near-line position back in the inner lane, then clear in the outer lane again
    offsets_m = [INNER_M] * LONG_FRAMES + [OUTER_M] * (SETTLE_FRAMES - 1) + [NEAR_LINE_INNER_M] + [OUTER_M] * 5
    positions = ring_drive(lane_map, offsets_m)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert [change.frame for change in changes] == [positions[LONG_FRAMES][0]]


def test_a_short_visit_to_the_other_lane_is_not_a_change(lane_map):
    offsets_m = [INNER_M] * LONG_FRAMES + [OUTER_M] * (SETTLE_FRAMES - 1) + [INNER_M] * 10
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, offsets_m)) == []


def test_sweeping_across_the_outer_lane_into_the_inner_one_is_not_a_change(lane_map):
    # Entering the ring for the inner lane: a moment in the outer lane, then the inner lane (SUMO: no change)
    offsets_m = [OUTER_M] * (MIN_FRAMES_IN_OLD_LANE - 5) + [INNER_M] * LONG_FRAMES
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, offsets_m)) == []


def test_a_slow_sweep_into_the_ring_is_not_a_change(lane_map):
    # Longer in the outer lane than MIN_FRAMES_IN_OLD_LANE, but still on entry S's junction lane all that time
    sweep_frames = MIN_FRAMES_IN_OLD_LANE + 10
    sweep_deg_per_frame = (UNDER_ENTRY_S_DEG - 74.0) / sweep_frames
    sweep = ring_drive(lane_map, [OUTER_M] * sweep_frames, start_deg=UNDER_ENTRY_S_DEG, deg_per_frame=sweep_deg_per_frame)
    inner = ring_drive(lane_map, [INNER_M] * LONG_FRAMES, first_frame=sweep_frames, start_deg=PAST_ENTRY_S_DEG)
    assert find_tracked_lane_changes(lane_map, VEHICLE, sweep + inner) == []


def test_a_car_in_the_ring_still_changes_lanes_where_an_entry_joins(lane_map):
    in_inner_lane = ring_drive(lane_map, [INNER_M] * LONG_FRAMES, start_deg=100.0)
    under_entry = ring_drive(lane_map, [OUTER_M] * 15, first_frame=LONG_FRAMES, start_deg=UNDER_ENTRY_S_DEG)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, in_inner_lane + under_entry)
    assert [(change.frame, change.to_lane) for change in changes] == [(LONG_FRAMES, 1)]


def test_the_first_lane_seen_is_not_a_change(lane_map):
    assert find_tracked_lane_changes(lane_map, VEHICLE, ring_drive(lane_map, [OUTER_M] * 20)) == []


def test_entering_the_ring_is_not_a_change(lane_map):
    entry_lane = next(lane for lane in lane_map.lanes
                      if lane.zone == "entry" and lane.leg == "E" and not lane.is_connection and lane.lane_from_inside == 1)
    entry_points = [entry_lane.centreline.interpolate(share, normalized=True) for share in (0.1, 0.3, 0.5, 0.7, 0.9)]
    on_entry = [(frame, point.x, point.y) for frame, point in enumerate(entry_points * 2)]
    in_ring = ring_drive(lane_map, [INNER_M] * 10, first_frame=len(on_entry))
    assert find_tracked_lane_changes(lane_map, VEHICLE, on_entry + in_ring) == []


def test_a_frame_located_on_another_road_does_not_lose_the_lane(lane_map):
    positions = ring_drive(lane_map, [INNER_M] * LONG_FRAMES + [OUTER_M] * 10)
    entry_lane = next(lane for lane in lane_map.lanes if lane.zone == "entry" and not lane.is_connection)
    on_entry = entry_lane.centreline.interpolate(0.5, normalized=True)
    glitch_frame = LONG_FRAMES - 3
    positions[glitch_frame] = (positions[glitch_frame][0], on_entry.x, on_entry.y)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert [(change.frame, change.to_lane) for change in changes] == [(LONG_FRAMES, 1)]


def test_a_long_gap_restarts_the_settling(lane_map):
    before_gap = ring_drive(lane_map, [INNER_M] * LONG_FRAMES + [OUTER_M] * (SETTLE_FRAMES - 1))
    first_after_gap = before_gap[-1][0] + MAX_GAP_FRAMES + 1
    after_gap = ring_drive(lane_map, [OUTER_M] * SETTLE_FRAMES, first_frame=first_after_gap)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, before_gap + after_gap)
    assert [change.frame for change in changes] == [first_after_gap]


def test_vehicles_are_followed_apart_and_each_change_is_reported_once(lane_map):
    detector = LaneChangeDetector(lane_map)
    changing = ring_drive(lane_map, [INNER_M] * LONG_FRAMES + [OUTER_M] * 20)
    staying = ring_drive(lane_map, [OUTER_M] * (LONG_FRAMES + 20))
    reported = []
    for (frame, x, y), (_, other_x, other_y) in zip(changing, staying):
        reported += [change for change in (detector.update(1, frame, x, y), detector.update(2, frame, other_x, other_y))
                     if change is not None]
    assert [(change.vehicle_id, change.to_lane) for change in reported] == [(1, 1)]
    detector.forget(1)
    assert detector.update(1, 100, *changing[0][1:]) is None  # forgotten: its first lane again


def lane_point(lane_map, zone: str, leg: str, share: float) -> tuple[float, float]:
    lane = next(lane for lane in lane_map.lanes if lane.zone == zone and lane.leg == leg and not lane.is_connection)
    point = lane.centreline.interpolate(share, normalized=True)
    return point.x, point.y


def handover_frames(lane_map, positions) -> list[int]:
    detector = LaneChangeDetector(lane_map)
    frames = []
    for frame, x, y in positions:
        detector.update(VEHICLE, frame, x, y)
        if detector.handed_over(VEHICLE, frame):
            frames.append(frame)
    return frames


def test_an_id_that_jumps_to_a_car_in_the_other_lane_is_not_a_change(lane_map):
    first_car = ring_drive(lane_map, [OUTER_M] * LONG_FRAMES)
    second_car = ring_drive(lane_map, [INNER_M] * LONG_FRAMES, first_frame=LONG_FRAMES, start_deg=START_DEG + 180)
    assert find_tracked_lane_changes(lane_map, VEHICLE, first_car + second_car) == []
    assert handover_frames(lane_map, first_car + second_car) == [LONG_FRAMES + 1]  # known at its second position


def test_an_id_that_goes_from_an_exit_to_an_entry_follows_another_car(lane_map):
    exit_x, exit_y = lane_point(lane_map, "exit", "S", 0.0)
    entry_x, entry_y = lane_point(lane_map, "entry", "S", 1.0)
    # Long enough apart for the distance alone to be possible
    positions = [(0, exit_x, exit_y), (1, exit_x, exit_y), (40, entry_x, entry_y), (41, entry_x, entry_y)]
    assert handover_frames(lane_map, positions) == [41]


def test_a_position_jump_between_cameras_is_the_same_car(lane_map):
    before = ring_drive(lane_map, [INNER_M] * LONG_FRAMES)
    after = ring_drive(lane_map, [INNER_M] * 10, first_frame=LONG_FRAMES, start_deg=START_DEG - LONG_FRAMES * DEG_PER_FRAME - 14)
    assert 3.5 < math.dist(before[-1][1:], after[0][1:]) < 4.5
    assert handover_frames(lane_map, before + after) == []


def ring_drive_to_exit_s(lane_map, offsets_m: list[float]) -> list[tuple[int, float, float]]:
    """Along the ring, ending where exit S leaves it."""
    return ring_drive(lane_map, offsets_m, start_deg=EXIT_S_DEG + (len(offsets_m) - 1) * DEG_PER_FRAME)


def exit_drive(lane_map, first_frame: int, frames: int = 20) -> list[tuple[int, float, float]]:
    """Out of the ring onto exit S, from the first point that is off the ring's lanes."""
    exit_s = [lane for lane in lane_map.lanes if lane.zone == "exit" and lane.leg == "S" and lane.lane_from_inside == 1]
    points = [lane.centreline.interpolate(distance_m)
              for lane in sorted(exit_s, key=lambda lane: not lane.is_connection)  # the junction lane, then the road
              for distance_m in np.arange(0, lane.centreline.length, EXIT_M_PER_FRAME)]
    off_the_ring = [point for point in points if lane_map.locate(point.x, point.y).zone == "exit"][:frames]
    return [(first_frame + step, point.x, point.y) for step, point in enumerate(off_the_ring)]


def ring_exits(lane_map, positions) -> list:
    return [change for change in find_tracked_lane_changes(lane_map, VEHICLE, positions) if change.kind == RING_EXIT]


def test_leaving_the_ring_is_reported_once_dated_to_the_first_frame_on_the_exit(lane_map):
    positions = ring_drive_to_exit_s(lane_map, [OUTER_M] * LONG_FRAMES) + exit_drive(lane_map, LONG_FRAMES)
    (change,) = find_tracked_lane_changes(lane_map, VEHICLE, positions)
    assert (change.kind, change.direction, change.from_lane, change.zone, change.leg) == (RING_EXIT, "right", 1, "exit", "S")
    assert (change.frame, change.confirmed_frame) == (LONG_FRAMES, LONG_FRAMES + SETTLE_FRAMES - 1)


def test_a_car_that_leaves_before_its_ring_lane_has_settled_is_reported(lane_map):
    near_line = ring_drive_to_exit_s(lane_map, [NEAR_LINE_OUTER_M] * MIN_RING_FRAMES)
    (change,) = ring_exits(lane_map, near_line + exit_drive(lane_map, MIN_RING_FRAMES))
    assert (change.frame, change.from_lane) == (MIN_RING_FRAMES, None)


def test_jitter_at_the_edge_of_the_ring_gives_one_exit(lane_map):
    in_ring = ring_drive_to_exit_s(lane_map, [OUTER_M] * LONG_FRAMES)
    ring_edge, exit_edge = in_ring[-1][1:], exit_drive(lane_map, 0)[0][1:]
    jitter = [(LONG_FRAMES + step, *place) for step, place in enumerate([exit_edge, exit_edge, ring_edge] * 4)]
    on_exit = exit_drive(lane_map, LONG_FRAMES + len(jitter))
    assert [change.frame for change in ring_exits(lane_map, in_ring + jitter + on_exit)] == [on_exit[0][0]]


def test_a_glimpse_of_the_exit_while_driving_past_it_is_not_an_exit(lane_map):
    before = ring_drive_to_exit_s(lane_map, [OUTER_M] * LONG_FRAMES)
    glimpse = [(LONG_FRAMES + step, *exit_drive(lane_map, 0)[0][1:]) for step in range(SETTLE_FRAMES - 1)]
    past_it = ring_drive(lane_map, [OUTER_M] * 20, first_frame=LONG_FRAMES + len(glimpse), start_deg=EXIT_S_DEG - 1)
    assert ring_exits(lane_map, before + glimpse + past_it) == []


def test_a_car_first_seen_on_the_exit_is_not_reported(lane_map):
    assert find_tracked_lane_changes(lane_map, VEHICLE, exit_drive(lane_map, 0)) == []


def test_a_lane_change_in_the_ring_and_the_exit_after_it_are_both_reported(lane_map):
    in_ring = ring_drive_to_exit_s(lane_map, [INNER_M] * LONG_FRAMES + [OUTER_M] * 15)
    changes = find_tracked_lane_changes(lane_map, VEHICLE, in_ring + exit_drive(lane_map, len(in_ring)))
    assert [(change.kind, change.frame) for change in changes] == [(LANE_CHANGE, LONG_FRAMES), (RING_EXIT, len(in_ring))]


def test_the_history_still_holds_the_window_when_a_change_is_known_late():
    history = BlinkerHistory()
    change_frame = 100
    for frame in range(change_frame + HISTORY_FRAMES - WINDOW_FRAMES):
        history.add(VEHICLE, frame, "south", 9000, frame == change_frame - WINDOW_FRAMES)
    (view,) = history.before(VEHICLE, change_frame)
    assert len(view) == WINDOW_FRAMES
    assert judge_lane_change([view]) == SIGNALLED


def test_a_lamp_lit_only_after_the_change_does_not_count():
    history = BlinkerHistory()
    for frame in range(130):
        history.add(VEHICLE, frame, "south", 9000, frame >= 100)
    assert judge_lane_change(history.before(VEHICLE, 100)) == NOT_SIGNALLED


def test_a_forgotten_vehicle_has_no_lamps_left():
    history = BlinkerHistory()
    history.add(VEHICLE, 10, "north", 9000, True)
    history.forget(VEHICLE)
    assert judge_lane_change(history.before(VEHICLE, 11)) == CANNOT_TELL
