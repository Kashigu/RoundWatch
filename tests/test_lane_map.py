"""Tests for the lane map built from the SUMO networks (needs SUMO_HOME for sumolib, not a running SUMO)."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import Point

from roundwatch.compliance.lane_map import load_lane_map


def polar(lane_map, r: float, deg: float):
    cx, cy = lane_map.centre
    return cx + r * math.cos(math.radians(deg)), cy + r * math.sin(math.radians(deg))


@pytest.fixture(scope="module")
def two_lane():
    return load_lane_map("roundabout_2lane")


@pytest.fixture(scope="module")
def town03():
    return load_lane_map("town03")


def test_roundabout_2lane_structure(two_lane):
    assert two_lane.centre == pytest.approx((0.0, 0.0), abs=0.05)
    assert two_lane.island_radius == pytest.approx(14.0, abs=0.3)
    assert two_lane.ring_lane_count == 2
    assert [leg.name for leg in two_lane.legs] == ["E", "N", "W", "S"]
    # CARLA mirrors SUMO's y axis: SUMO's north leg points to -y (270 deg) in CARLA.
    for leg, expected in zip(two_lane.legs, (0.0, 270.0, 180.0, 90.0)):
        assert abs((leg.angle_deg - expected + 180.0) % 360.0 - 180.0) < 10.0


def test_town03_structure(town03):
    # Four roads in the direction of travel; road 61 (west, 180 deg) is entry-only.
    assert [leg.name for leg in town03.legs] == ["R28", "R61", "R30", "R8"]
    assert [leg.name for leg in town03.exits] == ["R28", "R30", "R8"]
    r61 = town03.leg_by_name("R61")
    assert r61.is_entry and not r61.is_exit
    assert abs((r61.angle_deg - 180.0 + 180.0) % 360.0 - 180.0) < 15.0
    assert town03.ring_lane_count == 2
    assert math.hypot(*town03.centre) < 1.0
    assert 16.0 < town03.island_radius < 19.0


def test_town03_road_61_is_an_entry(town03):
    lanes = [ln for ln in town03.lanes if ln.leg == "R61"]
    assert lanes and all(ln.zone == "entry" for ln in lanes)
    # Its outbound lane is not part of the roundabout: nothing in the ring leads to it.
    assert not any(ln.lane_id.startswith("-61_") for ln in town03.lanes)


def test_exit_numbers_count_exits_only(two_lane, town03):
    assert [two_lane.exit_number("E", leg) for leg in ("N", "W", "S", "E")] == [1, 2, 3, 4]
    # From R28 a car passes road 61 first: R30 is still its 1st exit.
    assert [town03.exit_number("R28", leg) for leg in ("R30", "R8", "R28")] == [1, 2, 3]
    assert [town03.exit_number("R61", leg) for leg in ("R30", "R8", "R28")] == [1, 2, 3]
    assert [town03.exit_number("R30", leg) for leg in ("R8", "R28", "R30")] == [1, 2, 3]
    with pytest.raises(ValueError):
        town03.exit_number("R28", "R61")


def test_roundabout_oval_follows_the_ellipse():
    # Centre CARLA (150, 90); ring centreline 21.5 m along SUMO 55 deg (CARLA -55), 17 m across.
    oval = load_lane_map("roundabout_oval")
    assert oval.centre == pytest.approx((150.0, 90.0), abs=0.5)
    assert [leg.name for leg in oval.exits] == ["E", "N", "W", "S"]

    def at(r, carla_deg):
        return oval.locate(150.0 + r * math.cos(math.radians(carla_deg)), 90.0 + r * math.sin(math.radians(carla_deg)))

    long_axis, short_axis = -55.0, -145.0
    assert at(15.0, long_axis).zone == "island"          # inside the long end of the island
    assert (at(19.5, long_axis).zone, at(19.5, long_axis).lane_from_inside) == ("ring", 0)
    assert (at(23.5, long_axis).zone, at(23.5, long_axis).lane_from_inside) == ("ring", 1)
    assert (at(15.0, short_axis).zone, at(15.0, short_axis).lane_from_inside) == ("ring", 0)
    assert (at(19.5, short_axis).zone, at(19.5, short_axis).lane_from_inside) == ("ring", 1)
    assert at(23.5, short_axis).zone == "outside"
    # The same radius is the inner lane on one axis and the outer lane on the other: no circle can do this.


def test_lane_map_and_scenario_adapters_share_the_map_registry():
    from roundwatch.bench.lane_compliance.sumo_maps import get_adapter
    from roundwatch.simulation.maps import get_map

    for name in ("town03", "roundabout_2lane", "roundabout_oval"):
        spec, adapter = get_map(name), get_adapter(name)
        assert adapter.ring_edges == spec.ring_edges
        # Scenarios use the roads that are both entry and exit, in the same order.
        assert [leg.name for leg in adapter.legs] == [leg.name for leg in spec.legs if leg.is_entry and leg.is_exit]


def test_ring_lanes_by_radius(two_lane):
    # 45 deg is between two legs: only ring lanes there (inner 14-18 m, outer 18-22 m)
    inner = two_lane.locate(*polar(two_lane, 16.0, 45.0))
    outer = two_lane.locate(*polar(two_lane, 20.0, 45.0))
    assert (inner.zone, inner.lane_from_inside, inner.lanes_here) == ("ring", 0, 2)
    assert (outer.zone, outer.lane_from_inside, outer.lanes_here) == ("ring", 1, 2)
    assert two_lane.locate(*polar(two_lane, 8.0, 45.0)).zone == "island"
    assert two_lane.locate(*polar(two_lane, 60.0, 45.0)).zone == "outside"


def test_lateral_offset_and_line_distance(two_lane):
    # Outer lane centre is at 20 m: + is the outer side, the lane line to the inner lane is at 18 m
    towards_line = two_lane.locate(*polar(two_lane, 18.5, 45.0))
    towards_kerb = two_lane.locate(*polar(two_lane, 21.0, 45.0))
    assert towards_line.lateral_offset < 0 < towards_kerb.lateral_offset
    assert towards_line.dist_to_line_m == pytest.approx(0.5, abs=0.15)
    assert towards_kerb.dist_to_line_m == pytest.approx(3.0, abs=0.15)


def test_every_lane_locates_to_itself_on_its_centreline(two_lane, town03):
    for lane_map in (two_lane, town03):
        for lane in lane_map.lanes:
            if lane.is_connection or lane.centreline.length < 2.0:
                continue
            mid = lane.centreline.interpolate(0.5, normalized=True)
            pos = lane_map.locate(mid.x, mid.y)
            assert (pos.zone, pos.lane_from_inside) == (lane.zone, lane.lane_from_inside), lane.lane_id


def test_town03_junction_lane_takes_its_ring_lane_not_its_sumo_index(town03):
    # :1082_7_0 runs along the inner ring (r ~ 20 m) but SUMO numbers it 0, like an outer lane.
    lane = next(ln for ln in town03.lanes if ln.lane_id == ":1082_7_0")
    assert lane.zone == "ring"
    assert lane.lane_from_inside == 0
    radii = [Point(town03.centre).distance(Point(p)) for p in lane.centreline.coords]
    assert max(radii) < 21.6  # inner ring lane centre ~20 m, outer ~23.4 m


def test_entry_lane_lines_are_solid_on_roundabout_2lane(two_lane):
    by_edge = {line.edge_id: line for line in two_lane.lines}
    for leg in two_lane.legs:
        assert leg.is_entry and leg.is_exit
        assert by_edge[leg.entry_edge].solid
    assert not any(line.solid for line in two_lane.lines if line.edge_id.startswith("ring_"))
