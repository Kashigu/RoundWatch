"""Tests for the co-simulation map registry and the 2-lane roundabout assets."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from roundwatch.compliance.geometry import RoundaboutGeometry
from roundwatch.perception.tracker import pixel_to_road_ray
from roundwatch.simulation.maps import MAPS, get_map, homography_from_pose


def test_unknown_map_raises():
    with pytest.raises(ValueError, match="available"):
        get_map("nope")


@pytest.mark.parametrize("name", sorted(MAPS))
def test_map_assets_exist(name):
    spec = MAPS[name]
    assert Path(spec.sumo_cfg).exists()
    if spec.xodr:
        assert Path(spec.xodr).exists()


def test_pose_homography_matches_ray_projection():
    cam = get_map("roundabout_2lane").cam_south
    hom = homography_from_pose(cam)
    for u, v in [(640, 500), (300, 650), (1000, 460)]:
        exp = pixel_to_road_ray(u, v, cam.position, cam.rotation)
        got = hom.pixel_to_road(u, v)
        assert abs(got[0] - exp[0]) < 0.1 and abs(got[1] - exp[1]) < 0.1


@pytest.mark.parametrize("name", ["roundabout_2lane", "roundabout_oval"])
def test_generated_roundabout_lane_rules_in_network(name):
    """Entry right lane -> outer ring lane, left -> inner; exits only from the outer lane."""
    net = ET.parse(get_map(name).sumo_net).getroot()
    conns = {(c.get("from"), c.get("fromLane"), c.get("to"), c.get("toLane"))
             for c in net.iter("connection") if not c.get("from").startswith(":")}
    assert ("in_E", "0", "ring_EN", "0") in conns
    assert ("in_E", "1", "ring_EN", "1") in conns
    exits_from = {fl for (f, fl, t, _tl) in conns if f.startswith("ring_") and t.startswith("out_")}
    assert exits_from == {"0"}


def test_roundabout_2lane_ring_matches_geometry_bands():
    """Ring lane centrelines fall in the inner (14-18 m) / outer (18-22 m) bands of the rules."""
    net = ET.parse(get_map("roundabout_2lane").sumo_cfg.replace(".sumocfg", ".net.xml")).getroot()
    geom = RoundaboutGeometry(**get_map("roundabout_2lane").geometry)
    for lane in net.iter("lane"):
        lid = lane.get("id")
        if not lid.startswith("ring_"):
            continue
        x, y = map(float, lane.get("shape").split()[len(lane.get("shape").split()) // 2].split(","))
        zone = geom.classify_zone(x, -y)  # CARLA frame
        assert zone == ("outer_ring" if lid.endswith("_0") else "inner_ring"), (lid, zone)


def test_scenery_markings_follow_lane_borders():
    """Road markings are offset from SUMO lane centrelines by exactly half a lane width."""
    import math

    sumolib = pytest.importorskip("sumolib")
    from roundwatch.simulation.scenery import DASH, _offset_polyline, _sample, marking_polylines

    net = sumolib.net.readNet(get_map("roundabout_2lane").sumo_cfg.replace(".sumocfg", ".net.xml"))
    lines = marking_polylines(net, (14.0, 18.0, 22.0))
    radii = {round(math.hypot(*poly[0])) for poly, _ in lines[:2]}
    assert radii == {14, 18}                       # island edge + ring lane divider
    assert lines[1][1] == DASH                     # divider is dashed
    # right border of a straight lane heading +x lies 1.75 m to its right (-y in SUMO)
    assert _offset_polyline([(0.0, 0.0), (10.0, 0.0)], 1.75)[0] == pytest.approx((0.0, -1.75))
    pts = list(_sample([(0.0, 0.0), (12.0, 0.0)], 1.0, dash=(3.0, 3.0)))
    assert len(pts) == 6 and all(p[0] < 3.0 or 6.0 <= p[0] < 9.0 for p, _ in pts)


def test_scenery_ring_outline_follows_the_oval():
    """The oval's island edge is drawn around its own centre, 3.5 m inside the ellipse centreline."""
    import math

    from roundwatch.simulation.scenery import RingOutline

    ring = RingOutline(**get_map("roundabout_oval").extra["ring"])
    edge = ring.curve(-ring.lane_w, n=720)
    radii = [math.hypot(x - 150.0, y + 90.0) for x, y in edge]
    assert min(radii) == pytest.approx(17.0 - 3.5, abs=0.1)
    assert max(radii) == pytest.approx(21.5 - 3.5, abs=0.1)
    circle = RingOutline.from_radii((14.0, 18.0, 22.0)).curve(-4.0)
    assert all(math.hypot(*p) == pytest.approx(14.0, abs=0.01) for p in circle)


def test_builder_designs_match_the_registry():
    """The oval map's MapSpec numbers come from the builder's design."""
    import sys

    sys.path.insert(0, "tools")
    from build_roundabout_2lane import DESIGNS

    d, spec = DESIGNS["roundabout_oval"], get_map("roundabout_oval")
    ring = spec.extra["ring"]
    assert (ring["centre"], ring["semi_axes"], ring["rotation_deg"], ring["lane_w"]) == \
        (d.centre, d.semi_axes, d.rotation_deg, d.ring_lane_w)
    assert spec.geometry["center"] == (d.centre[0], -d.centre[1])
    assert [leg.name for leg in spec.legs] == [name for name, _ in d.legs]
    assert spec.geometry["leg_angles"] == [(-ang) % 360.0 for _, ang in d.legs]
