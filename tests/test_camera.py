"""Tests for the pinhole projection road -> pixel (roundwatch/perception/camera.py)."""

from __future__ import annotations

import pytest
from shapely.geometry import LineString, Point

from roundwatch.perception.camera import PinholeCamera
from roundwatch.perception.tracker import pixel_to_road_ray
from roundwatch.simulation.maps import MAPS


POSES = [(name, which, getattr(spec, which)) for name, spec in MAPS.items() for which in ("cam_south", "cam_north")]


@pytest.mark.parametrize("name, which, pose", POSES, ids=[f"{n}-{w}" for n, w, _ in POSES])
@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_projection_inverts_the_ray_cast(name, which, pose, size):
    cam = PinholeCamera.from_pose(pose, *size)
    w, h = size
    for u, v in [(0.5 * w, 0.6 * h), (0.1 * w, 0.95 * h), (0.9 * w, 0.7 * h), (0.3 * w, 0.5 * h)]:
        road = pixel_to_road_ray(u, v, pose.position, pose.rotation, w=w, h=h)
        assert road is not None
        (pu, pv), = cam.project([road])[0]
        assert (pu, pv) == pytest.approx((u, v), abs=1e-6)


def test_points_behind_the_camera_are_clipped():
    pose = MAPS["roundabout_2lane"].cam_south  # (0, -30, 11.5), looking towards +y
    cam = PinholeCamera.from_pose(pose)
    assert cam.project_point(0.0, 0.0) is not None          # the roundabout centre is in view
    assert cam.project_point(0.0, -60.0) is None            # 30 m behind the pole
    _, depth = cam.project([(0.0, -60.0)])
    assert depth[0] < 0
    # The view half-plane keeps what is in front (depth >= 1 m) and nothing behind
    view = cam.in_front(min_depth=1.0)
    assert view.contains(Point(0.0, 0.0)) and not view.contains(Point(0.0, -60.0))
    road = LineString([(0.0, -80.0), (0.0, 20.0)])
    clipped = cam.clip_to_view(road)
    _, depths = cam.project(list(clipped.coords))
    assert depths.min() == pytest.approx(1.0, abs=1e-6)
