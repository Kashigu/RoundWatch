"""Unit tests for the AR overlay, the lane map views and the tracking benchmark."""

import numpy as np
import pytest

from roundwatch.bench.pipeline_report import TrackingBenchmark
from roundwatch.compliance.lane_map import load_lane_map
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import get_map
from roundwatch.visualization.ar_overlay import AROverlayEngine
from roundwatch.visualization.lane_map_view import draw_lane_map, lane_agreement, plot_top_down


@pytest.fixture(scope="module")
def two_lane_south():
    lane_map = load_lane_map("roundabout_2lane")
    return lane_map, AROverlayEngine(lane_map, PinholeCamera.from_pose(get_map("roundabout_2lane").cam_south))


def test_ar_corridors_follow_the_lane_map(two_lane_south):
    lane_map, engine = two_lane_south
    path = engine.legal_corridor_road("E", "W")
    assert len(path) > 20
    polys = engine.corridor_polygons(path)
    assert polys and all(p.ndim == 2 and p.shape[1] == 2 for p in polys)
    # The corridor is on the road in front of the camera: some of it lands inside the image
    inside = np.concatenate(polys)
    assert ((inside[:, 0] >= 0) & (inside[:, 0] < 1280) & (inside[:, 1] >= 0) & (inside[:, 1] < 720)).any()


def test_ar_overlay_draws_green_and_red_corridors(two_lane_south):
    lane_map, engine = two_lane_south
    rules = LaneRuleEngine(lane_map)
    frame = np.zeros((720, 1280, 3), np.uint8)
    # Outer lane all the way to the 2nd exit: misuse -> legal corridor (green) and driven path (red)
    driven = rules.legal_path("E", "N")  # any road path will do for the red corridor
    result = {"is_compliant": False, "features": {"entry_leg": "E", "exit_leg": "W", "exit_number": 2}}
    out = engine.draw_corridors(frame.copy(), result, driven)
    assert out[..., 1].max() > 0 and out[..., 2].max() > 0  # green and red channels touched
    compliant = engine.draw_corridors(frame.copy(), {**result, "is_compliant": True})
    assert compliant[..., 2].max() < out[..., 2].max()       # no red corridor for a compliant car
    assert not engine.draw_corridors(frame.copy(), {"is_compliant": True, "features": {}}).any()


def test_render_overlay_with_the_lane_map_layer(two_lane_south):
    lane_map, engine = two_lane_south
    frame = np.zeros((720, 1280, 3), np.uint8)
    engine.show_lane_map = True
    try:
        out = engine.render_overlay(frame, [{"track_id": 1, "bbox": [10, 10, 50, 50]}], {}, selected_track_id=None)
    finally:
        engine.show_lane_map = False
    assert out.shape == frame.shape and out.any()
    assert draw_lane_map(frame, lane_map, engine.camera).any()


def test_lane_agreement_and_top_down_plot(tmp_path):
    lane_map = load_lane_map("roundabout_2lane")
    outer = next(ln for ln in lane_map.lanes if ln.zone == "ring" and ln.lane_from_inside == 1 and not ln.is_connection)
    mid = outer.centreline.interpolate(0.5, normalized=True)
    frames = [{"vehicles": [
        {"x": mid.x, "y": mid.y, "sumo_edge": outer.lane_id.rsplit("_", 1)[0], "sumo_lane": int(outer.lane_id.rsplit("_", 1)[1])},
        {"x": 0.0, "y": 0.0, "sumo_edge": outer.lane_id.rsplit("_", 1)[0], "sumo_lane": int(outer.lane_id.rsplit("_", 1)[1])},
        {"x": 500.0, "y": 500.0, "sumo_edge": "elsewhere", "sumo_lane": 0},
    ]}]
    res = lane_agreement(lane_map, frames)
    assert res["stats"]["ring_positions"] == 2 and res["stats"]["ring_lane_agreement"] == 0.5
    assert res["wrong"] == [(0.0, 0.0)] and len(res["points"]) == 3
    png = plot_top_down(lane_map, tmp_path / "top.png", res["points"], res["wrong"])
    assert png.exists() and png.stat().st_size > 10_000


def test_tracking_benchmark_mota_calculation():
    """Verify CLEAR MOT metrics calculation with known ground-truth and predictions."""
    evaluator = TrackingBenchmark()

    # Exact matches -> MOTA = 1.0
    gt = [
        {"frame_idx": 0, "vehicle_id": 1, "bbox": [100, 100, 150, 150]},
        {"frame_idx": 1, "vehicle_id": 1, "bbox": [102, 102, 152, 152]},
    ]
    tracks = {
        1: {
            "first_frame": 0,
            "history_pixels": [(125, 150), (127, 152)],
        }
    }

    metrics = evaluator.evaluate(gt, tracks, total_frames=2)
    assert metrics["mota"] >= 0.90
    assert metrics["id_switches"] == 0


def test_viewer_click_finds_the_vehicle_under_the_cursor():
    from roundwatch.visualization.viewer import vehicle_at

    tracks = {
        1: {"first_frame": 10, "last_frame": 12, "history_bboxes": [[0, 0, 0, 0], [100, 100, 200, 160], [110, 100, 210, 160]]},
        2: {"first_frame": 11, "last_frame": 11, "history_bboxes": [[1500, 300, 1600, 360]]},
    }
    assert vehicle_at(tracks, 11, 150, 130) == 1
    assert vehicle_at(tracks, 11, 1550, 330) == 2          # north pane: video pixels, no rescaling
    assert vehicle_at(tracks, 11, 220, 170) == 1           # within the 25 px margin
    assert vehicle_at(tracks, 11, 800, 500) is None
    assert vehicle_at(tracks, 10, 0, 0) is None            # placeholder box before the track was seen
    assert vehicle_at(tracks, 13, 150, 130) is None        # track over
