"""Unit tests for the AR overlay, the lane map views, the viewer and the pipeline run report."""

import json

import numpy as np
import pytest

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


def test_run_report_scores_tracking_in_road_coordinates():
    from roundwatch.bench.pipeline_report import road_mot

    roi = ((0.0, 0.0), 30.0)
    gt = {0: {"a": (0.0, 10.0), "b": (10.0, 0.0), "far": (100.0, 0.0)},
          1: {"a": (0.0, 11.0), "b": (11.0, 0.0)},
          2: {"a": (0.0, 12.0), "b": (12.0, 0.0)}}
    trk = {0: {1: (0.5, 10.0), 2: (10.0, 0.5)},
           1: {1: (0.5, 11.0), 3: (11.0, 0.5)},           # b changes track: one ID switch
           2: {1: (0.5, 12.0), 9: (-20.0, 0.0)}}          # b missed, a ghost at (-20, 0)
    m = road_mot(gt, trk, range(3), roi)
    assert (m["true_positions"], m["matches"], m["misses"], m["false_positives"], m["id_switches"]) == (6, 5, 1, 1, 1)
    assert m["mota"] == round(1 - 3 / 6, 4)
    assert m["mean_position_error_m"] == 0.5 and m["vehicles_tracked"] == 2
    assert road_mot({}, trk, range(3), roi)["status"] != "measured"


def test_run_report_without_ground_truth_has_no_tracking_number(tmp_path):
    from roundwatch.bench.pipeline_report import run_benchmark_report

    (tmp_path / "tracks.json").write_text(json.dumps({"1": {"trajectory_road": [[0, 10, 0.0]]}}), encoding="utf-8")
    (tmp_path / "compliance.json").write_text(json.dumps({"1": {"label": "COMPLIANT_EXIT_1"}}), encoding="utf-8")
    rep = run_benchmark_report(tmp_path / "tracks.json", tmp_path / "compliance.json", tmp_path / "report.json",
                               "town03", ((0.0, 0.0), 30.0), frames_processed=1)
    assert rep["tracking"] == {"status": "no ground truth"}
    assert rep["verdicts"] == {"COMPLIANT_EXIT_1": 1} and rep["vehicles"] == 1
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert "elevation_ablation" not in saved and "compliance_benchmark" not in saved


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


def test_ar_overlay_draws_driven_path_for_incomplete_and_live_tracks(two_lane_south):
    lane_map, engine = two_lane_south
    rules = LaneRuleEngine(lane_map)
    frame = np.zeros((720, 1280, 3), np.uint8)
    partial_traj = rules.legal_path("E", "W")[30:55]

    # Incomplete track (exit_number=None) draws the driven path in BLUE while still in progress
    incomplete = {"is_compliant": True, "label": "TRANSIT_INCOMPLETE", "features": {"entry_leg": "E"}}
    out = engine.draw_corridors(frame.copy(), incomplete, partial_traj)
    assert out[..., 0].max() > out[..., 1].max() and out[..., 2].max() == 0

    # Live track before verdict exists (n_pts < 5): render_overlay draws BLUE corridor immediately
    live_out = engine.render_overlay(
        frame.copy(),
        [{"track_id": 7, "bbox": [100, 100, 160, 150]}],
        compliance_results={},
        selected_track_id=7,
        selected_trajectory=partial_traj[:3],
    )
    assert ((live_out[..., 0] > live_out[..., 1]) & (live_out[..., 0] > live_out[..., 2])).any()

    # Completed & compliant track switches to GREEN
    done_ok = {"is_compliant": True, "label": "COMPLIANT_EXIT_2PLUS",
               "features": {"entry_leg": "E", "exit_leg": "W", "exit_number": 2}}
    done_out = engine.draw_corridors(frame.copy(), done_ok, partial_traj)
    assert done_out[..., 1].max() > done_out[..., 0].max() and done_out[..., 2].max() < done_out[..., 1].max()


def test_corridor_polygons_handles_jitter_and_full_loop_holes(two_lane_south):
    _, engine = two_lane_south
    # Stationary jitter + NaN must not crash and must return empty when car hasn't moved
    assert engine.corridor_polygons([(10.0, 10.0), (10.01, 10.01), (float("nan"), 0.0)]) == []

    # Full 360-degree ring loop around (0, 0) creates an interior hole; the island centre must stay black
    cx, cy = engine.lane_map.centre
    r = 18.0
    loop = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0.0, 2.0 * np.pi, 73)]
    frame = np.zeros((720, 1280, 3), np.uint8)
    out = engine.draw_corridors(frame, {"is_compliant": True, "features": {}}, loop)
    centre_uv, _ = engine.camera.project([(cx, cy)])
    cu, cv = int(round(centre_uv[0, 0])), int(round(centre_uv[0, 1]))
    assert out[..., 0].max() > 0
    assert out[cv, cu].sum() == 0  # central island is NOT filled


def lane_change(answer, time_s=21.2, kind="lane change"):
    return {"vehicle_id": 3, "blinker": answer, "kind": kind, "direction": "right", "time_s": time_s}


def test_vehicle_card_says_which_move_was_not_signalled():
    from roundwatch.visualization.vehicle_card import blinker_line

    text, _ = blinker_line([lane_change("not signalled"), lane_change("not signalled", 30.0, "ring exit")])
    assert "lane change right at 21.2 s, leaving the ring at 30.0 s" in text


@pytest.mark.parametrize("answers, starts, infraction", [
    (None, "Blinker: not checked", False),
    ([], "Blinker: no lane change or exit seen", False),
    (["signalled"], "Blinker: OK", False),
    (["can't tell"], "Blinker: can't tell for 1 of 1", False),
    (["signalled", "can't tell"], "Blinker: can't tell for 1 of 2", False),
    (["signalled", "not signalled"], "BLINKER INFRACTION", True),
])
def test_vehicle_card_calls_only_a_missing_signal_an_infraction(answers, starts, infraction):
    from roundwatch.visualization.vehicle_card import INFRACTION_COLOUR, blinker_line, draw_vehicle_card

    changes = None if answers is None else [lane_change(answer) for answer in answers]
    text, colour = blinker_line(changes)
    assert text.startswith(starts) and (colour == INFRACTION_COLOUR) == infraction
    image = np.zeros((1080, 3840, 3), np.uint8)
    draw_vehicle_card(image, 3, "car", {"label": "COMPLIANT_EXIT_1", "is_compliant": True, "features": {}}, changes)
    assert image[:300, 1920:].any() and not image[300:].any()
    assert (image == INFRACTION_COLOUR).all(axis=2).any() == infraction


def test_viewer_reads_each_cars_lane_changes(tmp_path):
    from roundwatch.visualization.viewer import load_lane_changes

    path = tmp_path / "blinker_results.json"
    assert load_lane_changes(path) is None  # a run without the blinker check
    path.write_text(json.dumps([lane_change("signalled"), lane_change("not signalled", 30.0)]), encoding="utf-8")
    assert [change["time_s"] for change in load_lane_changes(path)[3]] == [21.2, 30.0]
