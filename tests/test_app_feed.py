"""Live feed for the Android app: final verdicts only, an image per infraction, served over HTTP."""

from __future__ import annotations

import json
import urllib.request

import numpy as np

from roundwatch.app_feed import LiveAppFeed, blinker_summary, describe_roundabout, is_final, vehicle_entry
from roundwatch.blinkers.rule import LANE_CHANGE, RING_EXIT
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import get_map
from roundwatch.visualization.snapshot import smooth_path

INFRACTION = {"is_compliant": False, "label": "INFRACTION_OUTER_MISUSE", "citation": "Art. 14.º-A",
              "confidence": 0.9, "reason": "", "features": {"entry_leg": "E", "exit_leg": "W", "exit_number": 2}}


def make_feed(port: int = 0) -> LiveAppFeed:
    spec = get_map("roundabout_2lane")
    cameras = {1: PinholeCamera.from_pose(spec.cam_south, 1280, 720, 90.0),
               2: PinholeCamera.from_pose(spec.cam_north, 1280, 720, 90.0)}
    return LiveAppFeed(LaneRuleEngine.for_map(spec.name), spec.name, cameras,
                       (spec.cam_south.position, spec.cam_north.position), fps=20, port=port)


def test_only_exits_make_a_verdict_final():
    assert is_final("COMPLIANT_EXIT_1") and is_final("INFRACTION_OUTER_MISUSE")
    assert not is_final("TRANSIT_INCOMPLETE") and not is_final("INSUFFICIENT_DATA")


def test_vehicle_entry_keeps_the_last_position():
    trajectory = [(float(i), 0.0, i * 0.05) for i in range(12)]
    _, track = vehicle_entry(3, INFRACTION, "car", trajectory, 20)
    assert [p[0] for p in track["trajectory_road"]] == [0, 5, 10, 11]
    assert (track["first_frame"], track["last_frame"]) == (0, 11)


def test_roundabout_description_has_the_map_and_both_cameras():
    feed = make_feed()
    data = describe_roundabout(feed.rules.lane_map, "roundabout_2lane", [(0, -30), (0, 30)])
    assert data["map"] == "roundabout_2lane" and len(data["cameras"]) == 2
    assert {leg["name"] for leg in data["legs"]} == {"E", "N", "W", "S"} and data["lanes"]


def test_infraction_is_published_once_with_an_image():
    feed = make_feed()
    frames = {1: np.zeros((720, 1280, 3), np.uint8), 2: np.zeros((720, 1280, 3), np.uint8)}
    on_ring = {"id": 7, "road": (0.0, -20.0), "active_s": (600, 300, 700, 380), "class_name": "car"}
    trajectory = [(0.0, -20.0, 0.0), (5.0, -19.0, 0.05)]
    results = {7: dict(INFRACTION, label="TRANSIT_INCOMPLETE")}
    feed.update(0, frames, [on_ring], results, {7: trajectory})
    assert feed.state.version == 0  # not final yet

    results[7] = INFRACTION
    feed.update(1, frames, [on_ring], results, {7: trajectory})
    feed.update(2, frames, [on_ring], results, {7: trajectory})
    assert feed.state.version == 1
    assert feed.state.snapshot("7")[:2] == b"\xff\xd8"  # a JPEG
    assert feed.state.infractions["7"]["legal_path"]


def move(vehicle_id: int, answer: str, time_s: float = 3.0, kind: str = LANE_CHANGE) -> dict:
    """What BlinkerVerdict.as_dict gives the feed (only the keys it reads)."""
    return {"vehicle_id": vehicle_id, "time_s": time_s, "kind": kind, "direction": "right", "blinker": answer}


def test_one_unsignalled_move_decides_the_blinker():
    assert blinker_summary([]) is None
    assert blinker_summary([move(1, "signalled")])["result"] == "signalled"
    summary = blinker_summary([move(1, "signalled"), move(1, "can't tell"),
                               move(1, "not signalled", 5.0, RING_EXIT)])
    assert summary["result"] == "not signalled" and len(summary["moves"]) == 3
    assert summary["moves"][2] == {"time_s": 5.0, "kind": RING_EXIT, "direction": "right", "blinker": "not signalled"}


def test_blinker_answer_goes_with_the_vehicle_and_updates_it_later():
    feed = make_feed()
    frames = {1: np.zeros((720, 1280, 3), np.uint8)}
    compliant = dict(INFRACTION, is_compliant=True, label="COMPLIANT_EXIT_2PLUS")
    feed.add_blinker(move(4, "signalled"))
    feed.update(0, frames, [], {4: compliant}, {4: [(0.0, -20.0, 0.0)]})
    assert feed.state.results["4"]["blinker"]["result"] == "signalled"

    version = feed.state.version
    feed.add_blinker(move(4, "not signalled", kind=RING_EXIT))  # confirmed after the car was sent
    assert feed.state.results["4"]["blinker"]["result"] == "not signalled"
    assert feed.state.version == version + 1
    feed.add_blinker(move(9, "not signalled"))  # not sent yet: kept for later
    assert "9" not in feed.state.results


def test_state_is_served_over_http():
    feed = make_feed(port=0)
    from roundwatch.app_feed import serve

    server = serve(feed.state, port=0, host="127.0.0.1")
    try:
        feed.state.add(1, {"label": "COMPLIANT_EXIT_1"}, {"track_id": 1})
        url = f"http://127.0.0.1:{server.server_address[1]}"
        state = json.loads(urllib.request.urlopen(url + "/api/state").read().decode("utf-8"))
        assert state["version"] == 1 and state["map"] == "roundabout_2lane"
        assert state["compliance_results"]["1"]["label"] == "COMPLIANT_EXIT_1"
        try:
            urllib.request.urlopen(url + "/api/snapshot/1.jpg")
            raise AssertionError("a compliant vehicle has no image")
        except urllib.error.HTTPError as error:
            assert error.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_live_video_frames_are_served_per_camera():
    feed = make_feed(port=0)
    from roundwatch.app_feed import serve

    feed.server = serve(feed.state, port=0, host="127.0.0.1")
    try:
        frames = {1: np.zeros((720, 1280, 3), np.uint8), 2: np.zeros((720, 1280, 3), np.uint8)}
        infractor = {"id": 7, "road": (0.0, -20.0), "active_n": (600, 300, 700, 380)}
        feed.stream(1, frames, [infractor], {7: INFRACTION}, {7: [(0.0, -20.0, 0.0)]})
        assert feed.state.frame("1") is None  # one frame in STREAM_EVERY
        feed.stream(2, frames, [infractor], {7: INFRACTION}, {7: [(0.0, -20.0, 0.0), (5.0, -19.0, 0.05)]})
        url = f"http://127.0.0.1:{feed.server.server_address[1]}/api/frame/2.jpg"
        answer = urllib.request.urlopen(url)
        assert answer.read()[:2] == b"\xff\xd8"
        assert json.loads(answer.headers["X-Boxes"]) == [[7, 300, 150, 350, 190]]  # at the video's half size
        assert answer.headers["X-Selected"] == ""

        base = f"http://127.0.0.1:{feed.server.server_address[1]}"
        urllib.request.urlopen(base + "/api/select?id=4").read()
        assert feed.state.selected == 4
        urllib.request.urlopen(base + "/api/select").read()
        assert feed.state.selected is None
        assert frames[1].max() == 0  # the live window's own frame is not drawn on
    finally:
        feed.close()


def test_drawn_path_loses_the_jitter_but_keeps_the_curve_and_its_ends():
    angles = np.linspace(0, np.pi, 160)  # half a turn of a 20 m ring, 8 s at 20 FPS
    true_path = 20 * np.column_stack([np.cos(angles), np.sin(angles)])
    tracked = true_path + np.random.default_rng(0).normal(0, 0.5, true_path.shape)
    drawn = smooth_path(tracked)
    assert np.allclose(drawn[[0, -1]], tracked[[0, -1]])
    off = np.linalg.norm(drawn - true_path, axis=1)[10:-10]
    assert off.max() < 0.6 and off.mean() < 0.3
    assert len(smooth_path([])) == 0 and len(smooth_path([(1.0, 2.0)])) == 1
