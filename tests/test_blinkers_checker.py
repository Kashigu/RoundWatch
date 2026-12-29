"""The whole blinker check on a synthetic drive, with a stand-in for the CNN that calls bright crops lit."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from roundwatch.blinkers import checker  # noqa: E402
from roundwatch.blinkers.checker import BlinkerChecker  # noqa: E402
from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED, judge_lane_change  # noqa: E402
from roundwatch.compliance.lane_map import load_lane_map  # noqa: E402
from roundwatch.visualization.blinker_overlay import SHOW_FRAMES, BlinkerOverlay  # noqa: E402

# Constants
CHANGE_FRAME, FRAMES = 30, 50
LARGE_BOX, SMALL_BOX = (100, 100, 260, 200), (100, 100, 150, 140)
DARK, BRIGHT = 20, 250


class BrightIsLit(torch.nn.Module):
    def forward(self, images):
        return (images[:, 0, 192, 192] > 200).float() * 20 - 10


@pytest.fixture(scope="module")
def lane_map():
    return load_lane_map("roundabout_2lane")


def drive(lane_map, lit_frames, box=LARGE_BOX):
    """Verdicts for a car that moves to the outer ring lane at CHANGE_FRAME, seen by the south camera."""
    blinker_checker = BlinkerChecker(lane_map, BrightIsLit(), 0.5, torch.device("cpu"))
    verdicts = []
    for frame in range(FRAMES):
        angle_deg = 136.0 - frame * 0.4
        lane = 0 if frame < CHANGE_FRAME else 1
        radius_m, angle = lane_map.ring_lane_radius(lane, angle_deg), math.radians(angle_deg)
        road = (lane_map.centre[0] + radius_m * math.cos(angle), lane_map.centre[1] + radius_m * math.sin(angle))
        image = np.full((300, 400, 3), BRIGHT if frame in lit_frames else DARK, np.uint8)
        verdicts += blinker_checker.update(frame, {"south": image, "north": image},
                                   [{"id": 1, "road": road, "active_s": box, "active_n": None}])
    return verdicts


def test_a_lamp_lit_before_the_change_is_signalled(lane_map):
    (verdict,) = drive(lane_map, range(15, 25))
    assert (verdict.change.frame, verdict.answer) == (CHANGE_FRAME, SIGNALLED)


def test_a_lamp_lit_only_after_the_change_or_long_before_is_not(lane_map):
    lit = [*range(0, CHANGE_FRAME - 20), *range(CHANGE_FRAME, FRAMES)]
    assert [verdict.answer for verdict in drive(lane_map, lit)] == [NOT_SIGNALLED]


def test_a_car_too_small_to_judge_is_no_infraction(lane_map):
    assert [verdict.answer for verdict in drive(lane_map, [], SMALL_BOX)] == [CANNOT_TELL]


def test_too_few_lit_frames_are_no_infraction_either():
    dark, lit = (20000, False), (20000, True)
    assert judge_lane_change([[dark] * 19 + [lit]], min_lit_frames=2) == CANNOT_TELL
    assert judge_lane_change([[dark] * 19 + [lit], [lit]], min_lit_frames=2) == SIGNALLED  # one in each camera
    assert judge_lane_change([[dark] * 20], min_lit_frames=2) == NOT_SIGNALLED


def test_verdicts_are_exported_and_drawn_on_their_car_for_a_while(lane_map):
    (verdict,) = drive(lane_map, range(15, 25))
    record = verdict.as_dict(fps=20.0)
    assert (record["vehicle_id"], record["frame"], record["time_s"], record["blinker"]) == (1, 30, 1.5, SIGNALLED)
    assert (record["lit_frames"], record["frames_seen"]) == (10, [20])

    overlay = BlinkerOverlay()
    overlay.add([verdict])
    car, other = ({"id": vehicle_id, "active_s": LARGE_BOX, "active_n": None} for vehicle_id in (1, 2))
    judged = verdict.change.confirmed_frame
    for frame, vehicles, key, drawn in ((judged, [car], "active_s", True), (judged, [car], "active_n", False),
                                        (judged, [other], "active_s", False),
                                        (judged + SHOW_FRAMES, [car], "active_s", False)):
        image = np.zeros((300, 400, 3), np.uint8)
        overlay.draw(image, frame, vehicles, key)
        assert image.any() == drawn


def test_missing_weights_switch_the_check_off_unless_they_were_asked_for(monkeypatch, tmp_path):
    monkeypatch.setattr(checker, "DEFAULT_WEIGHTS", tmp_path / "none.pt")
    assert checker.load_checker("roundabout_2lane") is None
    with pytest.raises(FileNotFoundError):
        checker.load_checker("roundabout_2lane", tmp_path / "other.pt")
