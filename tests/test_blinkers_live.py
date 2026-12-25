"""Blinkers in the live loop: lane changes on the ring judged with the 20-frame rule."""

from __future__ import annotations

import numpy as np
import pytest

from roundwatch.blinkers.live import HOLD_FRAMES, BlinkerWatcher, summarise
from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED
from roundwatch.compliance.lane_map import load_lane_map

LANE_MAP = load_lane_map("roundabout_2lane")
FRAMES = {1: np.zeros((720, 1280, 3), np.uint8)}
BIG_BOX = (100, 100, 300, 200)  # 20 000 px, over the size limit
INNER, OUTER = (0.0, -16.0), (0.0, -20.0)  # on the ring, north side


def drive(watcher: BlinkerWatcher, positions, box=BIG_BOX, start: int = 0) -> int:
    for step, road in enumerate(positions, start):
        watcher.update(step, FRAMES, [{"id": 1, "road": road, "active_s": box}])
    return start + len(positions)


def test_lanes_are_where_the_test_assumes():
    assert LANE_MAP.locate(*INNER).lane_from_inside == 0
    assert LANE_MAP.locate(*OUTER).lane_from_inside == 1


def test_lit_lamp_before_the_change_means_signalled():
    watcher = BlinkerWatcher(LANE_MAP, predict=lambda crops: [True] * len(crops))
    drive(watcher, [INNER] * 30 + [OUTER] * 10)
    assert watcher.result(1) == {"result": SIGNALLED, "lane_changes": 1}


def test_no_lit_frame_means_not_signalled():
    watcher = BlinkerWatcher(LANE_MAP, predict=lambda crops: [False] * len(crops))
    drive(watcher, [INNER] * 30 + [OUTER] * 10)
    assert watcher.result(1)["result"] == NOT_SIGNALLED


def test_small_car_cannot_be_told():
    watcher = BlinkerWatcher(LANE_MAP, predict=lambda crops: [False] * len(crops))
    drive(watcher, [INNER] * 30 + [OUTER] * 10, box=(100, 100, 150, 130))
    assert watcher.result(1)["result"] == CANNOT_TELL


def test_short_jitter_is_not_a_lane_change():
    watcher = BlinkerWatcher(LANE_MAP, predict=lambda crops: [False] * len(crops))
    drive(watcher, [INNER] * 30 + [OUTER] * (HOLD_FRAMES - 1) + [INNER] * 10)
    assert watcher.result(1) is None


def test_one_unsignalled_change_decides_the_car():
    assert summarise([SIGNALLED, NOT_SIGNALLED]) == NOT_SIGNALLED
    assert summarise([SIGNALLED, CANNOT_TELL]) == CANNOT_TELL
    assert summarise([]) is None


def test_the_trained_cnn_loads_and_answers():
    pytest.importorskip("torch")
    from roundwatch.blinkers.live import DEFAULT_LIVE_WEIGHTS, cnn_predictor

    if not DEFAULT_LIVE_WEIGHTS.exists():
        pytest.skip("blinker weights not in models/")
    grey_car = np.full((80, 160, 3), 90, np.uint8)
    assert cnn_predictor()([grey_car, grey_car]) == [False, False]
