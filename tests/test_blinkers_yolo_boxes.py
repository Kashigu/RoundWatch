"""YOLO boxes for the blinker check: matching them to true cars, and the size limit in box area."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from roundwatch.blinkers.yolo_boxes import YoloBox, iou, match_boxes

# Constants
TOOL = Path(__file__).parents[1] / "tools" / "blinkers" / "yolo_crop_test.py"


def car(sumo_id: str, box) -> dict:
    return {"sumo_id": sumo_id, "south": {"vis_box": box} if box else None}


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_each_box_goes_to_the_car_it_overlaps_most():
    boxes = [YoloBox((2, 0, 102, 50), 0.9, 1), YoloBox((60, 0, 160, 50), 0.8, 2)]
    vehicles = [car("a", [0, 0, 100, 50]), car("b", [58, 0, 158, 50]), car("unseen", None)]
    assert {sumo_id: box.track_id for sumo_id, box in match_boxes(boxes, vehicles, "south").items()} == {"a": 1, "b": 2}


def test_a_box_is_used_once_and_a_poor_overlap_is_no_match():
    boxes = [YoloBox((0, 0, 100, 50), 0.9, 1)]
    vehicles = [car("a", [0, 0, 100, 50]), car("behind", [10, 0, 110, 50])]
    assert list(match_boxes(boxes, vehicles, "south")) == ["a"]
    assert match_boxes(boxes, [car("a", [90, 0, 190, 50])], "south") == {}


def test_the_area_limit_separates_large_and_small_cars():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("yolo_crop_test", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.best_area_limit([100, 7000, 9000, 20000], [200, 10000, 12000, 30000], 8000) == (12000, 1.0)
    limit, agreement = tool.best_area_limit([7000, 9000, 7500, 9500], [10000, 11000, 12000, 13000], 8000)
    assert (limit, agreement) in ((11000, 0.75), (13000, 0.75))
