"""Blinker dataset builder (roundwatch/blinkers): labels, lane change windows, adding recordings."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from roundwatch.blinkers import dataset
from roundwatch.blinkers.crops import cut_crop, with_margin
from roundwatch.blinkers.lane_changes import LaneChange, find_lane_changes

# Constants
WIDTH, HEIGHT, FRAMES, CHANGE_FRAME = 320, 200, 40, 30
CAR_BOX = [100, 50, 220, 130]  # 9600 px: above the minimum size
SMALL_BOX = [10, 10, 40, 30]
LAMP = (slice(100, 106), slice(200, 206))  # rows, columns: 36 px inside CAR_BOX
AMBER_BGR = (0, 160, 255)


def lamp_is_lit(frame: int) -> bool:
    return frame % 10 < 5


def make_vehicle(sumo_id: str, box: list, lane: int, blinker_shown) -> dict:
    left, top, right, bottom = box
    view = {"vis_box": box, "vis_px": (right - left) * (bottom - top), "full_box": box}
    return {"sumo_id": sumo_id, "type": "vehicle.ford.crown", "x": 1.0, "y": 2.0, "yaw": 0.0, "sumo_edge": "ring",
            "sumo_lane": lane, "blinker_shown": blinker_shown, "south": view, "north": None}


def change_meta(recording, run: str, **values) -> None:
    path = recording / run / "meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **values}))


@pytest.fixture
def recording(tmp_path):
    """Paired recording: one big car that signals right and changes lane, one small car that never signals."""
    root = tmp_path / "recordings" / "pair_a"
    for run in dataset.RUNS:
        (root / run / "south").mkdir(parents=True)
        (root / run / "meta.json").write_text(json.dumps(
            {"map": "roundabout_2lane", "weather": "ClearNoon", "width": WIDTH, "height": HEIGHT, "fov": 90.0,
             "fps": 20.0, "cameras": {}}))
        with open(root / run / "gt.jsonl", "w", encoding="utf-8") as ground_truth:
            for frame in range(FRAMES):
                image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
                if run == "on" and lamp_is_lit(frame):
                    image[LAMP] = AMBER_BGR
                cv2.imwrite(str(root / run / "south" / f"{frame:06d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                lane = 1 if frame < CHANGE_FRAME else 0
                vehicles = [make_vehicle("big", CAR_BOX, lane, "right" if run == "on" else None),
                            make_vehicle("small", SMALL_BOX, 0, None)]
                ground_truth.write(json.dumps({"frame": frame, "t": frame / 20, "vehicles": vehicles}) + "\n")
    (root / "pair.json").write_text(json.dumps({"seed": 7}))
    return root


def test_find_lane_changes_ignores_lane_numbers_of_another_road():
    def frame(index, edge, lane):
        return {"frame": index, "vehicles": [{"sumo_id": "a", "sumo_edge": edge, "sumo_lane": lane}]}

    frames = [frame(0, None, None), frame(1, "in", 0), frame(2, "ring", 1), frame(3, "ring", 0), frame(4, "ring", 1)]
    assert find_lane_changes(frames) == [LaneChange("a", 3, "right"), LaneChange("a", 4, "left")]


def test_labels_follow_the_lamp_and_small_cars_are_left_out(recording, tmp_path):
    source = dataset.add_recording(recording, "train", dataset_dir=tmp_path / "dataset")
    samples = dataset.load_samples(tmp_path / "dataset")
    assert {sample["sumo_id"] for sample in samples} == {"big"}
    assert all(sample["path"].is_file() for sample in samples)
    lit = [sample for sample in samples if sample["label"] == "lit"]
    assert lit and all(lamp_is_lit(int(sample["frame"])) and sample["side"] == "right" for sample in lit)
    unlit_with_blinker = [sample for sample in samples if sample["label"] == "unlit" and sample["run"] == "on"]
    assert unlit_with_blinker and not any(lamp_is_lit(int(sample["frame"])) for sample in unlit_with_blinker)
    # every lit crop has its twin without the lamp
    twins = {sample["frame"] for sample in samples if sample["label"] == "unlit" and sample["run"] == "off"}
    assert twins == {sample["frame"] for sample in lit}
    assert (source["lit"], source["lane_changes"], source["seed"]) == (len(lit), 1, 7)
    assert source["false_alarm_share"] == 0


def test_lane_change_window_is_the_20_frames_before(recording, tmp_path):
    dataset.add_recording(recording, "test", dataset_dir=tmp_path / "dataset")
    rows = dataset.load_lane_changes(tmp_path / "dataset")
    for run, signalled in (("on", "yes"), ("off", "no")):
        window = [row for row in rows if row["run"] == run]
        assert [int(row["frame"]) for row in window] == list(range(CHANGE_FRAME - 20, CHANGE_FRAME))
        assert {row["signalled"] for row in window} == {signalled}
        assert any(row["lamp"] == "lit" for row in window) == (run == "on")


def test_recordings_add_up_and_can_be_filtered(recording, tmp_path):
    root = tmp_path / "dataset"
    dataset.add_recording(recording, "train", dataset_dir=root)
    samples_per_recording = len(dataset.load_samples(root))
    with pytest.raises(FileExistsError):
        dataset.add_recording(recording, "train", dataset_dir=root)

    for run in dataset.RUNS:  # the same clip as if recorded on another map in the rain
        change_meta(recording, run, map="new_map", weather="HardRainNoon")
    dataset.add_recording(recording, "test", name="pair_b", dataset_dir=root)
    assert [source["name"] for source in dataset.list_sources(root)] == ["pair_a", "pair_b"]
    assert len(dataset.load_samples(root)) == 2 * samples_per_recording
    for filters in ({"splits": ["test"]}, {"maps": ["new_map"]}, {"weathers": ["HardRainNoon"]}):
        assert {sample["recording"] for sample in dataset.load_samples(root, **filters)} == {"pair_b"}


def test_warns_when_the_same_traffic_is_in_two_splits(recording, tmp_path):
    root = tmp_path / "dataset"
    dataset.add_recording(recording, "train", dataset_dir=root)
    for run in dataset.RUNS:
        change_meta(recording, run, weather="HardRainNoon")
    source = dataset.add_recording(recording, "test", name="pair_b", dataset_dir=root)
    warnings = dataset._warnings(source, dataset.list_sources(root))
    assert len(warnings) == 1 and "pair_a" in warnings[0]


def test_runs_of_different_scenes_are_refused(recording, tmp_path):
    change_meta(recording, "off", weather="ClearNight")
    with pytest.raises(ValueError, match="weather"):
        dataset.add_recording(recording, "train", dataset_dir=tmp_path / "dataset")
    assert dataset.list_sources(tmp_path / "dataset") == []


def test_amber_of_another_signalling_car_is_not_a_lit_lamp():
    amber = np.zeros((50, 50), bool)
    amber[10:14, 10:14] = True
    crop_box = (100, 100, 150, 150)
    assert dataset._lamp_state(amber, crop_box, True, []) == ("lit", 16)
    assert dataset._lamp_state(amber, crop_box, True, [[105, 105, 120, 120]]) == ("unclear", 0)
    assert dataset._lamp_state(amber, crop_box, False, []) == ("unclear", 16)


def crop_with(color, rows=slice(20, 24), columns=slice(20, 24)) -> np.ndarray:
    crop = np.full((50, 50, 3), 90, np.uint8)
    crop[rows, columns] = color
    return crop


def test_a_red_tail_light_is_not_a_lit_lamp():
    crop_off, crop_box = crop_with((90, 90, 90)), (0, 0, 50, 50)
    assert dataset._compare_crops(crop_with(AMBER_BGR), crop_off, crop_box, True, []) == ("lit", 16)
    assert dataset._compare_crops(crop_with((40, 40, 255)), crop_off, crop_box, True, []) == ("unclear", 0)
    assert dataset._compare_crops(crop_off, crop_off, crop_box, True, []) == ("unlit", 0)


def test_the_margin_is_added_on_each_side_and_kept_inside_the_image():
    assert with_margin((100, 50, 200, 100), WIDTH, HEIGHT) == (90, 45, 210, 105)
    assert with_margin((0, 0, 100, 50), WIDTH, HEIGHT) == (0, 0, 110, 55)
    assert with_margin((250, 150, 320, 200), WIDTH, HEIGHT) == (243, 145, WIDTH, HEIGHT)
    assert with_margin((100.4, 49.6, 200.2, 100.0), WIDTH, HEIGHT) == (90, 45, 210, 105)  # tracker boxes


def test_cut_crop_is_the_crop_the_dataset_saves(recording, tmp_path):
    dataset.add_recording(recording, "train", dataset_dir=tmp_path / "dataset")
    sample = dataset.load_samples(tmp_path / "dataset")[0]
    frame = cv2.imread(str(recording / sample["run"] / sample["camera"] / f"{int(sample['frame']):06d}.jpg"))
    assert np.array_equal(cut_crop(frame, CAR_BOX), cv2.imread(str(sample["path"])))


def test_a_frame_where_the_runs_are_out_of_step_is_left_out(recording, tmp_path):
    lit_frame = 1
    car_elsewhere = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    car_elsewhere[60:120, 110:160] = 200
    car_elsewhere[LAMP] = AMBER_BGR
    cv2.imwrite(str(recording / "on" / "south" / f"{lit_frame:06d}.jpg"), car_elsewhere)
    source = dataset.add_recording(recording, "train", dataset_dir=tmp_path / "dataset")
    assert source["counts"]["big_enough_out_of_step"] == 1
    assert str(lit_frame) not in {sample["frame"] for sample in dataset.load_samples(tmp_path / "dataset")}
