"""Blinker CNN: crop padding, the 20-frame rule, threshold choice, and a tiny train + evaluate run."""

from __future__ import annotations

import csv
import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from roundwatch.blinkers import dataset, evaluate, train  # noqa: E402
from roundwatch.blinkers.model import INPUT_SIZE_PX, BlinkerCNN, load_model, pad_crop  # noqa: E402
from roundwatch.blinkers.rule import (CANNOT_TELL, DEFAULT_MIN_CAR_PX, NOT_SIGNALLED, SIGNALLED,  # noqa: E402
                                      judge_lane_change)

# Constants
BIG, SMALL = DEFAULT_MIN_CAR_PX, DEFAULT_MIN_CAR_PX - 1
CROPS_PER_LABEL = 4


def make_recording(root, name: str, split: str) -> None:
    """Dataset folder with lit (amber spot) and unlit crops, and one lane change seen by one camera."""
    folder = root / name
    folder.mkdir(parents=True)
    samples, windows = [], []
    for index in range(CROPS_PER_LABEL):
        for label in ("lit", "unlit"):
            crop = np.full((60, 90, 3), 60 + 10 * index, np.uint8)
            if label == "lit":
                crop[30:36, 70:76] = (0, 160, 255)
            file = f"{label}_{index}.png"
            cv2.imwrite(str(folder / file), crop)
            shared = {"file": file, "sumo_id": "a", "model": "vehicle.ford.crown", "camera": "south", "frame": index,
                      "vis_px": BIG, "lamp_px": 36 if label == "lit" else 0, "run": "on" if label == "lit" else "off"}
            samples.append({**shared, "label": label, "side": ""})
            windows.append({**shared, "window": label, "signalled": "", "lamp": label, "change_frame": 20,
                            "direction": "right"})
    for file, fields, rows in (("samples.csv", dataset.SAMPLE_FIELDS, samples),
                               ("lane_changes.csv", dataset.WINDOW_FIELDS, windows)):
        with open(folder / file, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (folder / "source.json").write_text(json.dumps({"name": name, "split": split, "map": "m", "weather": "w"}))


def test_pad_crop_keeps_small_crops_pixel_for_pixel():
    crop = np.random.default_rng(0).integers(0, 255, (50, 80, 3), np.uint8)
    assert np.array_equal(pad_crop(crop, offset=(0, 0))[:50, :80], crop)
    assert pad_crop(np.zeros((500, 200, 3), np.uint8)).shape == (INPUT_SIZE_PX, INPUT_SIZE_PX, 3)


def test_model_gives_one_logit_per_image():
    images = torch.zeros((2, 3, INPUT_SIZE_PX, INPUT_SIZE_PX), dtype=torch.uint8)
    assert BlinkerCNN().eval()(images).shape == (2,)


def test_rule():
    dark, one_lit = [(BIG, False)] * 20, [(BIG, False)] * 19 + [(BIG, True)]
    too_small = [(SMALL, True)] * 20
    assert judge_lane_change([one_lit, dark]) == SIGNALLED
    assert judge_lane_change([dark, too_small]) == NOT_SIGNALLED
    assert judge_lane_change([too_small]) == CANNOT_TELL
    assert judge_lane_change([dark[:5], dark[:5]]) == CANNOT_TELL  # seen too briefly by each camera
    assert judge_lane_change([]) == CANNOT_TELL


def test_threshold_keeps_false_alarms_within_the_limit():
    probabilities = np.concatenate([np.linspace(0, 0.9, 1000), [0.95]])
    lit = np.array([False] * 1000 + [True])
    threshold = train.choose_threshold(probabilities, lit)
    assert (probabilities[~lit] >= threshold).mean() <= train.MAX_FALSE_ALARM_SHARE
    assert probabilities[-1] >= threshold
    assert train.choose_threshold(np.array([0.01, 0.99]), np.array([False, True])) == 0.5


def test_split_never_trains_on_validation_or_test_recordings(tmp_path):
    for name, split in (("a", "train"), ("b", "train"), ("c", "test")):
        make_recording(tmp_path, name, split)
    samples = dataset.load_samples(tmp_path)
    train_samples, val_samples = train.split_samples(samples, ["b"])
    assert {s["recording"] for s in train_samples} == {"a"} and {s["recording"] for s in val_samples} == {"b"}
    with pytest.raises(SystemExit):
        train.split_samples(samples, None)  # no val split yet
    with pytest.raises(SystemExit):
        train.split_samples(samples, ["c"])


def test_train_then_evaluate(tmp_path, capsys):
    make_recording(tmp_path / "data", "a", "train")
    make_recording(tmp_path / "data", "b", "val")
    weights = tmp_path / "cnn.pt"
    train.main(["--dataset", str(tmp_path / "data"), "--epochs", "1", "--batch", "4", "--device", "cpu",
                "--out", str(weights)])
    assert len(json.loads(train.report_path(weights).read_text())["history"]) == 1
    assert 0.5 <= load_model(weights, torch.device("cpu"))[1] < 1
    evaluate.main(["--dataset", str(tmp_path / "data"), "--weights", str(weights), "--split", "val",
                   "--device", "cpu"])
    assert "20-frame rule with the CNN" in capsys.readouterr().out
