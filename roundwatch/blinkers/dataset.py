"""The blinker dataset: crops of cars labelled "lit" or "unlit", built from paired recordings.

Each paired recording (record_pair.py) becomes one folder, so new maps, weather or traffic are added
without touching what is already there, and removed by deleting their folder:

    data/blinkers/dataset/<recording>/
        source.json              map, weather, seed, split, settings and counts
        samples.csv              one row per crop; label = lit / unlit
        crops/lit/, crops/unlit/
        lane_changes.csv         one row per frame of the 20-frame window before each lane change
        lane_changes/<car>_f<frame>_<camera>_<on|off>/

Labels come from comparing the two runs: a lamp is lit where the picture is more amber with blinkers on.
Amber is more red and more green; red alone is a tail light that rendered a little differently. Left out are
crops of small cars, crops with only a few amber pixels or only red ones, and crops where one run's image is
a step late (the whole car differs, not just the lamp). Every lit crop is saved with its twin from the run
without blinkers, which differs only in the lamp.

The lane change windows test the whole rule (any lit frame -> the car signalled). They hold every size,
with vis_px, so that "too small to tell" can be tested too; "off" windows are the cars that did not signal.

A whole recording belongs to one split (train / val / test), so no car is in two of them.

Usage:
    python -m roundwatch.blinkers.dataset add data/blinkers/recordings/<name> --split train
    python -m roundwatch.blinkers.dataset list
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from roundwatch.paths import BLINKER_DATASET_DIR
from roundwatch.blinkers.lane_changes import LaneChange, find_lane_changes

# Constants
RUNS = ("on", "off")
CAMERA_NAMES = ("south", "north")
SPLITS = ("train", "val", "test")
DEFAULT_MIN_CAR_PX = 8000  # smaller cars rarely show their lamp (measured on roundabout_2lane, ClearNoon)
MIN_LAMP_PX = 5  # amber pixels for "lit"; 0 is "unlit"; anything between is left out
AMBER_GAIN = 40  # a pixel may be a lamp when (red - blue) is this much higher with blinkers on
LAMP_GREEN_GAIN = 20  # and it is one when green is this much higher too (red tail lights gain no green)
PIXEL_CHANGE = 25  # grey levels between the runs that make a pixel "changed"
MAX_CHANGED_SHARE = 0.05  # above this share of changed pixels the runs are out of step (normal < 0.015, late > 0.07)
CROP_MARGIN = 0.10  # added on each side, as a share of the box
LIT_FRAME_GAP = 3  # frames between two saved lit crops of the same car and camera
UNLIT_FRAME_GAP = 20  # the same for unlit crops (besides the twins)
WINDOW_FRAMES = 20  # frames before a lane change
MAX_FALSE_ALARM_SHARE = 0.01  # warn above this share of lit-looking crops among cars with no blinker on
MAX_UNMATCHED_SHARE = 0.01  # refuse recordings whose runs differ in more vehicle records than this
MATCHING_META = ("map", "weather", "width", "height", "fov", "fps", "cameras")
MATCHING_FIELDS = ("type", "x", "y", "yaw", "sumo_edge", "sumo_lane")
SAMPLE_FIELDS = ("file", "label", "side", "run", "sumo_id", "model", "camera", "frame", "vis_px", "lamp_px")
WINDOW_FIELDS = ("window", "file", "run", "signalled", "lamp", "sumo_id", "model", "camera", "frame",
                 "change_frame", "direction", "vis_px", "lamp_px")


# ---------------------------------------------------------------------------------------------
# Reading a paired recording
# ---------------------------------------------------------------------------------------------

def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_frames(run_dir: Path) -> list[dict]:
    with open(run_dir / "gt.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _check_pair(recording: Path, frames: dict) -> dict:
    """The recording's meta.json, after checking that both runs show the same scene."""
    meta = {run: _read_json(recording / run / "meta.json") for run in RUNS}
    different = [key for key in MATCHING_META if meta["on"].get(key) != meta["off"].get(key)]
    if different:
        raise ValueError(f"the two runs differ in {', '.join(different)}")
    if not frames["on"] or len(frames["on"]) != len(frames["off"]):
        raise ValueError(f"the two runs have {len(frames['on'])} and {len(frames['off'])} frames")
    if any(vehicle["blinker_shown"] for frame in frames["off"] for vehicle in frame["vehicles"]):
        raise ValueError("the off run shows blinkers")
    if not any(vehicle["blinker_shown"] for frame in frames["on"] for vehicle in frame["vehicles"]):
        raise ValueError("the on run shows no blinkers (recorded without --vehicle-signals sumo?)")
    return meta["on"]


def _matching_vehicles(frame_on: dict, frame_off: dict) -> list[dict]:
    """The on run's vehicles that are in the same place in the off run."""
    off_by_id = {vehicle["sumo_id"]: vehicle for vehicle in frame_off["vehicles"]}
    return [vehicle for vehicle in frame_on["vehicles"]
            if vehicle["sumo_id"] in off_by_id
            and all(vehicle[key] == off_by_id[vehicle["sumo_id"]][key] for key in MATCHING_FIELDS)]


def _read_images(recording: Path, frame_index: int, cameras: Iterable[str], readers: ThreadPoolExecutor) -> dict:
    """(run, camera) -> image."""
    paths = {(run, camera): recording / run / camera / f"{frame_index:06d}.jpg" for camera in cameras for run in RUNS}
    images = dict(zip(paths, readers.map(lambda path: cv2.imread(str(path)), paths.values())))
    for key, image in images.items():
        if image is None:
            raise FileNotFoundError(paths[key])
    return images


# ---------------------------------------------------------------------------------------------
# Labelling one crop
# ---------------------------------------------------------------------------------------------

def _visible_box(vehicle: dict, camera: str):
    """The box around the car's visible pixels; None if the camera does not see it."""
    return (vehicle.get(camera) or {}).get("vis_box")


def _crop_box(box: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    """``box`` with a margin, kept inside the image."""
    left, top, right, bottom = box
    margin_x, margin_y = round((right - left) * CROP_MARGIN), round((bottom - top) * CROP_MARGIN)
    return max(0, left - margin_x), max(0, top - margin_y), min(width, right + margin_x), min(height, bottom + margin_y)


def _amber_mask(crop_on: np.ndarray, crop_off: np.ndarray) -> np.ndarray:
    """Pixels that are clearly more amber (BGR images) in the run with blinkers."""
    red_minus_blue_on = crop_on[:, :, 2].astype(np.int16) - crop_on[:, :, 0]
    red_minus_blue_off = crop_off[:, :, 2].astype(np.int16) - crop_off[:, :, 0]
    return red_minus_blue_on - red_minus_blue_off > AMBER_GAIN


def _lamp_mask(crop_on: np.ndarray, crop_off: np.ndarray) -> np.ndarray:
    """The amber pixels that also gained green: a lit blinker, not a red tail light."""
    green_gain = crop_on[:, :, 1].astype(np.int16) - crop_off[:, :, 1]
    return _amber_mask(crop_on, crop_off) & (green_gain > LAMP_GREEN_GAIN)


def _out_of_step(crop_on: np.ndarray, crop_off: np.ndarray) -> bool:
    """Whether the car is in another place in the two images, so that they cannot be compared."""
    grey_on, grey_off = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) for crop in (crop_on, crop_off))
    changed = (cv2.absdiff(grey_on, grey_off) > PIXEL_CHANGE) & ~_lamp_mask(crop_on, crop_off)
    return float(changed.mean()) > MAX_CHANGED_SHARE


def _lamp_state(amber: np.ndarray, crop_box: Sequence[int], blinker_on: bool, other_boxes: list) -> tuple[str, int]:
    """("lit" / "unlit" / "unclear", lamp pixels) of one crop.

    Amber inside the box of another signalling car may be that car's lamp, so it does not count as lit.
    """
    if not amber.any():
        return "unlit", 0
    own_amber = amber.copy()
    crop_left, crop_top = crop_box[:2]
    for left, top, right, bottom in other_boxes:
        own_amber[max(0, top - crop_top):max(0, bottom - crop_top),
                  max(0, left - crop_left):max(0, right - crop_left)] = False
    lamp_px = int(own_amber.sum())
    return "lit" if blinker_on and lamp_px >= MIN_LAMP_PX else "unclear", lamp_px


def _compare_crops(crop_on: np.ndarray, crop_off: np.ndarray, crop_box: Sequence[int], blinker_on: bool,
                   other_boxes: list) -> tuple[str, int]:
    """("lit" / "unlit" / "unclear" / "out_of_step", lamp pixels) of one crop, from its image in both runs."""
    if _out_of_step(crop_on, crop_off):
        return "out_of_step", 0
    lamp, lamp_px = _lamp_state(_lamp_mask(crop_on, crop_off), crop_box, blinker_on, other_boxes)
    if lamp == "unlit" and _amber_mask(crop_on, crop_off).any():
        return "unclear", 0  # something changed, but it is not clearly a lamp
    return lamp, lamp_px


# ---------------------------------------------------------------------------------------------
# Building one recording's folder
# ---------------------------------------------------------------------------------------------

def _changes_by_window_frame(changes: list[LaneChange]) -> dict:
    """(sumo id, frame) -> lane changes whose window holds that frame."""
    wanted: dict = {}
    for change in changes:
        for frame_index in range(max(0, change.frame - WINDOW_FRAMES), change.frame):
            wanted.setdefault((change.sumo_id, frame_index), []).append(change)
    return wanted


def _save_crop(image: np.ndarray, crop_box: Sequence[int], path: Path) -> None:
    left, top, right, bottom = crop_box
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image[top:bottom, left:right]):  # PNG: JPEG would smear the small lamp
        raise OSError(f"could not write {path}")


def _write_csv(path: Path, fields: Sequence[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _crops_to_check(vehicles: list[dict], frame_index: int, wanted_windows: dict, min_car_px: int) -> list[tuple]:
    """(vehicle, camera, lane changes) of the cars that are big enough or about to change lane."""
    found = []
    for vehicle in vehicles:
        changes = wanted_windows.get((vehicle["sumo_id"], frame_index), [])
        for camera in CAMERA_NAMES:
            if _visible_box(vehicle, camera) and (changes or vehicle[camera]["vis_px"] >= min_car_px):
                found.append((vehicle, camera, changes))
    return found


def _extract_crops(recording: Path, frames: dict, folder: Path, min_car_px: int) -> tuple[list, list, Counter]:
    """Save the crops of every frame; returns (samples rows, lane change rows, counts)."""
    wanted_windows = _changes_by_window_frame(find_lane_changes(frames["on"]))
    samples, window_rows, counts = [], [], Counter()
    last_saved: dict = {}  # (sumo id, camera, label) -> frame of the last saved crop

    with ThreadPoolExecutor(len(RUNS) * len(CAMERA_NAMES)) as readers:
        for frame_on, frame_off in zip(frames["on"], frames["off"]):
            frame_index = frame_on["frame"]
            vehicles = _matching_vehicles(frame_on, frame_off)
            counts["vehicle_records"] += len(frame_on["vehicles"])
            counts["unmatched"] += len(frame_on["vehicles"]) - len(vehicles)
            to_check = _crops_to_check(vehicles, frame_index, wanted_windows, min_car_px)
            images = _read_images(recording, frame_index, {camera for _, camera, _ in to_check}, readers)

            for vehicle, camera, changes in to_check:
                run_images = {run: images[run, camera] for run in RUNS}
                height, width = run_images["on"].shape[:2]
                crop_box = _crop_box(_visible_box(vehicle, camera), width, height)
                left, top, right, bottom = crop_box
                crops = [run_images[run][top:bottom, left:right] for run in RUNS]
                other_boxes = [_visible_box(other, camera) for other in frame_on["vehicles"]
                               if other["sumo_id"] != vehicle["sumo_id"] and other["blinker_shown"]
                               and _visible_box(other, camera)]
                blinker_side = vehicle["blinker_shown"]
                lamp, lamp_px = _compare_crops(*crops, crop_box, bool(blinker_side), other_boxes)
                details = {"sumo_id": vehicle["sumo_id"], "model": vehicle["type"], "camera": camera,
                           "frame": frame_index, "vis_px": vehicle[camera]["vis_px"]}
                state_in_run = {"on": (lamp, lamp_px), "off": ("unlit", 0)}

                for change in changes:
                    for run, (run_lamp, run_lamp_px) in state_in_run.items():
                        window = f"{change.sumo_id}_f{change.frame:06d}_{camera}_{run}"
                        file = f"lane_changes/{window}/{frame_index:06d}.png"
                        _save_crop(run_images[run], crop_box, folder / file)
                        window_rows.append({**details, "window": window, "file": file, "run": run,
                                            "signalled": "yes" if run == "on" else "no", "lamp": run_lamp,
                                            "lamp_px": run_lamp_px, "change_frame": change.frame,
                                            "direction": change.direction})

                if vehicle[camera]["vis_px"] < min_car_px:
                    continue
                counts[f"big_enough_{lamp}"] += 1
                if not blinker_side:
                    counts["no_blinker"] += 1
                    counts["false_alarms"] += int(lamp_px >= MIN_LAMP_PX)
                if lamp not in ("lit", "unlit"):
                    continue
                key = (vehicle["sumo_id"], camera, lamp)
                frame_gap = LIT_FRAME_GAP if lamp == "lit" else UNLIT_FRAME_GAP
                if key in last_saved and frame_index - last_saved[key] < frame_gap:
                    continue
                last_saved[key] = frame_index
                for run in RUNS if lamp == "lit" else ("on",):  # a lit crop brings its unlit twin
                    label, label_px = state_in_run[run]
                    file = f"crops/{label}/{vehicle['sumo_id']}_{camera}_f{frame_index:06d}_{run}.png"
                    _save_crop(run_images[run], crop_box, folder / file)
                    samples.append({**details, "file": file, "label": label, "run": run, "lamp_px": label_px,
                                    "side": blinker_side if label == "lit" else ""})
    return samples, window_rows, counts


def _source_info(recording: Path, name: str, split: str, meta: dict, min_car_px: int, samples: list,
                 window_rows: list, counts: Counter) -> dict:
    """Contents of source.json."""
    pair_file = recording / "pair.json"
    labels = Counter(sample["label"] for sample in samples)
    return {
        "name": name, "split": split, "map": meta["map"], "weather": meta["weather"],
        "seed": _read_json(pair_file).get("seed") if pair_file.is_file() else None,
        "width": meta["width"], "height": meta["height"], "recording": recording.as_posix(),
        "settings": {"min_car_px": min_car_px, "min_lamp_px": MIN_LAMP_PX, "amber_gain": AMBER_GAIN,
                     "lamp_green_gain": LAMP_GREEN_GAIN, "pixel_change": PIXEL_CHANGE,
                     "max_changed_share": MAX_CHANGED_SHARE,
                     "crop_margin": CROP_MARGIN, "lit_frame_gap": LIT_FRAME_GAP,
                     "unlit_frame_gap": UNLIT_FRAME_GAP, "window_frames": WINDOW_FRAMES},
        "lit": labels["lit"], "unlit": labels["unlit"],
        "cars": len({sample["sumo_id"] for sample in samples}),
        "lit_cars": len({sample["sumo_id"] for sample in samples if sample["label"] == "lit"}),
        "lane_changes": len({(row["sumo_id"], row["change_frame"]) for row in window_rows}),
        "false_alarm_share": round(counts["false_alarms"] / max(1, counts["no_blinker"]), 5),
        "counts": dict(counts),
    }


def add_recording(recording: Path, split: str, name: str | None = None, dataset_dir: Path = BLINKER_DATASET_DIR,
                  min_car_px: int = DEFAULT_MIN_CAR_PX, overwrite: bool = False) -> dict:
    """Build the dataset folder of one paired recording; returns its source.json contents."""
    recording = Path(recording)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
    name = name or recording.name
    folder = dataset_dir / name
    if folder.exists() and not overwrite:
        raise FileExistsError(f"{name} is already in the dataset (--overwrite rebuilds it)")

    frames = {run: _read_frames(recording / run) for run in RUNS}
    meta = _check_pair(recording, frames)
    unfinished = dataset_dir / f".{name}.unfinished"  # renamed at the end, so a crash leaves no half recording
    shutil.rmtree(unfinished, ignore_errors=True)
    unfinished.mkdir(parents=True)
    samples, window_rows, counts = _extract_crops(recording, frames, unfinished, min_car_px)
    if counts["unmatched"] > MAX_UNMATCHED_SHARE * counts["vehicle_records"]:
        shutil.rmtree(unfinished)
        raise ValueError(f"{counts['unmatched']} of {counts['vehicle_records']} vehicle records differ between "
                         f"the runs, so they cannot be compared")
    source = _source_info(recording, name, split, meta, min_car_px, samples, window_rows, counts)
    _write_csv(unfinished / "samples.csv", SAMPLE_FIELDS, samples)
    _write_csv(unfinished / "lane_changes.csv", WINDOW_FIELDS, window_rows)
    (unfinished / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    unfinished.rename(folder)
    return source


# ---------------------------------------------------------------------------------------------
# Reading the dataset
# ---------------------------------------------------------------------------------------------

def list_sources(dataset_dir: Path = BLINKER_DATASET_DIR) -> list[dict]:
    """source.json of every recording in the dataset, by name."""
    return [_read_json(path) for path in sorted(dataset_dir.glob("[!.]*/source.json"))]


def _load_rows(csv_name: str, dataset_dir: Path, **filters) -> list[dict]:
    rows = []
    for source in list_sources(dataset_dir):
        if any(wanted is not None and source[key] not in wanted for key, wanted in filters.items()):
            continue
        folder = dataset_dir / source["name"]
        with open(folder / csv_name, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append({**row, "path": folder / row["file"], "recording": source["name"],
                             "map": source["map"], "weather": source["weather"], "split": source["split"]})
    return rows


def load_samples(dataset_dir: Path = BLINKER_DATASET_DIR, splits: Sequence[str] | None = None,
                 maps: Sequence[str] | None = None, weathers: Sequence[str] | None = None) -> list[dict]:
    """samples.csv rows of all recordings, with path, recording, map, weather and split added."""
    return _load_rows("samples.csv", dataset_dir, split=splits, map=maps, weather=weathers)


def load_lane_changes(dataset_dir: Path = BLINKER_DATASET_DIR, splits: Sequence[str] | None = None,
                      maps: Sequence[str] | None = None, weathers: Sequence[str] | None = None) -> list[dict]:
    """lane_changes.csv rows of all recordings, with the same columns added as load_samples."""
    return _load_rows("lane_changes.csv", dataset_dir, split=splits, map=maps, weather=weathers)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def _warnings(source: dict, all_sources: list[dict]) -> list[str]:
    """What to look at before training on ``source``."""
    found = []
    if source["false_alarm_share"] > MAX_FALSE_ALARM_SHARE:
        found.append(f"{source['false_alarm_share']:.1%} of the crops with no blinker on look lit, so the labels are "
                     f"unreliable (the two runs may render differently in {source['weather']}); check the crops")
    for other in all_sources:
        same_traffic = (other["map"], other["seed"]) == (source["map"], source["seed"])
        if source["seed"] is not None and same_traffic and other["split"] != source["split"]:
            found.append(f"same map and seed as {other['name']} ({other['split']}), so the same cars are in two "
                         f"splits; record with another seed or use the same split")
    return found


def _print_sources(sources: list[dict]) -> None:
    if not sources:
        print("[dataset] empty")
        return
    print(f"{'recording':45} {'split':6} {'map':18} {'weather':14} {'lit':>5} {'unlit':>6} {'cars lit/all':>12} "
          f"{'lane changes':>12}")
    for source in sources:
        cars = f"{source['lit_cars']}/{source['cars']}"
        print(f"{source['name']:45} {source['split']:6} {source['map']:18} {source['weather']:14} {source['lit']:5} "
              f"{source['unlit']:6} {cars:>12} {source['lane_changes']:12}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=BLINKER_DATASET_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="add one paired recording")
    add.add_argument("recording", type=Path)
    add.add_argument("--split", required=True, choices=SPLITS)
    add.add_argument("--name", default=None, help="default: the recording's folder name")
    add.add_argument("--min-car-px", type=int, default=DEFAULT_MIN_CAR_PX, help="smallest car, in visible pixels")
    add.add_argument("--overwrite", action="store_true", help="rebuild a recording that is already there")
    commands.add_parser("list", help="show what the dataset holds")
    args = parser.parse_args(argv)
    if args.command == "list":
        _print_sources(list_sources(args.dataset))
        return
    source = add_recording(args.recording, args.split, args.name, args.dataset, args.min_car_px, args.overwrite)
    _print_sources([source])
    for warning in _warnings(source, list_sources(args.dataset)):
        print(f"[dataset] WARNING: {warning}")


if __name__ == "__main__":
    main()
