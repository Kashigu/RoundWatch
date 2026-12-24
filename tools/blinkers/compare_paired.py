"""Compare the two runs of a paired recording (roundwatch/blinkers/record_pair.py) crop by crop: does only the lit lamp differ?

Writes <root>/compare.csv (one row per car, camera and frame) and prints the summary.
Run from the repo root: python tools/blinkers/compare_paired.py data/blinkers/recordings/<name>
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Constants
CAMERA_NAMES = ("south", "north")
AMBER_GAIN = 40  # a pixel counts when (red - blue) rises by more than this with blinkers on
ANY_CHANGE = 40  # a pixel counts as changed when any channel differs by more than this
RUN_FIELDS = ("carla_id", "uses_blinker", "blinker_shown")  # expected to differ between the runs


def read_ground_truth(root: Path, run: str) -> list[dict]:
    return [json.loads(line) for line in open(root / run / "gt.jsonl", encoding="utf-8")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tracks", action="store_true", help="also print the lamp pixels frame by frame per car")
    args = parser.parse_args()
    root = args.root
    frames_on, frames_off = read_ground_truth(root, "on"), read_ground_truth(root, "off")
    rows, mismatches, total = [], 0, 0
    for frame_on, frame_off in zip(frames_on, frames_off):
        off_by_id = {vehicle["sumo_id"]: vehicle for vehicle in frame_off["vehicles"]}
        images = {}
        for vehicle in frame_on["vehicles"]:
            twin = off_by_id.get(vehicle["sumo_id"])
            total += 1
            if twin is None or any(vehicle[k] != twin[k] for k in vehicle if k not in (*RUN_FIELDS, *CAMERA_NAMES)):
                mismatches += 1
                continue
            for camera in CAMERA_NAMES:
                if not vehicle[camera] or not vehicle[camera]["vis_box"]:  # out of view or fully hidden
                    continue
                if camera not in images:
                    images[camera] = [cv2.imread(str(root / run / camera / f"{frame_on['frame']:06d}.jpg")).astype(np.int16)
                                      for run in ("on", "off")]
                left, top, right, bottom = vehicle[camera]["vis_box"]
                crop_on, crop_off = (image[top:bottom, left:right] for image in images[camera])
                red_minus_blue = (crop_on[:, :, 2] - crop_on[:, :, 0]) - (crop_off[:, :, 2] - crop_off[:, :, 0])
                rows.append({"frame": frame_on["frame"], "sumo_id": vehicle["sumo_id"], "type": vehicle["type"],
                             "camera": camera, "blinker": vehicle["blinker_shown"] or "none",
                             "vis_px": vehicle[camera]["vis_px"],
                             "amber_px": int((red_minus_blue > AMBER_GAIN).sum()),
                             "changed_px": int((np.abs(crop_on - crop_off).max(axis=2) > ANY_CHANGE).sum()),
                             "left": left, "top": top, "right": right, "bottom": bottom})
    with open(root / "compare.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"vehicle rows {total}, not matching between runs {mismatches}, crops {len(rows)}")
    for state in ("none", "right", "left"):
        group = [row for row in rows if row["blinker"] == state]
        if group:
            for key in ("amber_px", "changed_px"):
                values = np.array([row[key] for row in group])
                print(f"blinker {state:5} {key:10} n={len(values)} median/90/99/max "
                      f"{np.percentile(values, [50, 90, 99, 100]).round(1)} | share >=5 px {np.mean(values >= 5):.3f}")
    if not args.tracks:
        return
    tracks = defaultdict(list)
    for row in rows:
        tracks[(row["sumo_id"], row["type"], row["camera"])].append(row)
    for key, track in tracks.items():
        print(key, "frames", len(track), "median car px", int(np.median([row["vis_px"] for row in track])))
        print("   ", " ".join(f"{row['amber_px']}{'' if row['blinker'] != 'none' else '.'}" for row in track[:90]))


if __name__ == "__main__":
    main()
