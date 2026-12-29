"""How often is a signalling car's lamp visible, by model and car size, and before lane changes?

Reads <root>/compare.csv (compare_paired.py) and <root>/on/gt.jsonl.
Run from the repo root: python tools/blinkers/lamp_visibility.py data/blinkers/recordings/<name>
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from roundwatch.blinkers.rule import WINDOW_FRAMES

# Constants
LIT_MIN_PX = 5
SIZE_LIMITS_PX = (0, 1000, 2000, 3000, 5000, 8000, 12000)  # visible car pixels, lower edge of each group


def share(hits: int, total: int) -> str:
    return f"{hits}/{total} = {hits / total:.0%}" if total else "-"


def size_group(vis_px: float) -> int:
    return max(limit for limit in SIZE_LIMITS_PX if vis_px >= limit)


def print_table(title: str, groups: dict) -> None:
    print(f"\n{title}")
    for key in sorted(groups):
        hits, total, cars = groups[key]
        print(f"  {str(key):45} {share(hits, total):18} cars {len(cars)}")


def lane_changes(gt_path: Path) -> list[tuple]:
    """(sumo_id, model, first frame in the new lane, direction) of every same-road lane change."""
    last_lane, changes = {}, []
    for line in open(gt_path, encoding="utf-8"):
        record = json.loads(line)
        for vehicle in record["vehicles"]:
            lane = (vehicle["sumo_edge"], vehicle["sumo_lane"])
            previous = last_lane.get(vehicle["sumo_id"])
            if previous and lane[0] and previous[0] == lane[0] and previous[1] != lane[1]:
                changes.append((vehicle["sumo_id"], vehicle["type"], record["frame"],
                                "left" if lane[1] > previous[1] else "right"))
            last_lane[vehicle["sumo_id"]] = lane
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    crops = defaultdict(dict)  # (sumo id, camera) -> frame -> row
    for row in csv.DictReader(open(root / "compare.csv", encoding="utf-8")):
        row["lit"], row["vis_px"] = int(row["amber_px"]) >= LIT_MIN_PX, int(row["vis_px"])
        crops[(row["sumo_id"], row["camera"])][int(row["frame"])] = row

    # Every run of WINDOW_FRAMES frames where the car signals and is seen by the camera
    by_model, by_size, by_model_big = (defaultdict(lambda: [0, 0, set()]) for _ in range(3))
    for (sumo_id, camera), track in crops.items():
        for last_frame in track:
            window = [track.get(frame) for frame in range(last_frame - WINDOW_FRAMES + 1, last_frame + 1)]
            if any(row is None or row["blinker"] == "none" for row in window):
                continue
            hit, smallest, model = any(row["lit"] for row in window), min(row["vis_px"] for row in window), window[0]["type"]
            targets = [by_model[model], by_size[size_group(smallest)]]
            if smallest >= 3000:
                targets.append(by_model_big[model])
            for group in targets:
                group[0] += hit
                group[1] += 1
                group[2].add(sumo_id)
    print_table("Signalling windows with a lit frame, by model (one camera)", by_model)
    print_table("... only cars of at least 3000 visible px", by_model_big)
    print_table("... by smallest visible car size in the window (px, lower edge)", by_size)

    print("\nLane changes: the 20 frames before (signal = frames SUMO signals; per camera lit frames / frames seen, smallest px)")
    changes = lane_changes(root / "on" / "gt.jsonl")
    seen_lit = 0
    for sumo_id, model, frame, direction in changes:
        parts, signal_frames, any_lit = [], set(), False
        for camera in ("south", "north"):
            track = crops.get((sumo_id, camera), {})
            window = {f: track[f] for f in range(frame - WINDOW_FRAMES, frame) if f in track}
            signal_frames |= {f for f, row in window.items() if row["blinker"] != "none"}
            lit = sum(row["lit"] for row in window.values())
            any_lit |= lit > 0
            parts.append(f"{camera} {lit}/{len(window)} {min((row['vis_px'] for row in window.values()), default=0)}px")
        seen_lit += any_lit
        print(f"  f{frame:5} {sumo_id:38} {model[8:]:22} {direction:5} signal {len(signal_frames):2} | {' | '.join(parts)}")
    print(f"lane changes with a lit frame in either camera: {share(seen_lit, len(changes))}")


if __name__ == "__main__":
    main()
