"""Evaluate the blinker CNN: single crops, then the 20-frame rule on every lane change.

Each lane change is judged twice: from the run with blinkers (right answer: signalled) and from the run without
(right answer: not signalled). The rule is also run on the dataset's own labels instead of the CNN, which shows
the best result possible: a car whose lamp is never visible cannot be judged right by any CNN.

Usage:
    python -m roundwatch.blinkers.evaluate                       # the test split
    python -m roundwatch.blinkers.evaluate --recordings roundabout_2lane__CloudyNoon__seed202
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from roundwatch.blinkers.dataset import DEFAULT_MIN_CAR_PX, SPLITS, load_lane_changes, load_samples
from roundwatch.blinkers.model import DEFAULT_WEIGHTS, lit_probabilities, load_model, pick_device
from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED, judge_lane_change
from roundwatch.paths import BLINKER_DATASET_DIR

# Constants
LAMP_SIZE_LIMITS_PX = (5, 10, 20, 50)  # lower edge of each group in the report
MODEL_PREFIX = "vehicle."


def share(part: int, total: int) -> str:
    return f"{part}/{total} ({part / total:.1%})" if total else "-"


def lamp_size_group(lamp_px: int) -> int:
    return max((limit for limit in LAMP_SIZE_LIMITS_PX if lamp_px >= limit), default=LAMP_SIZE_LIMITS_PX[0])


def judge_all(rows: list[dict], row_is_lit: Callable[[dict], bool], min_car_px: int) -> dict:
    """(recording, car, change frame, run) -> answer of the rule."""
    views: dict = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["recording"], row["sumo_id"], int(row["change_frame"]), row["run"])
        views[key][row["camera"]].append((int(row["vis_px"]), row_is_lit(row)))
    return {key: judge_lane_change(cameras.values(), min_car_px) for key, cameras in views.items()}


def print_crop_report(samples: list[dict]) -> None:
    lit = [sample for sample in samples if sample["label"] == "lit"]
    unlit = [sample for sample in samples if sample["label"] == "unlit"]
    print(f"\nSingle crops\n  lit crops found      {share(sum(s['found'] for s in lit), len(lit))}"
          f"\n  false alarms (unlit) {share(sum(s['found'] for s in unlit), len(unlit))}")
    for title, group_of in (("lit crops found, by lamp size (px, lower edge)", lambda s: lamp_size_group(int(s["lamp_px"]))),
                            ("lit crops found, by car model", lambda s: s["model"].removeprefix(MODEL_PREFIX))):
        groups = defaultdict(list)
        for sample in lit:
            groups[group_of(sample)].append(sample["found"])
        print(f"  {title}")
        for name in sorted(groups):
            print(f"    {name!s:22} {share(sum(groups[name]), len(groups[name]))}")


def print_rule_report(title: str, answers: dict) -> None:
    print(f"\n{title}")
    for run, description, right_answer in (("on", "cars that signalled", SIGNALLED),
                                           ("off", "cars that did not", NOT_SIGNALLED)):
        counts = Counter(answer for key, answer in answers.items() if key[-1] == run)
        judged = counts[SIGNALLED] + counts[NOT_SIGNALLED]
        print(f"  {description:20} right {share(counts[right_answer], judged):18} "
              f"| {CANNOT_TELL} {counts[CANNOT_TELL]} of {sum(counts.values())}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=BLINKER_DATASET_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--recordings", nargs="+", default=None, help="these recordings instead of a split")
    parser.add_argument("--min-car-px", type=int, default=DEFAULT_MIN_CAR_PX)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    def select(rows: list[dict]) -> list[dict]:
        if args.recordings:
            return [row for row in rows if row["recording"] in args.recordings]
        return [row for row in rows if row["split"] == args.split]

    samples, window_rows = select(load_samples(args.dataset)), select(load_lane_changes(args.dataset))
    if not samples:
        raise SystemExit("nothing to evaluate: no such recordings (see --split and --recordings)")
    device = pick_device(args.device)
    model, threshold = load_model(args.weights, device)
    for rows in (samples, window_rows):
        probabilities = lit_probabilities(model, [row["path"] for row in rows], device)
        for row, found in zip(rows, np.asarray(probabilities) >= threshold):
            row["found"] = bool(found)

    print(f"{', '.join(sorted({sample['recording'] for sample in samples}))} | lit from probability {threshold:.3f}")
    print_crop_report(samples)
    answers = judge_all(window_rows, lambda row: row["found"], args.min_car_px)
    print_rule_report("20-frame rule with the CNN", answers)
    print_rule_report("20-frame rule with the true lamp state (best possible)",
                      judge_all(window_rows, lambda row: row["lamp"] == "lit", args.min_car_px))

    car_models = {(row["recording"], row["sumo_id"]): row["model"].removeprefix(MODEL_PREFIX) for row in window_rows}
    wrong = [key for key, answer in answers.items()
             if answer != CANNOT_TELL and answer != (SIGNALLED if key[-1] == "on" else NOT_SIGNALLED)]
    if wrong:
        print("\nWrong answers")
    for recording, sumo_id, change_frame, run in wrong:
        print(f"  {sumo_id} ({car_models[recording, sumo_id]}) frame {change_frame}, {recording}: "
              f"{'signalled' if run == 'on' else 'did not signal'}, judged {answers[recording, sumo_id, change_frame, run]}")


if __name__ == "__main__":
    main()
