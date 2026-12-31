"""The blinker rule: did the car signal in the 20 frames before its lane change?

Enough frames with a lit lamp (MIN_LIT_FRAMES), both cameras together -> it signalled. No lit frame -> it did not,
but only if one camera saw the car large enough for long enough. Anything else, a lamp seen too briefly included, is
"can't tell", not an infraction.
"""

from __future__ import annotations

from typing import Iterable

# Constants
WINDOW_FRAMES = 20  # frames before a lane change that are judged
DEFAULT_MIN_CAR_PX = 8000  # smaller cars rarely show their lamp (measured on roundabout_2lane, ClearNoon)
DEFAULT_MIN_BOX_AREA = 11700  # the same limit as the area of YOLO's box (ClearSunset seed 203, tools/blinkers/yolo_crop_test.py)
SIGNALLED, NOT_SIGNALLED, CANNOT_TELL = "signalled", "not signalled", "can't tell"
LANE_CHANGE, RING_EXIT = "lane change", "ring exit"  # the moves a car has to signal for
MIN_LIT_FRAMES = 1  # lit frames needed for "signalled"
MIN_VISIBLE_FRAMES = 10  # of the 20: a blinking lamp can be dark for several frames in a row


def judge_lane_change(views: Iterable[Iterable[tuple[int, bool]]], min_car_px: int = DEFAULT_MIN_CAR_PX,
                      min_visible_frames: int = MIN_VISIBLE_FRAMES, min_lit_frames: int = MIN_LIT_FRAMES) -> str:
    """``views``: per camera, (visible car pixels, lamp lit) for each frame before the lane change."""
    seen_long_enough, lit_frames = False, 0
    for frames in views:
        lit_in_usable_frames = [lit for visible_px, lit in frames if visible_px >= min_car_px]
        lit_frames += sum(lit_in_usable_frames)
        seen_long_enough |= len(lit_in_usable_frames) >= min_visible_frames
    if lit_frames >= min_lit_frames:
        return SIGNALLED
    return NOT_SIGNALLED if seen_long_enough and lit_frames == 0 else CANNOT_TELL
