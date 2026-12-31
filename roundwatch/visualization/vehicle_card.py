"""The card shown for the clicked car: its ID, the lane-rule verdict, and whether it signalled its lane changes."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from roundwatch.blinkers.rule import NOT_SIGNALLED, RING_EXIT, SIGNALLED

# Constants
SELECTED_COLOUR, INFRACTION_COLOUR, OK_COLOUR = (0, 220, 255), (70, 70, 255), (80, 220, 80)  # BGR
TEXT_COLOUR, BACKGROUND_COLOUR = (220, 220, 220), (15, 15, 15)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TITLE_SCALE, TEXT_SCALE = 0.75, 0.55
MARGIN_PX, PADDING_PX, LINE_PX = 20, 16, 30
FULL_SIZE_WIDTH_PX = 2560  # wider images are shown shrunk to the window, so the card is drawn larger on them


def _move_name(change: Mapping[str, Any]) -> str:
    return "leaving the ring" if change.get("kind") == RING_EXIT else f"lane change {change['direction']}"


def blinker_line(lane_changes: Optional[Sequence[Mapping[str, Any]]]) -> tuple[str, tuple[int, int, int]]:
    """(text, colour) for one car's lane changes and ring exit, as in blinker_results.json; None when blinkers were not checked.

    "Can't tell" is never shown as an infraction, nor as correct.
    """
    if lane_changes is None:
        return "Blinker: not checked", TEXT_COLOUR
    if not lane_changes:
        return "Blinker: no lane change or exit seen", TEXT_COLOUR
    not_signalled = [change for change in lane_changes if change["blinker"] == NOT_SIGNALLED]
    if not_signalled:
        when = ", ".join(f"{_move_name(change)} at {change['time_s']:.1f} s" for change in not_signalled)
        return f"BLINKER INFRACTION: did not signal ({when})", INFRACTION_COLOUR
    signalled = sum(change["blinker"] == SIGNALLED for change in lane_changes)
    if signalled == len(lane_changes):
        return f"Blinker: OK, signalled {signalled} of {signalled} moves", OK_COLOUR
    return (f"Blinker: can't tell for {len(lane_changes) - signalled} of {len(lane_changes)} moves "
            f"(car too small or not seen long enough)"), TEXT_COLOUR


def draw_vehicle_card(image: np.ndarray, vehicle_id: int, class_name: str, lane_verdict: Mapping[str, Any],
                      lane_changes: Optional[Sequence[Mapping[str, Any]]]) -> None:
    """Draw the card in the top right corner of ``image`` (changed in place)."""
    exit_number = lane_verdict.get("features", {}).get("exit_number")
    lane_text = f"Lane rules: {lane_verdict.get('label', 'not judged')}" + (f" | exit {exit_number}" if exit_number else "")
    lane_colour = TEXT_COLOUR if lane_verdict.get("is_compliant", True) else INFRACTION_COLOUR
    blinker_text, blinker_colour = blinker_line(lane_changes)
    size = max(1.0, image.shape[1] / FULL_SIZE_WIDTH_PX)
    lines = [(f"TRACKED VEHICLE #{vehicle_id} ({class_name.upper()})", SELECTED_COLOUR, TITLE_SCALE * size, 2),
             ("Identity: Persistent Across South & North Cameras", TEXT_COLOUR, TEXT_SCALE * size, 1),
             (lane_text, lane_colour, TEXT_SCALE * size, 1), (blinker_text, blinker_colour, TEXT_SCALE * size, 2)]
    margin, padding, line_height = (int(value * size) for value in (MARGIN_PX, PADDING_PX, LINE_PX))
    text_width = max(cv2.getTextSize(text, FONT, scale, thickness)[0][0] for text, _, scale, thickness in lines)
    right = image.shape[1] - margin
    left, bottom = max(0, right - text_width - 2 * padding), margin + padding + line_height * len(lines)
    infraction = INFRACTION_COLOUR in (lane_colour, blinker_colour)
    cv2.rectangle(image, (left, margin), (right, bottom), BACKGROUND_COLOUR, -1)
    cv2.rectangle(image, (left, margin), (right, bottom), INFRACTION_COLOUR if infraction else SELECTED_COLOUR, 2)
    for number, (text, colour, scale, thickness) in enumerate(lines, start=1):
        cv2.putText(image, text, (left + padding, margin + number * line_height), FONT, scale, colour, thickness,
                    cv2.LINE_AA)
