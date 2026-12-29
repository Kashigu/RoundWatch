"""Draws the blinker check's verdicts on the camera frames: a label under each car that changed lane."""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED

# Constants
SHOW_FRAMES = 100  # how long a verdict stays on its car (5 s at 20 FPS)
LABELS = {SIGNALLED: ("SIGNALLED", (60, 170, 0)), NOT_SIGNALLED: ("NO BLINKER", (30, 30, 220)),
          CANNOT_TELL: ("BLINKER: CAN'T TELL", (110, 110, 110))}  # text, BGR background
TEXT_COLOUR = (255, 255, 255)
FONT, FONT_SCALE, FONT_THICKNESS, PADDING_PX = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2, 5


class BlinkerOverlay:
    def __init__(self, show_frames: int = SHOW_FRAMES) -> None:
        self.show_frames = show_frames
        self._latest: dict[int, tuple[int, str]] = {}  # vehicle id -> (frame it was judged, answer)

    def add(self, verdicts: Sequence) -> None:
        """``verdicts``: what BlinkerChecker.update returned for this frame."""
        for verdict in verdicts:
            self._latest[verdict.change.vehicle_id] = (verdict.change.confirmed_frame, verdict.answer)

    def draw(self, image: np.ndarray, frame: int, vehicles: Sequence[Mapping], box_key: str) -> None:
        """Label the cars in ``image`` (changed in place); ``box_key``: "active_s" or "active_n"."""
        for vehicle in vehicles:
            judged_frame, answer = self._latest.get(vehicle["id"], (None, None))
            box = vehicle[box_key]
            if judged_frame is None or box is None or frame - judged_frame >= self.show_frames:
                continue
            text, colour = LABELS[answer]
            (width, height), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
            left = min(max(0, int(box[0])), max(0, image.shape[1] - width - 2 * PADDING_PX))
            top = min(int(box[3]), image.shape[0] - height - 2 * PADDING_PX)
            cv2.rectangle(image, (left, top), (left + width + 2 * PADDING_PX, top + height + 2 * PADDING_PX), colour, -1)
            cv2.putText(image, text, (left + PADDING_PX, top + height + PADDING_PX), FONT, FONT_SCALE, TEXT_COLOUR,
                        FONT_THICKNESS, cv2.LINE_AA)
