"""How a car is cut out of a camera frame for the blinker CNN: its box plus a margin, kept inside the image.

The dataset builder and the real-time check both cut crops with these functions, so the CNN sees the same kind of
crop in use as it was trained on. Padding the crop to the network's input size is the model's job (model.py).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

# Constants
CROP_MARGIN = 0.10  # added on each side, as a share of the box


def with_margin(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    """``box`` (left, top, right, bottom) with CROP_MARGIN added on each side, kept inside a width x height image."""
    left, top, right, bottom = (int(round(value)) for value in box)
    margin_x, margin_y = round((right - left) * CROP_MARGIN), round((bottom - top) * CROP_MARGIN)
    return max(0, left - margin_x), max(0, top - margin_y), min(width, right + margin_x), min(height, bottom + margin_y)


def cut_crop(image: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """The part of ``image`` around a car's ``box``, with the margin (a view, not a copy)."""
    left, top, right, bottom = with_margin(box, image.shape[1], image.shape[0])
    return image[top:bottom, left:right]
