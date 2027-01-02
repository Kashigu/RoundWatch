"""Still image of an infraction for the Android app: one camera frame with the vehicle's box, the path it
drove in red, the legal path in green and which camera took it.

Used by the live feed (roundwatch/app_feed.py) and by the sample builder (tools/make_app_sample.py).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from roundwatch.perception.camera import PinholeCamera

RED, GREEN = (40, 40, 230), (80, 200, 80)  # BGR
SNAPSHOT_SIZE = (1280, 720)
SMOOTH_FRAMES = 10  # positions averaged on each side of a driven path's point (0.5 s at 20 FPS)


def smooth_path(path: Sequence[Tuple[float, float]], reach: int = SMOOTH_FRAMES) -> np.ndarray:
    """A driven path without the tracker's jitter, for drawing only: verdicts use the original positions.

    Each point becomes the mean of its neighbours, ``reach`` on each side; fewer near the ends, which stay put.
    """
    points = np.asarray(path, dtype=float).reshape(-1, 2)
    last = len(points) - 1
    reaches = [min(reach, i, last - i) for i in range(len(points))]
    return np.array([points[i - r:i + r + 1].mean(axis=0) for i, r in enumerate(reaches)]).reshape(-1, 2)


def draw_path(image: np.ndarray, camera: PinholeCamera, path: Sequence[Tuple[float, float]], color,
              width: int) -> None:
    """Draw a road-plane path (CARLA metres) on the camera image, skipping what is behind the camera."""
    if len(path) < 2:
        return
    pixels, depth = camera.project(np.asarray(path, dtype=float))
    for a, b, da, db in zip(pixels, pixels[1:], depth, depth[1:]):
        if min(da, db) > 1.0 and max(np.abs(a).max(), np.abs(b).max()) < 10_000:
            cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), color, width, cv2.LINE_AA)


def render_snapshot(image: np.ndarray, camera: PinholeCamera, driven: Sequence[Tuple[float, float]],
                    legal: Sequence[Tuple[float, float]], box: Optional[Sequence[float]], camera_number: int,
                    ) -> np.ndarray:
    """The frame with the paths, the box and a "CAM n" label, resized to SNAPSHOT_SIZE. ``camera`` must
    match the frame's size."""
    out = image.copy()
    width = max(3, round(out.shape[1] / 320))
    draw_path(out, camera, legal, GREEN, width + 2)
    draw_path(out, camera, smooth_path(driven), RED, width)
    if box is not None:
        cv2.rectangle(out, tuple(map(int, box[:2])), tuple(map(int, box[2:4])), RED, width)
    out = cv2.resize(out, SNAPSHOT_SIZE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (118, 38), (30, 30, 30), -1)
    cv2.putText(out, f"CAM {camera_number}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                cv2.LINE_AA)
    return out


def fully_visible(box: Sequence[float], width: int, height: int, margin: int = 20) -> bool:
    """The box is clear of the image edges, so the car is not cut off."""
    return box[0] >= margin and box[1] >= margin and box[2] <= width - margin and box[3] <= height - margin


def encode_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()
