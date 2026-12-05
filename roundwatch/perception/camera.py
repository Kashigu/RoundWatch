"""Road plane -> camera pixels with the exact pinhole model of a CARLA camera pose.

The inverse of ``pixel_to_road_ray`` (roundwatch/perception/tracker.py): same rotation
convention (R = R_pitch @ R_yaw, camera axes forward / right / up), no homography. Used to draw
the lane map and the AR corridors over the camera image, and later (Phase 4) to make lane
labels for camera frames.

Lightweight on purpose (numpy and shapely only): no ultralytics, cv2 or CARLA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

Vec3 = Tuple[float, float, float]


def _world_to_camera(cam_rot: Sequence[float]) -> np.ndarray:
    pitch, yaw = math.radians(cam_rot[0]), math.radians(cam_rot[1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_yaw = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
    r_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return r_pitch @ r_yaw


@dataclass(frozen=True)
class PinholeCamera:
    """A camera pose (CARLA world metres / degrees) and its image size and horizontal FOV."""

    position: Vec3
    rotation: Vec3              # (pitch, yaw, roll); roll is ignored, as everywhere in the project
    width: int = 1280
    height: int = 720
    fov: float = 90.0

    @classmethod
    def from_pose(cls, pose, width: int = 1280, height: int = 720, fov: float = 90.0) -> "PinholeCamera":
        """From a ``maps.CameraPose`` (or anything with ``position`` and ``rotation``)."""
        return cls(tuple(pose.position), tuple(pose.rotation), width, height, fov)

    @property
    def focal(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.fov / 2.0))

    def project(self, points: np.ndarray | Sequence, ground_z: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) and depth along the optical axis (N,) of world points.

        ``points`` is (N, 2) road points (z = ``ground_z``) or (N, 3). Points with depth <= 0 are
        behind the camera and their pixels are meaningless: clip first (``clip_to_view``).
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.full(len(pts), ground_z)])
        c = (pts - np.asarray(self.position, dtype=np.float64)) @ _world_to_camera(self.rotation).T
        depth = c[:, 0]
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        u = c[:, 1] * self.focal / safe + self.width / 2.0
        v = -c[:, 2] * self.focal / safe + self.height / 2.0
        return np.column_stack([u, v]), depth

    def in_front(self, min_depth: float = 1.0, reach_m: float = 1000.0, ground_z: float = 0.0) -> Polygon:
        """The part of the ground plane at least ``min_depth`` in front of the camera (a large
        half-plane box). Intersect road shapes with it before projecting: what is behind the
        camera would otherwise project mirrored into the image."""
        r = _world_to_camera(self.rotation)
        fwd = r[0]  # camera forward axis in world coordinates
        h = np.hypot(fwd[0], fwd[1])
        if h < 1e-6:  # looking straight down: everything on the ground is in front
            x, y = self.position[0], self.position[1]
            return Polygon([(x - reach_m, y - reach_m), (x + reach_m, y - reach_m),
                            (x + reach_m, y + reach_m), (x - reach_m, y + reach_m)])
        # depth(p) = fwd . (p - cam) >= min_depth on the plane z = ground_z
        # -> along the horizontal forward direction f: s >= (min_depth - fwd_z * dz) / h
        f = np.array([fwd[0], fwd[1]]) / h
        side = np.array([-f[1], f[0]])
        dz = ground_z - self.position[2]
        s0 = (min_depth - fwd[2] * dz) / h
        base = np.array(self.position[:2]) + f * s0
        corners = [base - side * reach_m, base + side * reach_m,
                   base + side * reach_m + f * reach_m, base - side * reach_m + f * reach_m]
        return Polygon([tuple(c) for c in corners])

    def clip_to_view(self, shape: BaseGeometry, min_depth: float = 1.0, ground_z: float = 0.0) -> BaseGeometry:
        return shape.intersection(self.in_front(min_depth, ground_z=ground_z))

    def project_point(self, x: float, y: float, z: float = 0.0) -> Optional[Tuple[float, float]]:
        """One point; None if it is behind the camera or outside the image."""
        (uv,), (depth,) = self.project([(x, y, z)])
        if depth <= 0 or not (0 <= uv[0] < self.width and 0 <= uv[1] < self.height):
            return None
        return float(uv[0]), float(uv[1])
