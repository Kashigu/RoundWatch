"""Augmented Reality (AR) overlay for roundabout rule compliance, drawn on the camera image.

- Green corridor: the legal way through the roundabout for the selected vehicle's entry and exit
  (Art. 14.º-A), from the lane map (``LaneRuleEngine.legal_path``)
- Red corridor: the path the vehicle drove, when the lane rules found an infraction
- Optional lane-map layer: every lane of the lane map, as the rules see them
- Azuma AR principle: corridors are drawn only for the selected vehicle, to avoid clutter.

Road shapes are projected with the camera's pose (exact pinhole model,
roundwatch/perception/camera.py) and clipped to what is in front of the camera.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import split

from roundwatch.compliance.lane_map import LaneMap
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.paths import OUTPUT_DIR
from roundwatch.perception.camera import PinholeCamera
from roundwatch.visualization.lane_map_view import draw_lane_map

Point2 = Tuple[float, float]


def _clean_centerline(centerline: Sequence[Sequence[float]], min_step_m: float = 0.5) -> List[Point2]:
    """Deduplicate stationary jitter and smooth small wobbles while keeping endpoints pinned."""
    pts = [
        (float(p[0]), float(p[1]))
        for p in centerline
        if len(p) >= 2 and math.isfinite(p[0]) and math.isfinite(p[1])
    ]
    if len(pts) < 2:
        return []

    dedup: List[Point2] = [pts[0]]
    for p in pts[1:-1]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= min_step_m:
            dedup.append(p)
    if math.hypot(pts[-1][0] - dedup[-1][0], pts[-1][1] - dedup[-1][1]) >= 0.05:
        dedup.append(pts[-1])
    if len(dedup) < 2:
        return []

    # Drop isolated 1-frame spikes that jump out (> 3 m) and immediately back
    if len(dedup) >= 3:
        filtered: List[Point2] = [dedup[0]]
        for i in range(1, len(dedup) - 1):
            a, b, c = filtered[-1], dedup[i], dedup[i + 1]
            if (math.hypot(b[0] - a[0], b[1] - a[1]) > 3.0
                    and math.hypot(c[0] - b[0], c[1] - b[1]) > 3.0
                    and math.hypot(c[0] - a[0], c[1] - a[1]) < 2.5):
                continue
            filtered.append(b)
        filtered.append(dedup[-1])
        dedup = filtered

    smoothed = list(dedup)
    for _ in range(4):
        nxt = [smoothed[0]]
        for i in range(1, len(smoothed) - 1):
            a, b, c = smoothed[i - 1], smoothed[i], smoothed[i + 1]
            if math.hypot(b[0] - a[0], b[1] - a[1]) <= 4.0 and math.hypot(c[0] - b[0], c[1] - b[1]) <= 4.0:
                nxt.append((0.25 * a[0] + 0.5 * b[0] + 0.25 * c[0],
                            0.25 * a[1] + 0.5 * b[1] + 0.25 * c[1]))
            else:
                nxt.append(b)
        nxt.append(smoothed[-1])
        smoothed = nxt
    return smoothed


def _split_holes(poly: Polygon) -> List[Polygon]:
    """Split a polygon with interior holes into simple polygons so cv2.fillPoly never fills holes."""
    if not poly.interiors:
        return [poly]
    pending = [poly]
    simple: List[Polygon] = []
    for _ in range(len(poly.interiors) * 4 + 4):
        if not pending:
            break
        cur = pending.pop()
        if not cur.interiors:
            simple.append(cur)
            continue
        hx, hy = cur.interiors[0].centroid.coords[0]
        minx, miny, maxx, maxy = cur.bounds
        cut = LineString([(minx - 1.0, hy), (maxx + 1.0, hy)])
        pieces = [g for g in split(cur, cut).geoms if isinstance(g, Polygon) and not g.is_empty]
        if len(pieces) <= 1:
            cut = LineString([(hx, miny - 1.0), (hx, maxy + 1.0)])
            pieces = [g for g in split(cur, cut).geoms if isinstance(g, Polygon) and not g.is_empty]
        if len(pieces) <= 1:
            simple.append(cur)
        else:
            pending.extend(pieces)
    simple.extend(pending)
    return simple


class AROverlayEngine:
    """Renders semi-transparent AR corridors, compliance badges, and infraction evidence for one camera."""

    # Color definitions (BGR format for OpenCV)
    COLOR_LEGAL_GREEN = (40, 205, 50)       # Legal corridor
    COLOR_INFRACTION_RED = (40, 40, 235)     # Infraction / prohibited corridor
    COLOR_TRAIL_BLUE = (255, 140, 0)         # Actual vehicle trail
    COLOR_COMPLIANT_BADGE = (30, 180, 40)
    COLOR_VIOLATION_BADGE = (30, 30, 220)
    COLOR_TEXT = (255, 255, 255)

    def __init__(
        self,
        lane_map: LaneMap,
        camera: PinholeCamera,
        corridor_width_m: float = 3.2,
        alpha: float = 0.40,
        show_lane_map: bool = False,
    ) -> None:
        self.lane_map = lane_map
        self.rules = LaneRuleEngine(lane_map)
        self.camera = camera
        self.corridor_width_m = corridor_width_m
        self.alpha = alpha
        self.show_lane_map = show_lane_map
        self._view = camera.in_front(min_depth=1.0)

        # Output directory for infraction evidence
        self.evidence_dir = OUTPUT_DIR / "infractions"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.saved_infractions: set = set()

    # --- corridors ---------------------------------------------------------------------------
    def legal_corridor_road(self, entry_leg: str, exit_leg: str) -> List[Point2]:
        """Centreline of the legal path (CARLA metres) for a vehicle from ``entry_leg`` to ``exit_leg``."""
        return self.rules.legal_path(entry_leg, exit_leg)

    def corridor_polygons(self, centerline: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """A ribbon ``corridor_width_m`` wide around a road-plane centreline, as pixel polygons
        (the part in front of the camera; the image clips the rest)."""
        pts = _clean_centerline(centerline)
        if len(pts) < 2:
            return []
        ribbon = LineString(pts).buffer(self.corridor_width_m / 2.0, cap_style="flat", join_style="round")
        if ribbon.is_empty:
            return []
        if not ribbon.is_valid:
            ribbon = ribbon.buffer(0)
        visible = ribbon.intersection(self._view)
        if visible.is_empty:
            return []

        w, h = self.camera.width, self.camera.height
        img_guard = box(-2.0 * w, -2.0 * h, 3.0 * w, 3.0 * h)
        out: List[np.ndarray] = []
        for part in getattr(visible, "geoms", [visible]):
            if not isinstance(part, Polygon) or part.is_empty:
                continue
            for simple in _split_holes(part):
                uv, depth = self.camera.project(np.asarray(simple.exterior.coords)[:, :2])
                if len(uv) < 3 or not np.isfinite(uv).all() or (depth <= 0.05).any():
                    continue
                if np.abs(uv).max() > 16000:
                    clipped = Polygon(uv).buffer(0).intersection(img_guard)
                    for cp in getattr(clipped, "geoms", [clipped]):
                        if isinstance(cp, Polygon) and not cp.is_empty and len(cp.exterior.coords) >= 4:
                            out.append(np.round(np.asarray(cp.exterior.coords)[:, :2]).astype(np.int32))
                else:
                    out.append(np.round(uv).astype(np.int32))
        return out

    def draw_corridors(self, frame: np.ndarray, result: Dict[str, Any],
                       trajectory: Optional[Sequence[Sequence[float]]] = None) -> np.ndarray:
        """Blend the clicked vehicle's path into ``frame`` (in place; also returned):
        - In progress (incomplete / not exited yet): actual driven path in blue
        - Finished & compliant: actual driven path in green
        - Finished & infraction: legal path it should have taken in green + driven path in red
        """
        features = result.get("features", {})
        entry, exit_ = features.get("entry_leg"), features.get("exit_leg")
        exit_number = features.get("exit_number")
        label = result.get("label")
        executed = trajectory if trajectory is not None else result.get("raw_trajectory", [])
        is_compliant = result.get("is_compliant", True)
        is_final = (not is_compliant) or (
            bool(exit_number) and label not in ("TRANSIT_INCOMPLETE", "INSUFFICIENT_DATA")
        )

        overlay = frame.copy()
        drawn = False
        if not is_final:
            for poly in (self.corridor_polygons(executed) if executed else []):
                cv2.fillPoly(overlay, [poly], self.COLOR_TRAIL_BLUE)
                drawn = True
        elif is_compliant:
            green_polys = self.corridor_polygons(executed) if executed else []
            if not green_polys and entry and exit_ and exit_number:
                green_polys = self.corridor_polygons(self.legal_corridor_road(entry, exit_))
            for poly in green_polys:
                cv2.fillPoly(overlay, [poly], self.COLOR_LEGAL_GREEN)
                drawn = True
        else:
            if entry and exit_ and exit_number:
                for poly in self.corridor_polygons(self.legal_corridor_road(entry, exit_)):
                    cv2.fillPoly(overlay, [poly], self.COLOR_LEGAL_GREEN)
                    drawn = True
            for poly in (self.corridor_polygons(executed) if executed else []):
                cv2.fillPoly(overlay, [poly], self.COLOR_INFRACTION_RED)
                drawn = True
        if drawn:
            cv2.addWeighted(overlay, self.alpha, frame, 1.0 - self.alpha, 0, frame)
        return frame

    def render_overlay(
        self,
        frame: np.ndarray,
        active_tracks: List[Dict[str, Any]],
        compliance_results: Dict[int, Dict[str, Any]],
        selected_track_id: Optional[int] = None,
        frame_idx: int = 0,
        timestamp: float = 0.0,
        selected_trajectory: Optional[Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        """Render complete AR scene: badges, corridors on-demand, and HUD."""
        annotated = frame.copy()
        if self.show_lane_map:
            annotated = draw_lane_map(annotated, self.lane_map, self.camera, alpha=0.25, labels=False)

        # 1. Corridors on demand (Azuma AR principle: only for the selected vehicle)
        if selected_track_id is not None:
            res = compliance_results.get(selected_track_id, {"is_compliant": True, "features": {}})
            traj = selected_trajectory
            if traj is None:
                for trk in active_tracks:
                    if trk.get("track_id", trk.get("id")) == selected_track_id and trk.get("trajectory_road"):
                        traj = trk["trajectory_road"]
                        break
            if traj is not None or selected_track_id in compliance_results:
                self.draw_corridors(annotated, res, trajectory=traj)

        # 2. Render Vehicle Bounding Boxes (Clean Object Detection Mode)
        for trk in active_tracks:
            tid = trk.get("track_id", 0)
            bbox = trk["bbox"]
            conf = trk.get("conf", 0.0)
            cls_name = trk.get("class_name", "car")
            is_selected = (selected_track_id == tid)

            # High-visibility detection styling (Green by default, Cyan if clicked/selected)
            box_color = (0, 230, 70) if not is_selected else (0, 220, 255)
            box_thickness = 3 if is_selected else 2

            # Vehicle Bounding Box
            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), box_color, box_thickness)

            # Label Pill: Vehicle Class + Persistent Tracking ID (e.g., "car #1", "truck #3")
            tag_text = f"{cls_name} #{tid}"

            (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(
                annotated,
                (bbox[0], max(0, bbox[1] - th - 8)),
                (bbox[0] + tw + 8, max(th + 8, bbox[1])),
                box_color,
                -1,
            )
            cv2.putText(
                annotated,
                tag_text,
                (bbox[0] + 4, max(th + 3, bbox[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (10, 10, 10),
                1,
                cv2.LINE_AA,
            )

            # Draw trajectory trail only if vehicle is explicitly clicked by user
            if is_selected:
                trail = trk.get("history_pixels", [])
                for k in range(1, len(trail)):
                    cv2.line(annotated, trail[k - 1], trail[k], self.COLOR_TRAIL_BLUE, 2)

        # 3. HUD System Status Banner (Clean Detection Header)
        cv2.rectangle(annotated, (20, 20), (520, 80), (20, 20, 20), -1)
        cv2.rectangle(annotated, (20, 20), (520, 80), (70, 70, 70), 1)
        cv2.putText(
            annotated,
            f"RoundWatch Surveillance | Frame: {frame_idx:04d} ({timestamp:.2f}s)",
            (35, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2,
        )
        mode_text = f"Detected Vehicles: {len(active_tracks)} | YOLOv8 Detection Mode"
        cv2.putText(
            annotated,
            mode_text,
            (35, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (200, 200, 200),
            1,
        )

        return annotated

    def _save_evidence_snapshot(
        self,
        frame: np.ndarray,
        tid: int,
        trk: Dict[str, Any],
        res: Dict[str, Any],
        timestamp: float,
    ) -> None:
        """Capture and persist timestamped infraction evidence image."""
        snap = frame.copy()
        bbox = trk["bbox"]
        cv2.rectangle(snap, (bbox[0], bbox[1]), (bbox[2], bbox[3]), self.COLOR_INFRACTION_RED, 3)

        citation = res.get("citation", "Infração ao Art. 14.º-A")
        reason = res.get("reason", "Violação de vias de circulação em rotunda.")

        # Overlay evidence banner at bottom
        h, w = snap.shape[:2]
        cv2.rectangle(snap, (0, h - 90), (w, h), (0, 0, 0), -1)
        cv2.putText(
            snap,
            f"[INFRACTION FLAGGED] Vehicle ID: {tid} | Time: {timestamp:.2f}s | {citation}",
            (30, h - 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            snap,
            reason,
            (30, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

        filename = self.evidence_dir / f"infraction_id{tid}_t{int(timestamp*100):05d}.jpg"
        cv2.imwrite(str(filename), snap)
        print(f"[AR Overlay] Infraction evidence recorded: {filename}")

