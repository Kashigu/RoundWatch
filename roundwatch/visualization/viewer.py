"""Interactive Live Desktop Viewer for RoundWatch AR Roundabout Supervision.

Azuma On-Demand AR Principle:
- Plays pre-annotated multi-camera surveillance video with persistent vehicle IDs (#1..#10).
- Pure native video playback speed: completely smooth and lag-free.
- Corridor lines (Green Legal Corridor, Red Infraction Corridor, Blue Trail) appear
  ONLY when a vehicle is clicked.
- Clicking empty space or pressing 'C' deselects the vehicle and hides all corridor lines.

Playback Controls:
  SPACEBAR       : Pause / Resume playback
  LEFT / RIGHT   : Step backward / forward 10 frames
  TIMELINE SLIDER: Scrub to any frame instantly
  MOUSE CLICK    : Click any vehicle to inspect its Highway Code corridor & telemetry
  C              : Clear selection (hide all corridor lines)
  L              : Show / hide the lane map
  R              : Restart playback from frame 0
  Q / ESC        : Exit viewer

Corridors come from the lane map of ``--map`` (the map the video was recorded on) and the
verdicts in ``compliance_results.json``; they are projected with the map's camera poses.

Usage:
    python -m roundwatch.visualization.viewer
    python -m roundwatch.visualization.viewer --map roundabout_2lane --output-dir work/output/quick
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


from roundwatch.compliance.lane_map import load_lane_map
from roundwatch.paths import OUTPUT_DIR, RECORDINGS_DIR
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import MAPS, get_map
from roundwatch.visualization.ar_overlay import AROverlayEngine
from roundwatch.visualization.lane_map_view import draw_lane_map


def vehicle_at(tracks: Dict[int, Dict[str, Any]], frame_idx: int, x: float, y: float,
               margin: int = 25) -> Optional[int]:
    """Track id whose box (``history_bboxes`` in tracks.json, video pixels) is under (x, y) in
    ``frame_idx``, within ``margin`` px; the nearest box centre wins. None if no box is there."""
    best, best_d = None, float("inf")
    for tid, tdata in tracks.items():
        ff, lf = tdata.get("first_frame", 0), tdata.get("last_frame", 0)
        bboxes = tdata.get("history_bboxes", [])
        if not ff <= frame_idx <= lf or frame_idx - ff >= len(bboxes):
            continue
        x1, y1, x2, y2 = bboxes[frame_idx - ff]
        if x2 <= x1 or y2 <= y1:
            continue  # not seen yet in this track (placeholder box)
        if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
            d = (x - (x1 + x2) / 2.0) ** 2 + (y - (y1 + y2) / 2.0) ** 2
            if d < best_d:
                best, best_d = tid, d
    return best


def launch_viewer(
    raw_video_path: str = str(OUTPUT_DIR / "roundwatch_ar_annotated.mp4"),
    compliance_path: str = str(OUTPUT_DIR / "compliance_results.json"),
    tracks_path: str = str(OUTPUT_DIR / "tracks.json"),
    map_name: str = "town03",
) -> None:
    v_path = Path(raw_video_path)
    if not v_path.exists():
        fallback = RECORDINGS_DIR / "carla_sumo_roundabout.mp4"
        if fallback.exists():
            v_path = fallback
        else:
            print(f"Error: Neither {raw_video_path} nor fallback video exists.")
            return

    cap = cv2.VideoCapture(str(v_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    is_pre_annotated = "annotated" in str(v_path).lower()

    is_dual = (width > 1920)
    pane_w = width // 2 if is_dual else width

    # AR engines: one per camera pane, projecting the lane map's corridors with the camera pose
    spec = get_map(map_name)
    lane_map = load_lane_map(map_name)
    ar_engine_south = AROverlayEngine(lane_map, PinholeCamera.from_pose(spec.cam_south, pane_w, height), alpha=0.45)
    ar_engine_north = AROverlayEngine(lane_map, PinholeCamera.from_pose(spec.cam_north, pane_w, height), alpha=0.45)
    show_lane_map = False
    win_w = 1600 if is_dual else 1280
    win_h = 450 if is_dual else 720

    # Load pre-analyzed tracks and compliance metadata
    compliance_data: Dict[int, Dict[str, Any]] = {}
    if Path(compliance_path).exists():
        with open(compliance_path, "r", encoding="utf-8") as f:
            raw_comp = json.load(f)
            for k, v in raw_comp.items():
                try:
                    compliance_data[int(k)] = v
                except ValueError:
                    pass

    tracks_data: Dict[int, Dict[str, Any]] = {}
    if Path(tracks_path).exists():
        with open(tracks_path, "r", encoding="utf-8") as f:
            raw_trk = json.load(f)
            for k, v in raw_trk.items():
                try:
                    tracks_data[int(k)] = v
                except ValueError:
                    pass

    window_name = "RoundWatch AR: Real-Time Roundabout Supervision"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, win_w, win_h)

    # Pre-index tracks by frame for instant O(1) retrieval
    tracks_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for tid, tdata in tracks_data.items():
        ff = tdata.get("first_frame", 0)
        lf = tdata.get("last_frame", 0)
        cls_name = tdata.get("class_name", "car")
        conf_val = tdata.get("conf", 0.0)
        bboxes = tdata.get("history_bboxes", [])
        hist_px = tdata.get("history_pixels", [])
        for f in range(ff, lf + 1):
            offset = f - ff
            if offset < len(bboxes):
                if f not in tracks_by_frame:
                    tracks_by_frame[f] = []
                tracks_by_frame[f].append({
                    "track_id": tid,
                    "class_name": cls_name,
                    "conf": conf_val,
                    "bbox": bboxes[offset],
                    "history_pixels": hist_px[: offset + 1],
                })

    current_frame_idx = 0
    is_paused = False
    selected_veh_id: Optional[int] = None
    updating_trackbar = False

    def on_trackbar(val: int) -> None:
        nonlocal current_frame_idx, updating_trackbar
        if updating_trackbar:
            return
        current_frame_idx = val
        cap.set(cv2.CAP_PROP_POS_FRAMES, val)

    cv2.createTrackbar("Timeline", window_name, 0, max(0, total_frames - 1), on_trackbar)

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal selected_veh_id
        if event == cv2.EVENT_LBUTTONDOWN:
            # OpenCV already gives (x, y) in video pixels, whatever the window size
            clicked_id = vehicle_at(tracks_data, current_frame_idx, x, y)
            if clicked_id is not None:
                if selected_veh_id == clicked_id:
                    selected_veh_id = None
                    print(f"[Viewer] Deselected Vehicle #{clicked_id}")
                else:
                    selected_veh_id = clicked_id
                    verdict = compliance_data.get(clicked_id, {})
                    print(f"[Viewer] Selected vehicle #{clicked_id}: {verdict.get('label', 'not judged')}")
                    traj = tracks_data.get(clicked_id, {}).get("trajectory_road", [])
                    if len(traj) < 2 and not verdict.get("features", {}).get("exit_number"):
                        print("         (no path recorded yet)")
            else:
                selected_veh_id = None
                print(f"[Viewer] No vehicle at ({x}, {y}) in frame {current_frame_idx}: selection cleared")

    cv2.setMouseCallback(window_name, on_mouse)

    print("=" * 65)
    print("ROUNDWATCH INTERACTIVE DESKTOP VIEWER RUNNING")
    print("=" * 65)
    print("Controls:")
    print("  CLICK VEHICLE : On-Demand AR Corridor & Highway Code Telemetry")
    print("  CLICK EMPTY/C : Clear selection")
    print("  SPACEBAR      : Pause / Resume playback")
    print("  LEFT / RIGHT  : Step backward / forward 10 frames")
    print("  R             : Restart from frame 0")
    print("  Q / ESC       : Quit viewer")
    print("=" * 65)

    target_delay_s = 1.0 / fps

    while True:
        t_frame_start = time.time()
        if not is_paused:
            ret, frame = cap.read()
            if not ret:
                current_frame_idx = 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            current_frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if current_frame_idx % 5 == 0:
                updating_trackbar = True
                cv2.setTrackbarPos("Timeline", window_name, current_frame_idx)
                updating_trackbar = False
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

        timestamp = current_frame_idx / fps
        active_tracks = tracks_by_frame.get(current_frame_idx, [])

        # Display Frame: If pre-annotated and no selection, use directly for max 60+ FPS smoothness
        if is_pre_annotated and selected_veh_id is None and not show_lane_map:
            annotated = frame
        else:
            annotated = frame.copy()
            panes = [(ar_engine_south, 0), (ar_engine_north, pane_w)] if is_dual else [(ar_engine_south, 0)]
            for engine, x0 in panes:
                pane = annotated[:, x0:x0 + pane_w]
                if show_lane_map:
                    pane[:] = draw_lane_map(pane, lane_map, engine.camera, alpha=0.25, labels=False)
                if selected_veh_id is not None:
                    traj = tracks_data.get(selected_veh_id, {}).get("trajectory_road", [])
                    verdict = compliance_data.get(selected_veh_id, {"is_compliant": True, "features": {}})
                    engine.draw_corridors(pane, verdict, [p[:2] for p in traj])
            if selected_veh_id is not None:
                # Highlight selected vehicle with cyan box
                for trk in active_tracks:
                    if trk["track_id"] == selected_veh_id:
                        bx = trk["bbox"]
                        cv2.rectangle(annotated, (bx[0], bx[1]), (bx[2], bx[3]), (0, 220, 255), 3)

        # Selected Vehicle Telemetry HUD Card
        if selected_veh_id is not None:
            trk_info = tracks_data.get(selected_veh_id, {})
            cls_name = trk_info.get("class_name", "car")
            panel_color = (0, 220, 255)  # Cyan
            cv2.rectangle(annotated, (width - 660, 20), (width - 20, 130), (15, 15, 15), -1)
            cv2.rectangle(annotated, (width - 660, 20), (width - 20, 130), panel_color, 2)

            cv2.putText(
                annotated,
                f"TRACKED VEHICLE #{selected_veh_id} ({cls_name.upper()})",
                (width - 640, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                panel_color,
                2,
            )
            cv2.putText(
                annotated,
                f"Identity: Persistent Across South & North Cameras",
                (width - 640, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 230, 230),
                1,
            )
            verdict = compliance_data.get(selected_veh_id, {})
            exit_n = verdict.get("features", {}).get("exit_number")
            cv2.putText(
                annotated,
                f"{verdict.get('label', 'not judged')}" + (f" | exit {exit_n}" if exit_n else ""),
                (width - 640, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (180, 180, 180),
                1,
            )

        # Bottom HUD Controls Status Bar
        status_text = (
            f"Frame: {current_frame_idx:03d}/{total_frames} ({timestamp:.2f}s) | "
            f"{'PAUSED' if is_paused else 'PLAYING'} | "
            f"Active: {len(active_tracks)} | "
            f"Selected: {f'ID #{selected_veh_id}' if selected_veh_id else 'None (Click car to select)'} | "
            f"Space=Pause, Left/Right=Seek, C=Clear, Q=Quit"
        )
        cv2.rectangle(annotated, (0, height - 38), (width, height), (15, 15, 15), -1)
        cv2.putText(
            annotated,
            status_text,
            (20, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (0, 255, 255) if selected_veh_id else (200, 200, 200),
            1,
        )

        cv2.imshow(window_name, annotated)

        # Smooth dynamic frame pacing
        compute_elapsed = time.time() - t_frame_start
        wait_ms = max(1, int((target_delay_s - compute_elapsed) * 1000)) if not is_paused else 25

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == 32:
            is_paused = not is_paused
        elif key in (ord("d"), 83, 2555904):
            current_frame_idx = min(total_frames - 1, current_frame_idx + 10)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            updating_trackbar = True
            cv2.setTrackbarPos("Timeline", window_name, current_frame_idx)
            updating_trackbar = False
        elif key in (ord("a"), 81, 2424832):
            current_frame_idx = max(0, current_frame_idx - 10)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            updating_trackbar = True
            cv2.setTrackbarPos("Timeline", window_name, current_frame_idx)
            updating_trackbar = False
        elif key in (ord("l"), ord("L")):
            show_lane_map = not show_lane_map
        elif key in (ord("c"), ord("C")):
            selected_veh_id = None
            print("[Viewer] Selection cleared.")
        elif key in (ord("r"), ord("R")):
            current_frame_idx = 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            updating_trackbar = True
            cv2.setTrackbarPos("Timeline", window_name, 0)
            updating_trackbar = False

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="RoundWatch AR desktop viewer for a pipeline run")
    ap.add_argument("--map", default="town03", choices=sorted(MAPS), help="map the video was recorded on")
    ap.add_argument("--output-dir", default=str(OUTPUT_DIR), help="pipeline output folder (default: %(default)s)")
    ap.add_argument("--video", help="video to play (default: <output-dir>/roundwatch_ar_annotated.mp4)")
    args = ap.parse_args()
    out = Path(args.output_dir)
    launch_viewer(raw_video_path=args.video or str(out / "roundwatch_ar_annotated.mp4"),
                  compliance_path=str(out / "compliance_results.json"), tracks_path=str(out / "tracks.json"),
                  map_name=args.map)


if __name__ == "__main__":
    main()
