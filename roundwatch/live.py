"""Watch CARLA + SUMO Co-Simulation Live in a Real-Time Desktop Window.

Runs the synchronized co-simulation indefinitely (or until Q/Esc is pressed),
rendering the overhead camera feed directly into an interactive desktop window
with real-time YOLO vehicle detection and Azuma AR corridors, and a label on every car that changes lane
saying whether it signalled (roundwatch/blinkers/checker.py). Click a car for its path and a card with both verdicts.

The simulation waits for each frame to be processed, so on a slow GPU the traffic runs in slow motion: no
frames are skipped. The blinker CNN was trained on 1920x1080 images and CARLA's Epic quality; at other settings
its answers have not been measured.

Usage:
    python -m roundwatch.live --map roundabout_2lane
    python -m roundwatch.live --map roundabout_2lane --sumo-cfg <recording>/traffic_on/scenario.sumocfg
    python -m roundwatch.live --map roundabout_2lane --no-window --save-video work/output/live.mp4 --seconds 60
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from roundwatch.simulator_paths import CARLA_ROOT  # must come before the simulator imports
import carla
from sumo_integration.bridge_helper import BridgeHelper
from sumo_integration.carla_simulation import CarlaSimulation
from sumo_integration.sumo_simulation import SumoSimulation

from roundwatch.app_feed import DEFAULT_PORT, LiveAppFeed
from roundwatch.blinkers.checker import load_checker
from roundwatch.blinkers.rule import RING_EXIT
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.perception.camera import PinholeCamera
from roundwatch.perception.detector import VehicleDetector
from roundwatch.perception.tracker import DynamicMultiCameraTracker
from roundwatch.simulation.camera_rig import CameraRig
from roundwatch.simulation.conditions import make_weather, needs_headlights
from roundwatch.simulation.maps import dress_world, get_map, load_carla_world
from roundwatch.simulation.record_dataset import (_move_vehicles, _read_uses_blinker, _remove_finished_vehicles,
                                                  _show_sumo_lights, _spawn_new_vehicles)
from roundwatch.simulation.vehicle_lights import CARLA_HEADLIGHTS
from roundwatch.visualization.ar_overlay import AROverlayEngine
from roundwatch.visualization.blinker_overlay import BlinkerOverlay
from roundwatch.visualization.vehicle_card import draw_vehicle_card

IMAGE_WIDTH, IMAGE_HEIGHT = 1920, 1080  # per camera; the blinker CNN needs the size it was trained on
CARLA_OPTIONS = ["-carla-server", "-quality-level=Epic", "-nosound", "-windowed", "-ResX=800", "-ResY=600"]


def ensure_carla_running() -> None:
    """Auto-launch CARLA server if not already responding on port 2000."""
    import socket
    import subprocess
    try:
        s = socket.create_connection(("127.0.0.1", 2000), timeout=1.0)
        s.close()
        return
    except Exception:
        pass

    print("[Live Monitor] CARLA server not detected on port 2000. Launching CARLA...")
    carla_dir = str(CARLA_ROOT)
    if sys.platform == "win32":
        detached, new_group = 0x00000008, 0x00000200
        subprocess.Popen([os.path.join(carla_dir, "CarlaUE4.exe"), *CARLA_OPTIONS], cwd=carla_dir,
                         creationflags=detached | new_group, close_fds=True)
    else:
        off_screen = [] if os.environ.get("DISPLAY") else ["-RenderOffScreen"]
        subprocess.Popen([os.path.join(carla_dir, "CarlaUE4.sh"), *CARLA_OPTIONS, *off_screen], cwd=carla_dir,
                         start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for i in range(30):
        time.sleep(1.0)
        try:
            s = socket.create_connection(("127.0.0.1", 2000), timeout=1.0)
            s.close()
            print(f"[Live Monitor] CARLA server ready after {i+1}s!")
            return
        except Exception:
            pass
    print("[Live Monitor] Warning: CARLA server took longer than 30s to respond.")


def run_live_watch(
    map_name: str = "town03",
    fps: int = 20,
    sumo_cfg: Optional[str] = None,
    weather_name: str = "ClearNoon",
    blinker_weights: Optional[str] = None,
    show_window: bool = True,
    save_video: Optional[str] = None,
    seconds: Optional[float] = None,
    app_port: int = DEFAULT_PORT,
    app_host: str = "127.0.0.1",
) -> list:
    """Run until Q/Esc (or for ``seconds``); returns the blinker verdicts."""
    dt = 1.0 / fps
    spec = get_map(map_name)
    sumo_cfg = sumo_cfg or spec.sumo_cfg
    print("=" * 65)
    print("STARTING LIVE CARLA + SUMO ROUNDABOUT MONITOR")
    print("=" * 65)

    ensure_carla_running()

    # 1. Connect to CARLA
    print(f"[Live Monitor] Connecting to CARLA - map '{spec.name}': {spec.description}")
    init_client = carla.Client("127.0.0.1", 2000)
    init_client.set_timeout(60.0)
    load_carla_world(init_client, spec)
    time.sleep(3.0)

    carla_sim = CarlaSimulation("127.0.0.1", 2000, dt)
    world = carla_sim.world
    scenery = dress_world(init_client, world, spec)
    if scenery is not None:
        print(f"[scenery] {len(scenery.actors)} props spawned (buildings, markings, islands)")

    # Strictly purge any orphan/stale vehicles from previous runs
    print("[Live Monitor] Purging any stale vehicles from CARLA world...")
    world.tick()
    stale_vehicles = world.get_actors().filter("*vehicle*")
    for a in stale_vehicles:
        try:
            a.destroy()
        except Exception:
            pass
    world.tick()

    weather = make_weather(weather_name)
    world.set_weather(weather)
    headlights = needs_headlights(weather)

    # 2. Start SUMO
    print("[Live Monitor] Starting SUMO traffic manager...")
    sumo_sim = SumoSimulation(
        cfg_file=os.path.abspath(sumo_cfg),
        step_length=dt,
        host=None,
        port=None,
        sumo_gui=False,
        client_order=1,
    )

    BridgeHelper.blueprint_library = world.get_blueprint_library()
    BridgeHelper.offset = sumo_sim.get_net_offset()

    # 3. Mount Dual Cameras (South & North poles, poses defined per map in roundwatch/simulation/maps.py)
    cam_pos_south, cam_rot_south = spec.cam_south.position, spec.cam_south.rotation
    cam_pos_north, cam_rot_north = spec.cam_north.position, spec.cam_north.rotation

    camera_rig_south = CameraRig(world, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT), fov=90.0)
    camera_rig_south.spawn_camera(cam_pos_south, cam_rot_south)

    camera_rig_north = CameraRig(world, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT), fov=90.0)
    camera_rig_north.spawn_camera(cam_pos_north, cam_rot_north)

    # 4. Perception & Unified Dual-Camera Tracking Engine
    # YOLO11s + BoT-SORT per camera (one instance each: BoT-SORT state is per stream).
    detector_s = VehicleDetector(model_name="yolo11s.pt", confidence_thresh=0.25, device="cuda:0")
    detector_n = VehicleDetector(model_name="yolo11s.pt", confidence_thresh=0.25, device="cuda:0")
    tracker = DynamicMultiCameraTracker(
        cam_pos_south, cam_rot_south,
        cam_pos_north, cam_rot_north,
        max_age_frames=int(round(2.0 * fps)),
        min_hits=2,
        roi_center=spec.tracking_roi[0],
        roi_radius=spec.tracking_roi[1],
        min_confirm_disp_m=1.8,
    )
    judge_every = max(1, int(round(0.5 * fps)))
    rules = LaneRuleEngine.for_map(spec.name)  # lane-rule verdicts (3 classes; cutoffs out of scope)
    blinker_checker = load_checker(spec.name, blinker_weights)  # None without weights
    blinker_overlay = BlinkerOverlay()
    blinker_verdicts: list = []
    # AR corridors from the lane map, projected with each camera's pose ('L' toggles the lane-map layer)
    lens_south = PinholeCamera.from_pose(spec.cam_south, IMAGE_WIDTH, IMAGE_HEIGHT, 90.0)
    lens_north = PinholeCamera.from_pose(spec.cam_north, IMAGE_WIDTH, IMAGE_HEIGHT, 90.0)
    ar_engine_south = AROverlayEngine(rules.lane_map, lens_south)
    ar_engine_north = AROverlayEngine(rules.lane_map, lens_north)
    # Final verdicts, blinker answers and an image of each infraction for the Android app, over HTTP
    app_feed = LiveAppFeed(rules, spec.name, {1: lens_south, 2: lens_north},
                           (spec.cam_south.position, spec.cam_north.position), fps, port=app_port, host=app_host)
    if app_port:
        print(f"[app feed] serving on port {app_port}; phone on USB: adb reverse tcp:{app_port} tcp:{app_port}")

    # Window setup: side-by-side dual camera composite, scaled to the window
    window_name = "RoundWatch: Dual-Camera Live CARLA + SUMO Supervision (South & North Poles)"
    if show_window:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1600, 450)
    video_writer = None
    if save_video:
        os.makedirs(os.path.dirname(os.path.abspath(save_video)), exist_ok=True)
        video_writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * IMAGE_WIDTH, IMAGE_HEIGHT))

    sumo2carla_ids: dict = {}
    uses_blinker: dict = {}  # sumo id -> whether the car shows its blinkers
    light_bits_sent: dict = {}  # carla id -> last light bits sent to CARLA
    base_light_bits = CARLA_HEADLIGHTS if headlights else 0
    accumulated_tracks: dict = {}
    compliance_results: dict = {}
    step = 0
    selected_id: Optional[int] = None
    last_active_tracks: List[Dict[str, Any]] = []
    last_pane_w = IMAGE_WIDTH

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal selected_id
        if event == cv2.EVENT_LBUTTONDOWN:
            vx, vy = x, y  # OpenCV already gives video pixels, whatever the window size
            clicked = None
            best_d = float("inf")
            for trk in last_active_tracks:
                tid = trk["id"]
                boxes = []
                if trk.get("active_s"):
                    boxes.append(trk["active_s"])
                if trk.get("active_n"):
                    bx = trk["active_n"]
                    boxes.append((bx[0] + last_pane_w, bx[1], bx[2] + last_pane_w, bx[3]))
                for bx in boxes:
                    if (bx[0] - 25 <= vx <= bx[2] + 25) and (bx[1] - 25 <= vy <= bx[3] + 25):
                        d = (vx - (bx[0] + bx[2]) / 2.0) ** 2 + (vy - (bx[1] + bx[3]) / 2.0) ** 2
                        if d < best_d:
                            clicked, best_d = tid, d
            if clicked is not None:
                selected_id = None if selected_id == clicked else clicked
            else:
                selected_id = None

    if show_window:
        cv2.setMouseCallback(window_name, on_mouse)

    print("\n[Live Monitor] UNIFIED DUAL-CAMERA LIVE STREAM ACTIVE! Press 'q' or 'ESC' in window to stop, 'L' to show the lane map.")

    try:
        while seconds is None or step < seconds * fps:
            t_start = time.time()
            timestamp = step * dt

            # Advance simulators
            sumo_sim.tick()
            carla_sim.tick()

            # Sync vehicles, with SUMO's blinkers and brake lights
            sumo2carla_ids = _spawn_new_vehicles(sumo_sim, carla_sim, world, sumo2carla_ids, headlights)
            sumo2carla_ids = _remove_finished_vehicles(sumo_sim, carla_sim, sumo2carla_ids)
            _move_vehicles(sumo_sim, carla_sim, sumo2carla_ids)
            uses_blinker = _read_uses_blinker(uses_blinker, sumo2carla_ids)
            light_bits_sent = _show_sumo_lights(sumo_sim, world, sumo2carla_ids, uses_blinker, base_light_bits,
                                                light_bits_sent)

            # Retrieve frames from both cameras
            frame_s = camera_rig_south.latest_frame
            frame_n = camera_rig_north.latest_frame
            if frame_s is None or frame_n is None:
                continue

            pane_w = frame_s.shape[1]
            height = frame_s.shape[0]
            last_pane_w = pane_w

            # 1. YOLO detection + BoT-SORT tracking per camera
            tracks_s_local = detector_s.track(frame_s)
            tracks_n_local = detector_n.track(frame_n)

            # 2. Road-plane fusion of the per-camera BoT-SORT IDs into one global ID per vehicle
            active_tracks = tracker.update(
                tracks_s=tracks_s_local,
                tracks_n=tracks_n_local,
                frame_idx=step,
                dt=dt,
                pane_w=pane_w,
                height=height,
            )
            last_active_tracks = active_tracks

            if blinker_checker is not None:
                new_verdicts = blinker_checker.update(step, {"south": frame_s, "north": frame_n}, active_tracks)
                blinker_verdicts += new_verdicts
                blinker_overlay.add(new_verdicts)
                for verdict in new_verdicts:
                    app_feed.add_blinker(verdict.as_dict(fps))
                    move = ("left the ring" if verdict.change.kind == RING_EXIT
                            else f"changed lane ({verdict.change.direction})")
                    print(f"[Live Monitor] {timestamp:6.1f} s  vehicle {verdict.change.vehicle_id} {move}: "
                          f"{verdict.answer}")

            # 3. Update trajectories and compliance
            for trk in active_tracks:
                tid = trk["id"]
                rx, ry = trk["road"][0], trk["road"][1]

                if tid not in accumulated_tracks:
                    accumulated_tracks[tid] = []
                accumulated_tracks[tid].append((rx, ry, timestamp))

                # Re-judge every ~0.5 s (or every 5 frames for the clicked car so blue flips right at exit)
                n_pts = len(accumulated_tracks[tid])
                interval = 5 if tid == selected_id else judge_every
                if n_pts >= 5 and (tid not in compliance_results or n_pts % interval == 0):
                    pts = [(pt[0], pt[1]) for pt in accumulated_tracks[tid]]
                    res = rules.verdict(pts)
                    res["raw_trajectory"] = accumulated_tracks[tid]
                    compliance_results[tid] = res

            app_feed.update(step, {1: frame_s, 2: frame_n}, active_tracks, compliance_results, accumulated_tracks)

            selected_traj = accumulated_tracks.get(selected_id) if selected_id is not None else None
            if selected_id is not None and selected_id in compliance_results and selected_traj is not None:
                compliance_results[selected_id]["raw_trajectory"] = selected_traj

            # 4. Prepare active tracks for South & North AR overlay engines
            tracks_s = []
            tracks_n = []
            for trk in active_tracks:
                tid = trk["id"]
                cls_name = trk.get("class_name", "car")
                conf = trk.get("conf", 0.8)

                if trk.get("active_s") is not None:
                    tracks_s.append({
                        "track_id": tid,
                        "id": tid,
                        "bbox": trk["active_s"],
                        "class_name": cls_name,
                        "conf": conf,
                        "history_pixels": [],
                    })
                if trk.get("active_n") is not None:
                    tracks_n.append({
                        "track_id": tid,
                        "id": tid,
                        "bbox": trk["active_n"],
                        "class_name": cls_name,
                        "conf": conf,
                        "history_pixels": [],
                    })

            annotated_s = ar_engine_south.render_overlay(
                frame=frame_s,
                active_tracks=tracks_s,
                compliance_results=compliance_results,
                selected_track_id=selected_id,
                frame_idx=step,
                timestamp=timestamp,
                selected_trajectory=selected_traj,
            )
            annotated_n = ar_engine_north.render_overlay(
                frame=frame_n,
                active_tracks=tracks_n,
                compliance_results=compliance_results,
                selected_track_id=selected_id,
                frame_idx=step,
                timestamp=timestamp,
                selected_trajectory=selected_traj,
            )

            blinker_overlay.draw(annotated_s, step, active_tracks, "active_s")
            blinker_overlay.draw(annotated_n, step, active_tracks, "active_n")

            # Watermark panes with unified tracking information
            cv2.putText(annotated_s, "CAM 1: SOUTH POLE (Splitter Island)", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(annotated_n, "CAM 2: NORTH POLE (Splitter Island)", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            # The same view, with the infractors' paths, for the Android app's live video
            app_feed.stream(step, {1: annotated_s, 2: annotated_n}, active_tracks, compliance_results,
                            accumulated_tracks)

            # Combine both annotated camera views side-by-side
            annotated_composite = np.hstack([annotated_s, annotated_n])

            # Draw divider line between cameras
            cv2.line(annotated_composite, (pane_w, 0), (pane_w, height), (255, 255, 255), 2)

            if selected_id is not None:
                lane_changes = None if blinker_checker is None else [
                    verdict.as_dict(fps) for verdict in blinker_verdicts if verdict.change.vehicle_id == selected_id]
                class_name = next((trk["class_name"] for trk in active_tracks if trk["id"] == selected_id), "car")
                draw_vehicle_card(annotated_composite, selected_id, class_name,
                                  compliance_results.get(selected_id, {}), lane_changes)

            # Header Status Banner
            cv2.rectangle(annotated_composite, (20, height - 70), (700, height - 20), (20, 20, 20), -1)
            cv2.rectangle(annotated_composite, (20, height - 70), (700, height - 20), (70, 70, 70), 1)
            cv2.putText(
                annotated_composite,
                f"Unified Dual-Camera Tracking | Active: {len(active_tracks)} | Dynamic IDs: {tracker.next_id - 1}",
                (35, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 200),
                2,
            )

            if video_writer is not None:
                video_writer.write(annotated_composite)
            key = 0xFF  # no key pressed
            if show_window:
                cv2.imshow(window_name, annotated_composite)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("l"), ord("L")):
                for engine in (ar_engine_south, ar_engine_north):
                    engine.show_lane_map = not engine.show_lane_map
            elif key in (ord("c"), ord("C")):
                selected_id = None

            step += 1
            # Maintain 20 FPS real-time clock
            time_taken = time.time() - t_start
            sleep_needed = max(0.001, dt - time_taken)
            time.sleep(sleep_needed)

    finally:
        print("[Live Monitor] Shutting down simulation...")
        if show_window:
            cv2.destroyAllWindows()
        if video_writer is not None:
            video_writer.release()
        app_feed.close()
        camera_rig_south.destroy()
        camera_rig_north.destroy()
        carla_sim.close()
        sumo_sim.close()
        print("[Live Monitor] Stopped cleanly.")
    return blinker_verdicts


if __name__ == "__main__":
    import argparse

    from roundwatch.simulation.maps import MAPS

    parser = argparse.ArgumentParser(description="Live CARLA + SUMO roundabout monitor")
    parser.add_argument("--map", default="town03", choices=sorted(MAPS), help="roundabout scenario to co-simulate")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--sumo-cfg", default=None, help="other traffic than the map's own, e.g. a recording's "
                                                         "traffic_on/scenario.sumocfg")
    parser.add_argument("--weather", default="ClearNoon", help="same names as record_dataset.py --weather")
    parser.add_argument("--blinker-weights", default=None, help="blinker CNN (default: models/blinker_cnn_faint_seed2.pt)")
    parser.add_argument("--no-window", action="store_true", help="for machines without a display; use --seconds")
    parser.add_argument("--save-video", default=None, help="also write what the window shows to this .mp4")
    parser.add_argument("--seconds", type=float, default=None, help="simulated seconds to run (default: until Q)")
    parser.add_argument("--app-port", type=int, default=DEFAULT_PORT,
                        help="port of the Android app's live feed (0: off)")
    parser.add_argument("--app-host", default="127.0.0.1",
                        help="127.0.0.1: only this PC (phone on USB with adb reverse); 0.0.0.0: the whole network "
                             "(Wi-Fi), readable by anyone on it")
    args = parser.parse_args()
    run_live_watch(map_name=args.map, fps=args.fps, sumo_cfg=args.sumo_cfg, weather_name=args.weather,
                   blinker_weights=args.blinker_weights, show_window=not args.no_window, save_video=args.save_video,
                   seconds=args.seconds, app_port=args.app_port, app_host=args.app_host)
