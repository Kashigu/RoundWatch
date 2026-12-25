"""Watch CARLA + SUMO Co-Simulation Live in a Real-Time Desktop Window.

Runs the synchronized co-simulation indefinitely (or until Q/Esc is pressed),
rendering the overhead camera feed directly into an interactive desktop window
with real-time YOLO vehicle detection and Azuma AR corridors.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from roundwatch.paths import configure_sumo_environment, configured_path

CARLA_ROOT = configured_path("CARLA_ROOT")
SUMO_HOME = configure_sumo_environment()

sumo_bridge_dir = str(CARLA_ROOT / "Co-Simulation" / "Sumo")
for module_dir in (sumo_bridge_dir, str(SUMO_HOME / "tools")):
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

import carla
import traci
from sumo_integration.bridge_helper import BridgeHelper
from sumo_integration.carla_simulation import CarlaSimulation
from sumo_integration.constants import INVALID_ACTOR_ID
from sumo_integration.sumo_simulation import SumoSimulation

from roundwatch.app_feed import DEFAULT_PORT, LiveAppFeed
from roundwatch.blinkers.live import BlinkerWatcher
from roundwatch.simulation.vehicle_lights import USES_BLINKER_PARAM, carla_light_state, uses_blinker_from_param
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.perception.camera import PinholeCamera
from roundwatch.perception.detector import VehicleDetector
from roundwatch.perception.tracker import DynamicMultiCameraTracker
from roundwatch.simulation.camera_rig import CameraRig
from roundwatch.simulation.maps import dress_world, get_map, load_carla_world
from roundwatch.visualization.ar_overlay import AROverlayEngine

JUDGE_EVERY = 10  # frames between lane-rule verdicts per track (0.5 s at 20 FPS)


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
    carla_exe = os.path.join(carla_dir, "CarlaUE4.exe")
    DETACHED = 0x00000008
    NEW_GROUP = 0x00000200
    subprocess.Popen([
        carla_exe,
        "-carla-server",
        "-quality-level=Low",
        "-nosound",
        "-windowed",
        "-ResX=800",
        "-ResY=600"
    ], cwd=carla_dir, creationflags=DETACHED | NEW_GROUP, close_fds=True)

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
    app_port: int = DEFAULT_PORT,
    app_host: str = "127.0.0.1",
    blinkers: bool = True,
) -> None:
    dt = 1.0 / fps
    spec = get_map(map_name)
    sumo_cfg = spec.sumo_cfg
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

    world.set_weather(carla.WeatherParameters.ClearNoon)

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

    camera_rig_south = CameraRig(world, image_size=(1280, 720), fov=90.0)
    camera_rig_south.spawn_camera(cam_pos_south, cam_rot_south)

    camera_rig_north = CameraRig(world, image_size=(1280, 720), fov=90.0)
    camera_rig_north.spawn_camera(cam_pos_north, cam_rot_north)

    # 4. Perception & Unified Dual-Camera Tracking Engine
    # YOLO11s + BoT-SORT per camera (one instance each: BoT-SORT state is per stream).
    # Benchmark (docs/benchmark_results/clear_noon_02): 720p frames -> imgsz 1280, mAP50 0.818, ~15 ms/cam.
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
    # AR corridors from the lane map, projected with each camera's pose ('L' toggles the lane-map layer)
    lens_south = PinholeCamera.from_pose(spec.cam_south, 1280, 720, 90.0)
    lens_north = PinholeCamera.from_pose(spec.cam_north, 1280, 720, 90.0)
    ar_engine_south = AROverlayEngine(rules.lane_map, lens_south)
    ar_engine_north = AROverlayEngine(rules.lane_map, lens_north)
    # Final verdicts (and an image of each infraction) for the Android app, over HTTP
    app_feed = LiveAppFeed(rules, spec.name, {1: lens_south, 2: lens_north},
                           (spec.cam_south.position, spec.cam_north.position), fps, port=app_port, host=app_host)
    # Did each car signal before changing lanes on the ring? (blinker CNN, roundwatch/blinkers/live.py)
    blinker_watcher = None
    if blinkers:
        try:
            blinker_watcher = BlinkerWatcher(rules.lane_map)
            print("[blinkers] CNN loaded: lane changes on the ring are checked for a blinker")
        except Exception as error:  # noqa: BLE001 - no torch or no weights: run without it
            print(f"[blinkers] off ({error})")
    if app_port:
        print(f"[app feed] serving on port {app_port}; phone on USB: adb reverse tcp:{app_port} tcp:{app_port}")

    # Window setup: Side-by-side dual camera composite (2560x720 displayed scaled to 1600x450 or full window)
    window_name = "RoundWatch: Dual-Camera Live CARLA + SUMO Supervision (South & North Poles)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 450)

    sumo2carla_ids: dict = {}
    accumulated_tracks: dict = {}
    compliance_results: dict = {}
    step = 0
    selected_id: Optional[int] = None
    last_active_tracks: List[Dict[str, Any]] = []
    last_pane_w = 1280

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

    cv2.setMouseCallback(window_name, on_mouse)

    print("\n[Live Monitor] UNIFIED DUAL-CAMERA LIVE STREAM ACTIVE! Press 'q' or 'ESC' in window to stop, 'L' to show the lane map.")

    uses_blinker: dict = {}  # sumo id -> whether the car shows its blinkers
    lights_sent: dict = {}   # carla id -> light bits last sent
    try:
        while True:
            t_start = time.time()
            timestamp = step * dt

            # Advance simulators
            sumo_sim.tick()
            carla_sim.tick()

            # Sync vehicles
            sumo_spawned = sumo_sim.spawned_actors - set(sumo2carla_ids.keys())
            for s_id in sumo_spawned:
                sumo_sim.subscribe(s_id)
                s_actor = sumo_sim.get_actor(s_id)
                bp = BridgeHelper.get_carla_blueprint(s_actor, False)
                if bp is not None:
                    c_trans = BridgeHelper.get_carla_transform(s_actor.transform, s_actor.extent)
                    c_id = carla_sim.spawn_actor(bp, c_trans)
                    if c_id != INVALID_ACTOR_ID:
                        sumo2carla_ids[s_id] = c_id
                else:
                    sumo_sim.unsubscribe(s_id)

            for s_id in sumo_sim.destroyed_actors:
                if s_id in sumo2carla_ids:
                    c_id = sumo2carla_ids.pop(s_id)
                    carla_sim.destroy_actor(c_id)

            for s_id in list(sumo2carla_ids.keys()):
                c_id = sumo2carla_ids[s_id]
                s_actor = sumo_sim.get_actor(s_id)
                c_trans = BridgeHelper.get_carla_transform(s_actor.transform, s_actor.extent)
                # SUMO's blinkers and brake lights on the CARLA car, so the blinker CNN has lamps to see
                # (a car marked uses_blinker=no in its scenario drives the same but never signals)
                if s_id not in uses_blinker:
                    try:
                        uses_blinker[s_id] = uses_blinker_from_param(
                            traci.vehicle.getParameter(s_id, USES_BLINKER_PARAM))
                    except traci.exceptions.TraCIException:
                        uses_blinker[s_id] = True
                lights = carla_light_state(0, s_actor.signals, blinkers=uses_blinker[s_id])
                if lights_sent.get(c_id) == lights:
                    lights = None
                else:
                    lights_sent[c_id] = lights
                carla_sim.synchronize_vehicle(c_id, c_trans, lights)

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

            if blinker_watcher is not None:
                blinker_watcher.update(step, {1: frame_s, 2: frame_n}, active_tracks)
                for tid, res in compliance_results.items():
                    blinker = blinker_watcher.result(tid)
                    if blinker is not None:
                        res["blinker"] = blinker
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
        cv2.destroyAllWindows()
        app_feed.close()
        camera_rig_south.destroy()
        camera_rig_north.destroy()
        carla_sim.close()
        sumo_sim.close()
        print("[Live Monitor] Stopped cleanly.")


if __name__ == "__main__":
    import argparse

    from roundwatch.simulation.maps import MAPS

    parser = argparse.ArgumentParser(description="Live CARLA + SUMO roundabout monitor")
    parser.add_argument("--map", default="town03", choices=sorted(MAPS), help="roundabout scenario to co-simulate")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--app-port", type=int, default=DEFAULT_PORT,
                        help="port of the Android app's live feed (0: off)")
    parser.add_argument("--app-host", default="127.0.0.1",
                        help="127.0.0.1: only this PC (phone on USB with adb reverse); 0.0.0.0: the whole network "
                             "(Wi-Fi), readable by anyone on it")
    parser.add_argument("--no-blinkers", action="store_true", help="don't run the blinker CNN")
    args = parser.parse_args()
    run_live_watch(map_name=args.map, fps=args.fps, app_port=args.app_port, app_host=args.app_host,
                   blinkers=not args.no_blinkers)
