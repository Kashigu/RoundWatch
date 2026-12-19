"""Watch the co-simulation live with SUMO's blinkers shown on the cars, without recording anything.

Same setup as roundwatch/simulation/record_dataset.py (and reuses its helpers), but:
  - every car is swapped for a model that visibly renders blinkers (blinker_models.md), trucks for the
    Sprinter van, so the lights can be seen at all;
  - the two camera views are shown side by side in a window instead of being saved;
  - every car gets a label above its box: "ON left/right/both" (amber) while its blinker is on, "OFF" (grey)
    otherwise, so you can compare the state with what CARLA draws. ON covers the whole blink cycle, also the
    moments when the lamp is dark.

CARLA server running, from the repo root:
    python tools/blinkers/preview_blinkers.py                 # s101 traffic on roundabout_2lane, until you press q
    python tools/blinkers/preview_blinkers.py --seconds 60 --weather ClearNight
Press q (or Esc) in the window to stop.
"""
from __future__ import annotations

import argparse
import time
import zlib

import cv2
import numpy as np

import roundwatch.simulation.record_dataset as recorder  # also puts the simulator modules on sys.path
import carla
from sumo_integration.bridge_helper import BridgeHelper
from sumo_integration.carla_simulation import CarlaSimulation
from sumo_integration.constants import INVALID_ACTOR_ID

from roundwatch.simulation.maps import MAPS, get_map
from roundwatch.simulation.vehicle_lights import CARLA_HEADLIGHTS

# Constants
DEFAULT_SUMO_CFG = "assets/scenarios/s101/roundabout_2lane/scenario.sumocfg"
# models with clearly visible blinkers (blinker_models.md); passenger cars get one of these
BLINKER_CAR_MODELS = ["vehicle.ford.crown", "vehicle.nissan.patrol_2021", "vehicle.lincoln.mkz_2020",
                      "vehicle.chevrolet.impala", "vehicle.mercedes.coupe_2020", "vehicle.audi.etron"]
BLINKER_TRUCK_MODEL = "vehicle.mercedes.sprinter"  # the only larger vehicle with visible blinkers
WINDOW_NAME = "RoundWatch blinker preview (q to quit)"
PREVIEW_SCALE = 0.5  # each 1920x1080 camera shown at 960x540
LABEL_ON_COLOR_BGR = (0, 190, 255)  # amber
LABEL_OFF_COLOR_BGR = (170, 170, 170)  # grey
LABEL_FONT_SCALE = 0.9
LABEL_THICKNESS = 2
QUIT_KEYS = {ord("q"), 27}  # q, Esc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default="roundabout_2lane", choices=sorted(MAPS))
    parser.add_argument("--sumo-cfg", default=DEFAULT_SUMO_CFG, help="SUMO traffic to run")
    parser.add_argument("--sumo-warmup", type=float, default=60.0,
                        help="seconds of SUMO-only fast-forward, so the road is not empty at the start")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this many simulated seconds (0 = until q)")
    parser.add_argument("--weather", default="ClearNoon")
    parser.add_argument("--street-lights", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--res", default="1920x1080", help="camera resolution (the window shows it at half size)")
    return parser.parse_args()


def blinker_model_for(sumo_id: str, sumo_actor) -> str:
    """A blinker-capable CARLA model for this SUMO vehicle: fixed per vehicle id, a van for trucks."""
    if "carlacola" in sumo_actor.type_id or "truck" in str(sumo_actor.vclass).lower():
        return BLINKER_TRUCK_MODEL
    return BLINKER_CAR_MODELS[zlib.crc32(sumo_id.encode()) % len(BLINKER_CAR_MODELS)]


def spawn_new_vehicles_with_blinkers(sumo_sim, carla_sim, world, sumo_to_carla_id: dict, headlights: bool) -> dict:
    """Like record_dataset._spawn_new_vehicles, but every car gets a blinker-capable model.

    Returns ``sumo_to_carla_id`` with the new vehicles added (the argument itself is not changed).
    """
    sumo_to_carla_id = dict(sumo_to_carla_id)
    blueprint_library = world.get_blueprint_library()
    for sumo_id in sumo_sim.spawned_actors - set(sumo_to_carla_id):
        sumo_sim.subscribe(sumo_id)
        sumo_actor = sumo_sim.get_actor(sumo_id)
        vehicle_blueprint = blueprint_library.find(blinker_model_for(sumo_id, sumo_actor))
        if vehicle_blueprint.has_attribute("color"):
            vehicle_blueprint.set_attribute("color", vehicle_blueprint.get_attribute("color").recommended_values[0])
        carla_id = carla_sim.spawn_actor(
            vehicle_blueprint, BridgeHelper.get_carla_transform(sumo_actor.transform, sumo_actor.extent))
        if carla_id == INVALID_ACTOR_ID:
            sumo_sim.unsubscribe(sumo_id)
            continue
        sumo_to_carla_id[sumo_id] = carla_id
        if headlights:
            carla_vehicle = world.get_actor(carla_id)
            if carla_vehicle is not None:
                carla_vehicle.set_light_state(carla.VehicleLightState(CARLA_HEADLIGHTS))
    return sumo_to_carla_id


def draw_blinker_labels(rgb: np.ndarray, camera, world, sumo_to_carla_id: dict, sumo_state: dict) -> np.ndarray:
    """Copy of the camera image with an ON/OFF blinker label above every car in view."""
    annotated = rgb.copy()
    for sumo_id, carla_id in sumo_to_carla_id.items():
        blinker_shown = sumo_state.get(sumo_id, {}).get("blinker_shown")
        carla_vehicle = world.get_actor(carla_id)
        if carla_vehicle is None:
            continue
        full_box = camera.full_box(carla_vehicle)
        if full_box is None:
            continue
        left, top, right, _ = full_box
        label = f"ON {blinker_shown}" if blinker_shown else "OFF"
        color = LABEL_ON_COLOR_BGR if blinker_shown else LABEL_OFF_COLOR_BGR
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, LABEL_THICKNESS)
        position = (int((left + right - text_width) // 2), int(max(text_height + 4, top - 8)))
        cv2.putText(annotated, label, position, cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, color, LABEL_THICKNESS)
    return annotated


def main() -> int:
    args = parse_args()
    spec = get_map(args.map)
    image_size = recorder._image_size(args.res)

    client = recorder._load_world(spec)
    carla_sim = CarlaSimulation(recorder.CARLA_HOST, recorder.CARLA_PORT, recorder.STEP_SECONDS)
    # the bridge waits only 2 s; the first spawn of each new car model can take longer
    carla_sim.client.set_timeout(recorder.CARLA_TIMEOUT_S)
    world = client.get_world()
    _, headlights, _ = recorder._set_weather_and_lights(world, args.weather, args.street_lights)
    recorder.dress_world(client, world, spec)
    sumo_sim = recorder._start_sumo(args.sumo_cfg, world)
    poses = recorder._camera_poses(spec)
    cameras = {name: recorder.SyncCamera(world, poses[name], *image_size) for name in ("south", "north")}

    for _ in range(int(args.sumo_warmup / recorder.STEP_SECONDS)):
        sumo_sim.tick()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    sumo_to_carla_id: dict = {}
    light_bits_sent: dict = {}
    uses_blinker: dict = {}
    base_light_bits = CARLA_HEADLIGHTS if headlights else 0
    sumo_state_prev: dict = {}
    total_steps = int(args.seconds / recorder.STEP_SECONDS) if args.seconds > 0 else None
    step = 0
    started_at = time.time()
    print("[preview] running: press q in the window to stop")
    try:
        while total_steps is None or step < total_steps:
            sumo_sim.tick()
            carla_sim.tick()
            world_frame = world.get_snapshot().frame

            sumo_to_carla_id = spawn_new_vehicles_with_blinkers(sumo_sim, carla_sim, world, sumo_to_carla_id, headlights)
            sumo_to_carla_id = recorder._remove_finished_vehicles(sumo_sim, carla_sim, sumo_to_carla_id)
            recorder._move_vehicles(sumo_sim, carla_sim, sumo_to_carla_id)
            uses_blinker = recorder._read_uses_blinker(uses_blinker, sumo_to_carla_id)
            light_bits_sent = recorder._show_sumo_lights(sumo_sim, world, sumo_to_carla_id, uses_blinker,
                                                         base_light_bits, light_bits_sent)
            sumo_state_now = recorder._read_sumo_state(sumo_sim, sumo_to_carla_id, uses_blinker, blinkers_shown=True)
            sumo_state_rendered, sumo_state_prev = sumo_state_prev, sumo_state_now

            views = []
            for name, camera in cameras.items():
                images = camera.read(world_frame)
                annotated = draw_blinker_labels(images.rgb, camera, world, sumo_to_carla_id, sumo_state_rendered)
                views.append(cv2.resize(annotated, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE,
                                        interpolation=cv2.INTER_AREA))
            preview = np.hstack(views)
            blinking = sum(1 for state in sumo_state_rendered.values() if state.get("blinker_shown"))
            cv2.putText(preview, f"t={step * recorder.STEP_SECONDS:5.1f}s  cars {len(sumo_to_carla_id)}  "
                                 f"blinking {blinking}  {step / max(1e-6, time.time() - started_at):.1f} fps",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(WINDOW_NAME, preview)
            if (cv2.waitKey(1) & 0xFF) in QUIT_KEYS or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            step += 1
    finally:
        cv2.destroyAllWindows()
        recorder._close_all(cameras, carla_sim, sumo_sim, sumo_to_carla_id)
    print(f"[preview] stopped after {step * recorder.STEP_SECONDS:.1f} s simulated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
