"""Record a ground-truth tracking dataset from the CARLA + SUMO co-simulation.

For every simulation frame and each of the two cameras it saves the RGB image (JPEG) and, from a
co-located instance-segmentation camera, the *visible* 2-D box of every vehicle (so occlusion by
the fountain, trees or other vehicles is accounted for). It also stores each vehicle's true world
position and its SUMO id (which carries the compliance label on roundabout_2lane).

Output (default work/eval/<map>/):
    south/000123.jpg, north/000123.jpg   camera frames
    gt.jsonl                             one JSON line per frame (see FRAME FORMAT below)
    meta.json                            map, camera poses, resolution, fps

FRAME FORMAT: {"frame": i, "t": s, "vehicles": [{"sumo_id", "carla_id", "type", "x", "y", "z", "yaw",
               "sumo_edge", "sumo_lane", "signals", "blinker", "blinker_shown", "uses_blinker",
               "south": {"vis_box": [x1,y1,x2,y2], "vis_px": n, "full_box": [...]} | null, "north": ...}]}
              signals: SUMO's signal bits; blinker: the blinker SUMO has on ("left"/"right"/"both"/null);
              blinker_shown: what CARLA renders (null unless --vehicle-signals sumo, and always null for a
              car that doesn't use its blinkers); uses_blinker: false for cars marked uses_blinker=no in
              the scenario's vehicles.csv (they drive the same, but never show a blinker)

Usage (CARLA server running):
    python -m roundwatch.simulation.record_dataset --seconds 90
    # blinkers and brake lights from SUMO's drivers
    python -m roundwatch.simulation.record_dataset --seconds 90 --vehicle-signals sumo
    # condition clips for the YOLO benchmark: real rain / night, one camera, traffic fast-forwarded
    python -m roundwatch.simulation.record_dataset --weather HardRainNoon --cameras south \\
        --seconds 30 --sumo-warmup 20 --route-seed 101 --out work/eval/cond_s101_HardRainNoon
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from roundwatch.paths import EVAL_DIR, PROJECT_ROOT
import roundwatch.simulator_paths  # noqa: F401  (puts sumo_integration, traci and tools/ on sys.path)
import carla
from sumo_integration.bridge_helper import BridgeHelper
from sumo_integration.carla_simulation import CarlaSimulation
from sumo_integration.constants import INVALID_ACTOR_ID
from sumo_integration.sumo_simulation import SumoSimulation
import traci  # the bridge drives this same connection
import build_roundabout_2lane as route_builder  # tools/, for --route-seed

from roundwatch.simulation.conditions import make_weather, needs_headlights, weather_to_dict
from roundwatch.simulation.maps import MAPS, dress_world, get_map, load_carla_world
from roundwatch.simulation.vehicle_lights import (CARLA_HEADLIGHTS, USES_BLINKER_PARAM, blinker_side,
                                                  carla_light_state, uses_blinker_from_param)

# Constants
CARLA_HOST, CARLA_PORT = "127.0.0.1", 2000
CARLA_TIMEOUT_S = 180.0  # loading an OpenDRIVE world can take minutes
WORLD_SETTLE_S = 3.0  # pause after loading the world, before the bridge connects
STEP_SECONDS = 0.05  # 20 FPS, same as SUMO's step length
CAMERA_FOV_DEG = 90.0
JPEG_QUALITY = 93
PROGRESS_EVERY_FRAMES = 200
# Maps whose random demand --route-seed can generate (tools/build_roundabout_2lane.py)
ROUTE_GENERATOR_MAPS = {"roundabout_2lane", "roundabout_oval"}  # the builder's designs
VEHICLE_TAGS = (14, 15, 16, 18, 19)  # CARLA semantic tags: Car, Truck, Bus, Motorcycle, Bicycle
MIN_SHARE_INSIDE_BOX = 0.6  # an instance code belongs to the actor whose 3-D box holds this share of its pixels
MIN_DEPTH_M = 0.5  # box corners closer to the camera plane than this count as out of view

# Map specs and the SUMO configs hold repo-relative paths (assets/sumo/...)
os.chdir(PROJECT_ROOT)


class InstanceMatcher:
    """Learns which instance-segmentation code belongs to which CARLA vehicle actor.

    A code is bound to the actor whose projected 3-D box contains most (>= 60 %) of its pixels;
    once bound it is kept for the rest of the recording.
    """

    def __init__(self) -> None:
        self.code_to_actor: dict = {}

    def visible_boxes(self, instance_codes, semantic_tags, full_boxes: dict) -> dict:
        """carla id -> ([left, top, right, bottom], visible pixel count) for every vehicle seen in the image.

        ``instance_codes`` and ``semantic_tags`` are per-pixel arrays from SyncCamera.read();
        ``full_boxes`` is carla id -> projected 3-D box (or None), used to bind new codes to actors.
        """
        vehicle_mask = np.isin(semantic_tags, VEHICLE_TAGS)
        vehicle_pixel_ys, vehicle_pixel_xs = np.nonzero(vehicle_mask)
        codes_per_pixel = instance_codes[vehicle_pixel_ys, vehicle_pixel_xs]
        boxes_by_actor = {}
        if len(codes_per_pixel) == 0:
            return boxes_by_actor
        for code in np.unique(codes_per_pixel):
            pixels_of_code = codes_per_pixel == code
            object_xs, object_ys = vehicle_pixel_xs[pixels_of_code], vehicle_pixel_ys[pixels_of_code]
            code = int(code)
            if code not in self.code_to_actor:
                best_actor_id, best_share = None, MIN_SHARE_INSIDE_BOX
                already_bound = set(self.code_to_actor.values())
                for actor_id, full_box in full_boxes.items():
                    if full_box is None or actor_id in already_bound:
                        continue
                    left, top, right, bottom = full_box
                    pixels_inside = np.count_nonzero((object_xs >= left) & (object_xs <= right)
                                                     & (object_ys >= top) & (object_ys <= bottom))
                    share_inside = pixels_inside / len(object_xs)
                    if share_inside > best_share:
                        best_actor_id, best_share = actor_id, share_inside
                if best_actor_id is None:
                    continue
                self.code_to_actor[code] = best_actor_id
            actor_id = self.code_to_actor[code]
            visible_box = [int(object_xs.min()), int(object_ys.min()), int(object_xs.max()), int(object_ys.max())]
            boxes_by_actor[actor_id] = (visible_box, int(len(object_xs)))
        return boxes_by_actor


class CameraImages(NamedTuple):
    """One camera's images for one frame (from SyncCamera.read)."""

    rgb: np.ndarray  # (height, width, 3) BGR
    instance_codes: np.ndarray  # (height, width) per-object code, matched to actors by InstanceMatcher
    semantic_tags: np.ndarray  # (height, width) CARLA semantic tag (VEHICLE_TAGS are vehicles)


class SyncCamera:
    """RGB + instance-segmentation camera pair at one pose, read synchronously per world frame."""

    def __init__(self, world, pose, width: int, height: int, fov: float = CAMERA_FOV_DEG) -> None:
        blueprint_library = world.get_blueprint_library()
        camera_transform = carla.Transform(
            carla.Location(*pose.position),
            carla.Rotation(pitch=pose.rotation[0], yaw=pose.rotation[1], roll=pose.rotation[2]))
        self.width, self.height, self.fov = width, height, fov
        self.sensors, self.image_queues = [], []
        for sensor_type in ("sensor.camera.rgb", "sensor.camera.instance_segmentation"):
            sensor_blueprint = blueprint_library.find(sensor_type)
            sensor_blueprint.set_attribute("image_size_x", str(width))
            sensor_blueprint.set_attribute("image_size_y", str(height))
            sensor_blueprint.set_attribute("fov", str(fov))
            sensor = world.spawn_actor(sensor_blueprint, camera_transform)
            image_queue: queue.Queue = queue.Queue()
            sensor.listen(image_queue.put)
            self.sensors.append(sensor)
            self.image_queues.append(image_queue)
        focal_length_px = width / (2.0 * math.tan(math.radians(fov) / 2.0))
        self.intrinsics = np.array([[focal_length_px, 0, width / 2.0],
                                    [0, focal_length_px, height / 2.0],
                                    [0, 0, 1.0]])
        self.world_to_camera = np.array(self.sensors[0].get_transform().get_inverse_matrix())

    def read(self, frame: int, timeout: float = 5.0) -> CameraImages:
        """The RGB image and the instance segmentation for world frame ``frame``."""
        buffers = []
        for image_queue in self.image_queues:
            while True:  # skip older images still in the queue
                image = image_queue.get(timeout=timeout)
                if image.frame >= frame:
                    break
            buffers.append(np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4))
        rgb = buffers[0][:, :, :3].copy()
        segmentation = buffers[1]
        # CARLA 0.9.15 instance segmentation (BGRA buffer): R = semantic tag, G + 256 * B = a stable
        # per-object code (NOT the actor id; it is matched to actors by InstanceMatcher)
        instance_codes = segmentation[:, :, 1].astype(np.int32) + (segmentation[:, :, 0].astype(np.int32) << 8)
        semantic_tags = segmentation[:, :, 2]
        return CameraImages(rgb=rgb, instance_codes=instance_codes, semantic_tags=semantic_tags)

    def full_box(self, actor):
        """[left, top, right, bottom] of the actor's projected 3-D box, clipped to the image; None if not in view."""
        corner_pixels = []
        for corner in actor.bounding_box.get_world_vertices(actor.get_transform()):
            # CARLA camera axes are (forward, right, up); image axes are (right, down, depth)
            forward, right, up, _ = self.world_to_camera @ np.array([corner.x, corner.y, corner.z, 1.0])
            if forward <= MIN_DEPTH_M:  # corner behind (or just in front of) the camera
                return None
            projected = self.intrinsics @ np.array([right, -up, forward])
            corner_pixels.append((projected[0] / projected[2], projected[1] / projected[2]))
        pixel_xs = [pixel_x for pixel_x, _ in corner_pixels]
        pixel_ys = [pixel_y for _, pixel_y in corner_pixels]
        left, top = max(0, min(pixel_xs)), max(0, min(pixel_ys))
        right, bottom = min(self.width - 1, max(pixel_xs)), min(self.height - 1, max(pixel_ys))
        if right <= left or bottom <= top:
            return None
        return [int(left), int(top), int(right), int(bottom)]

    def destroy(self) -> None:
        for sensor in self.sensors:
            sensor.stop()
            sensor.destroy()


# ---------------------------------------------------------------------------------------------
# Setup (runs once)
# ---------------------------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="roundabout_2lane", choices=sorted(MAPS))
    parser.add_argument("--seconds", type=float, default=90.0)
    parser.add_argument("--res", default="1920x1080")
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-seconds", type=float, default=3.0, help="warm-up before recording starts")
    parser.add_argument("--route-seed", type=int, default=None,
                        help="regenerate the SUMO demand with this seed (different traffic, e.g. for training data); "
                             f"only for maps with a route generator: {', '.join(sorted(ROUTE_GENERATOR_MAPS))}")
    parser.add_argument("--sumo-cfg", default=None,
                        help="run this SUMO config instead of the map's default, e.g. a scenario compiled by "
                             "roundwatch/bench/lane_compliance (cannot be combined with --route-seed)")
    parser.add_argument("--weather", default="ClearNoon",
                        help="CARLA preset (CloudyNoon, HardRainNoon, ClearNight, HardRainNight...) or custom "
                             "Storm / HeavyRain / Dusk / Fog from roundwatch/simulation/conditions.py")
    parser.add_argument("--cameras", nargs="+", choices=("south", "north"), default=["south", "north"],
                        help="cameras to record (one camera roughly halves the render time)")
    parser.add_argument("--street-lights", choices=("auto", "on", "off"), default="auto",
                        help="map street/building lights (only maps that have them, e.g. town03); "
                             "auto = on whenever vehicles need headlights")
    parser.add_argument("--sumo-warmup", type=float, default=0.0,
                        help="seconds of SUMO-only traffic fast-forward before CARLA starts rendering")
    parser.add_argument("--vehicle-signals", choices=("off", "sumo"), default="off",
                        help="sumo: show SUMO's blinkers and brake lights on the CARLA cars (off: no blinkers, "
                             "as in the recordings made before this option)")
    args = parser.parse_args()
    if args.sumo_cfg and args.route_seed is not None:
        parser.error("--sumo-cfg and --route-seed are mutually exclusive")
    if args.route_seed is not None and args.map not in ROUTE_GENERATOR_MAPS:
        parser.error(f"--route-seed needs a route generator, which only exists for "
                     f"{', '.join(sorted(ROUTE_GENERATOR_MAPS))}; {args.map} runs its fixed traffic "
                     f"(or a compiled scenario via --sumo-cfg)")
    return args


def _image_size(resolution: str) -> tuple[int, int]:
    """"1920x1080" -> (1920, 1080)."""
    width, height = (int(size) for size in resolution.lower().split("x"))
    return width, height


def _output_dir(args: argparse.Namespace, spec) -> Path:
    """--out, or work/eval/<map>[__seed<n>][__<weather>]; creates one folder per camera inside it."""
    # Default folder names the run, so recordings with other seeds or weather don't overwrite it
    default_name = spec.name
    if args.route_seed is not None:
        default_name += f"__seed{args.route_seed}"
    if args.weather != "ClearNoon":
        default_name += f"__{args.weather}"
    out_dir = Path(args.out) if args.out else EVAL_DIR / default_name
    for camera_name in args.cameras:
        (out_dir / camera_name).mkdir(parents=True, exist_ok=True)
    return out_dir


def _load_world(spec):
    """Connect to the CARLA server and load the map's world; returns the client."""
    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(CARLA_TIMEOUT_S)
    load_carla_world(client, spec)
    time.sleep(WORLD_SETTLE_S)
    return client


def _set_weather_and_lights(world, weather_name: str, street_lights_option: str):
    """Apply the weather and switch the map's street/building lights.

    Returns (weather, headlights, street_lights_on): whether vehicles need headlights in this weather,
    and whether the map's lights ended up on.
    """
    weather = make_weather(weather_name)
    world.set_weather(weather)
    headlights = needs_headlights(weather)
    street_lights_wanted = street_lights_option == "on" or (street_lights_option == "auto" and headlights)
    light_manager = world.get_lightmanager()
    light_manager.set_day_night_cycle(False)  # keep CARLA from switching the lights back with the weather
    map_lights = (light_manager.get_all_lights(carla.LightGroup.Street)
                  + light_manager.get_all_lights(carla.LightGroup.Building))
    if map_lights:
        (light_manager.turn_on if street_lights_wanted else light_manager.turn_off)(map_lights)
    print(f"[record] weather {weather_name} | headlights {headlights} | "
          f"map lights {'on' if street_lights_wanted else 'off'} ({len(map_lights)} available)")
    return weather, headlights, bool(street_lights_wanted and map_lights)


def _sumo_config(args: argparse.Namespace, spec) -> str:
    """The SUMO config to run: --sumo-cfg, freshly generated traffic for --route-seed, or the map's default."""
    if args.route_seed is None:
        return args.sumo_cfg or spec.sumo_cfg
    map_folder = Path(spec.sumo_cfg).parent
    design = route_builder.DESIGNS[args.map]
    routes = route_builder.write_routes(seed=args.route_seed, path=map_folder / f"_gen_seed{args.route_seed}.rou.xml",
                                        design=design)
    return str(route_builder.write_sumocfg(routes=routes.name, path=map_folder / f"_gen_seed{args.route_seed}.sumocfg",
                                           seed=args.route_seed, design=design))


def _start_sumo(sumo_cfg: str, world) -> SumoSimulation:
    """Start SUMO on ``sumo_cfg`` and point the bridge's helper at this CARLA world."""
    sumo_sim = SumoSimulation(cfg_file=os.path.abspath(sumo_cfg), step_length=STEP_SECONDS,
                              host=None, port=None, sumo_gui=False, client_order=1)
    BridgeHelper.blueprint_library = world.get_blueprint_library()
    BridgeHelper.offset = sumo_sim.get_net_offset()
    return sumo_sim


def _camera_poses(spec) -> dict:
    return {"south": spec.cam_south, "north": spec.cam_north}


def _write_meta(out_dir: Path, args: argparse.Namespace, spec, sumo_cfg: str, image_size: tuple[int, int],
                weather, headlights: bool, street_lights_on: bool) -> None:
    poses = _camera_poses(spec)
    image_width, image_height = image_size
    (out_dir / "meta.json").write_text(json.dumps({
        "map": spec.name, "fps": 1.0 / STEP_SECONDS, "width": image_width, "height": image_height,
        "fov": CAMERA_FOV_DEG,
        "sumo_cfg": sumo_cfg, "weather": args.weather, "weather_parameters": weather_to_dict(weather),
        "headlights": headlights, "vehicle_signals": args.vehicle_signals,
        "street_lights": street_lights_on, "sumo_warmup_s": args.sumo_warmup,
        "cameras": {name: {"position": poses[name].position, "rotation": poses[name].rotation}
                    for name in args.cameras},
    }, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# One simulation step
# ---------------------------------------------------------------------------------------------

def _spawn_new_vehicles(sumo_sim, carla_sim, world, sumo_to_carla_id: dict, headlights: bool) -> dict:
    """Create a CARLA car for every vehicle SUMO added this step (with headlights on if needed).

    Returns ``sumo_to_carla_id`` with the new vehicles added (the argument itself is not changed).
    """
    sumo_to_carla_id = dict(sumo_to_carla_id)
    for sumo_id in sumo_sim.spawned_actors - set(sumo_to_carla_id):
        sumo_sim.subscribe(sumo_id)
        sumo_actor = sumo_sim.get_actor(sumo_id)
        # vTypes like "vehicle.audi.tt__outer_misuse" (roundwatch/bench/lane_compliance) carry a
        # behaviour suffix; the CARLA blueprint is the part before "__".
        sumo_actor_for_blueprint = sumo_actor._replace(type_id=sumo_actor.type_id.split("__", 1)[0])
        random.seed(sumo_id)  # the bridge picks a random colour: give a car the same one in every recording
        vehicle_blueprint = BridgeHelper.get_carla_blueprint(sumo_actor_for_blueprint, False)
        carla_id = INVALID_ACTOR_ID
        if vehicle_blueprint is not None:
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


def _remove_finished_vehicles(sumo_sim, carla_sim, sumo_to_carla_id: dict) -> dict:
    """Destroy the CARLA car of every vehicle SUMO removed this step.

    Returns ``sumo_to_carla_id`` without those vehicles (the argument itself is not changed).
    """
    finished = set(sumo_sim.destroyed_actors) & set(sumo_to_carla_id)
    for sumo_id in finished:
        carla_sim.destroy_actor(sumo_to_carla_id[sumo_id])
    return {sumo_id: carla_id for sumo_id, carla_id in sumo_to_carla_id.items() if sumo_id not in finished}


def _move_vehicles(sumo_sim, carla_sim, sumo_to_carla_id: dict) -> None:
    """Move every CARLA car to its SUMO vehicle's position."""
    for sumo_id, carla_id in sumo_to_carla_id.items():
        sumo_actor = sumo_sim.get_actor(sumo_id)
        carla_sim.synchronize_vehicle(
            carla_id, BridgeHelper.get_carla_transform(sumo_actor.transform, sumo_actor.extent), None)


def _read_uses_blinker(uses_blinker: dict, sumo_to_carla_id: dict) -> dict:
    """sumo id -> whether the car shows its blinkers, for every car in the simulation.

    Read once per car from its SUMO parameter (``uses_blinker``, set by the scenario compiler); cars
    without the parameter use their blinkers. Returns a new dict (the argument itself is not changed).
    """
    updated = {}
    for sumo_id in sumo_to_carla_id:
        if sumo_id in uses_blinker:
            updated[sumo_id] = uses_blinker[sumo_id]
            continue
        try:
            updated[sumo_id] = uses_blinker_from_param(traci.vehicle.getParameter(sumo_id, USES_BLINKER_PARAM))
        except traci.exceptions.TraCIException:
            updated[sumo_id] = True
    return updated


def _show_sumo_lights(sumo_sim, world, sumo_to_carla_id: dict, uses_blinker: dict, base_light_bits: int,
                      light_bits_sent: dict) -> dict:
    """Copy SUMO's blinkers and brake lights onto the CARLA cars (only lights that changed are sent).

    Cars with ``uses_blinker`` False get the brake lights but never a blinker. ``light_bits_sent`` is
    carla id -> the light bits last sent; returns it updated with what was sent now (the argument
    itself is not changed).
    """
    light_bits_sent = dict(light_bits_sent)
    for sumo_id, carla_id in sumo_to_carla_id.items():
        light_bits = carla_light_state(base_light_bits, sumo_sim.get_actor(sumo_id).signals,
                                       blinkers=uses_blinker.get(sumo_id, True))
        if light_bits_sent.get(carla_id) == light_bits:
            continue
        carla_vehicle = world.get_actor(carla_id)
        if carla_vehicle is not None:
            carla_vehicle.set_light_state(carla.VehicleLightState(light_bits))
            light_bits_sent[carla_id] = light_bits
    return light_bits_sent


def _read_sumo_state(sumo_sim, sumo_to_carla_id: dict, uses_blinker: dict, blinkers_shown: bool) -> dict:
    """sumo id -> {"lane": (edge, lane index) or None, "signals": SUMO signal bits,
    "blinker_shown": side CARLA shows or None, "uses_blinker": bool}."""
    sumo_state = {}
    for sumo_id in sumo_to_carla_id:
        signal_bits = int(sumo_sim.get_actor(sumo_id).signals)
        try:
            lane = (traci.vehicle.getRoadID(sumo_id), traci.vehicle.getLaneIndex(sumo_id))
        except traci.exceptions.TraCIException:
            lane = None
        car_uses_blinker = uses_blinker.get(sumo_id, True)
        sumo_state[sumo_id] = {"lane": lane, "signals": signal_bits,
                               "blinker_shown": blinker_side(signal_bits) if blinkers_shown and car_uses_blinker else None,
                               "uses_blinker": car_uses_blinker}
    return sumo_state


def _camera_entry(full_box, visible):
    """One vehicle in one camera: its boxes and visible pixel count, or None if it isn't in view."""
    if full_box is None and visible is None:
        return None
    return {"vis_box": visible[0] if visible else None, "vis_px": visible[1] if visible else 0,
            "full_box": full_box}


def _vehicle_records(world, sumo_to_carla_id: dict, cameras: dict, images: dict, matcher: InstanceMatcher,
                     sumo_state: dict) -> list[dict]:
    """Ground truth of every vehicle in this frame (see FRAME FORMAT in the module docstring)."""
    carla_vehicles = {carla_id: world.get_actor(carla_id) for carla_id in sumo_to_carla_id.values()}
    # camera name -> carla id -> box
    full_boxes = {name: {carla_id: camera.full_box(carla_vehicle)
                         for carla_id, carla_vehicle in carla_vehicles.items() if carla_vehicle is not None}
                  for name, camera in cameras.items()}
    visible_boxes = {name: matcher.visible_boxes(images[name].instance_codes, images[name].semantic_tags,
                                                 full_boxes[name])
                     for name in cameras}
    records = []
    for sumo_id, carla_id in sumo_to_carla_id.items():
        carla_vehicle = world.get_actor(carla_id)
        if carla_vehicle is None:
            continue
        vehicle_transform = carla_vehicle.get_transform()
        location = vehicle_transform.location
        state = sumo_state.get(sumo_id, {})
        # Ground-truth lane (SUMO edge + lane index, 0 = rightmost) for lane-use labels.
        edge, lane_index = state.get("lane") or (None, None)
        signal_bits = state.get("signals")
        record = {"sumo_id": sumo_id, "carla_id": carla_id, "type": carla_vehicle.type_id,
                  "x": round(location.x, 3), "y": round(location.y, 3), "z": round(location.z, 3),
                  "yaw": round(vehicle_transform.rotation.yaw, 2),
                  "sumo_edge": edge, "sumo_lane": lane_index,
                  "signals": signal_bits, "blinker": blinker_side(signal_bits),
                  "blinker_shown": state.get("blinker_shown"), "uses_blinker": state.get("uses_blinker")}
        for name in cameras:
            record[name] = _camera_entry(full_boxes[name].get(carla_id), visible_boxes[name].get(carla_id))
        records.append(record)
    return records


def _write_frame(out_dir: Path, images: dict, frame_index: int, vehicle_records: list[dict],
                 ground_truth_file) -> None:
    """Save each camera's image and the frame's line in gt.jsonl."""
    for name, camera_images in images.items():
        cv2.imwrite(str(out_dir / name / f"{frame_index:06d}.jpg"), camera_images.rgb,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    ground_truth_file.write(json.dumps({"frame": frame_index, "t": round(frame_index * STEP_SECONDS, 3),
                                        "vehicles": vehicle_records}) + "\n")


def _print_progress(frames_written: int, vehicle_count: int, started_at: float) -> None:
    if frames_written % PROGRESS_EVERY_FRAMES == 0:
        print(f"[record] {frames_written} frames ({frames_written * STEP_SECONDS:.0f}s sim) | "
              f"{vehicle_count} vehicles | {frames_written / (time.time() - started_at):.1f} fps")


def _close_all(cameras: dict, carla_sim, sumo_sim, sumo_to_carla_id: dict) -> None:
    for camera in cameras.values():
        camera.destroy()
    for carla_id in list(sumo_to_carla_id.values()):
        carla_sim.destroy_actor(carla_id)
    carla_sim.close()
    sumo_sim.close()


# ---------------------------------------------------------------------------------------------
# Recording loop
# ---------------------------------------------------------------------------------------------

def _record(args: argparse.Namespace, world, carla_sim, sumo_sim, cameras: dict, out_dir: Path,
            headlights: bool) -> int:
    """Run the co-simulation and write the frames and gt.jsonl; returns the number of frames written."""
    sumo_to_carla_id: dict = {}
    matcher = InstanceMatcher()
    light_bits_sent: dict = {}  # carla id -> last light bits sent to CARLA
    uses_blinker: dict = {}  # sumo id -> whether the car shows its blinkers (vehicles.csv uses_blinker)
    base_light_bits = CARLA_HEADLIGHTS if headlights else 0
    show_signals = args.vehicle_signals == "sumo"
    # What we read from SUMO at a step is rendered by CARLA on the *next* tick (poses and lights set
    # now apply then), so each frame is paired with the previous step's SUMO state.
    sumo_state_prev: dict = {}
    total_steps = int((args.seconds + args.skip_seconds) / STEP_SECONDS)
    frames_written = 0

    # Fast-forward the traffic in SUMO alone, so the recording does not start on an empty road.
    # Vehicles already on the road are spawned in CARLA on the first rendered tick.
    for _ in range(int(args.sumo_warmup / STEP_SECONDS)):
        sumo_sim.tick()
    started_at = time.time()
    ground_truth_file = open(out_dir / "gt.jsonl", "w", encoding="utf-8")
    try:
        for step in range(total_steps):
            sumo_sim.tick()
            carla_sim.tick()  # world.tick() inside; sensors render this frame
            world_frame = world.get_snapshot().frame

            sumo_to_carla_id = _spawn_new_vehicles(sumo_sim, carla_sim, world, sumo_to_carla_id, headlights)
            sumo_to_carla_id = _remove_finished_vehicles(sumo_sim, carla_sim, sumo_to_carla_id)
            _move_vehicles(sumo_sim, carla_sim, sumo_to_carla_id)
            uses_blinker = _read_uses_blinker(uses_blinker, sumo_to_carla_id)
            if show_signals:
                light_bits_sent = _show_sumo_lights(sumo_sim, world, sumo_to_carla_id, uses_blinker,
                                                    base_light_bits, light_bits_sent)
            sumo_state_now = _read_sumo_state(sumo_sim, sumo_to_carla_id, uses_blinker, blinkers_shown=show_signals)
            sumo_state_rendered, sumo_state_prev = sumo_state_prev, sumo_state_now

            images = {name: camera.read(world_frame) for name, camera in cameras.items()}
            if step * STEP_SECONDS < args.skip_seconds:
                continue

            vehicle_records = _vehicle_records(world, sumo_to_carla_id, cameras, images, matcher, sumo_state_rendered)
            _write_frame(out_dir, images, frames_written, vehicle_records, ground_truth_file)
            frames_written += 1
            _print_progress(frames_written, len(vehicle_records), started_at)
    finally:
        ground_truth_file.close()
        _close_all(cameras, carla_sim, sumo_sim, sumo_to_carla_id)
    return frames_written


def main() -> int:
    args = _parse_args()
    spec = get_map(args.map)
    image_size = _image_size(args.res)
    out_dir = _output_dir(args, spec)

    client = _load_world(spec)
    carla_sim = CarlaSimulation(CARLA_HOST, CARLA_PORT, STEP_SECONDS)
    world = client.get_world()
    weather, headlights, street_lights_on = _set_weather_and_lights(world, args.weather, args.street_lights)
    dress_world(client, world, spec)

    sumo_cfg = _sumo_config(args, spec)
    sumo_sim = _start_sumo(sumo_cfg, world)

    poses = _camera_poses(spec)
    cameras = {name: SyncCamera(world, poses[name], *image_size) for name in args.cameras}
    _write_meta(out_dir, args, spec, sumo_cfg, image_size, weather, headlights, street_lights_on)

    frames_written = _record(args, world, carla_sim, sumo_sim, cameras, out_dir, headlights)
    print(f"[record] done: {frames_written} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
