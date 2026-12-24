"""Blink period and lamp size vs distance for blueprints that render blinkers (CARLA running).

For each blueprint and distance from roundabout_2lane's south camera, both blinkers on, 100 frames
at 20 FPS: per frame, the number of amber pixels in the car's box. Prints the on/off pattern,
the period, and the lit-lamp size in pixels.

    python tools/blinkers/blink_timing.py                                   # default models, 13/26/42 m
    python tools/blinkers/blink_timing.py vehicle.audi.tt,vehicle.seat.leon 13   # -> results_extra.json
"""
from __future__ import annotations

import json
import math
import queue
import sys
from pathlib import Path

import cv2
import numpy as np

# roundwatch and carla are found through sys.path, so this setup runs between the two groups of imports
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roundwatch.paths import configured_path  # noqa: E402

sys.path.insert(0, str(configured_path("CARLA_ROOT") / "Co-Simulation" / "Sumo"))
import carla  # noqa: E402

# Constants
OUTPUT_DIR = ROOT / "work" / "blinkers" / "timing"
CARLA_HOST, CARLA_PORT, CARLA_TIMEOUT_S = "127.0.0.1", 2000, 60.0
IMAGE_WIDTH, IMAGE_HEIGHT, FIELD_OF_VIEW_DEG = 1920, 1080, 90.0
FRAMES_PER_RUN = 100  # 5 s at 20 FPS = 5 blink cycles
STRIP_FRAMES = 40  # frames shown in the contact sheet: 2 s = 2 blink cycles
FRAME_SECONDS = 0.05
CAMERA_POSE = carla.Transform(carla.Location(0.0, -30.0, 11.5), carla.Rotation(pitch=-28.0, yaw=90.0))
RING_RADIUS_M = 18.0  # the car is parked on the ring road of roundabout_2lane (centred at (0, 0))
DEFAULT_BLUEPRINTS = ["vehicle.ford.crown", "vehicle.lincoln.mkz_2020", "vehicle.dodge.charger_2020",
                      "vehicle.nissan.patrol_2021"]
# distance from the camera pole (m) -> angle on the ring (degrees) where the car is parked
RING_ANGLE_BY_DISTANCE = {13: -80.0, 26: -30.0, 42: 30.0}
VEHICLE_COLOR = "200,200,200"  # light grey: the amber lamp stands out, and no car is amber
TEXTURE_WARMUP_TICKS = 40  # textures stream in over the first frames after a spawn
BOX_MARGIN_PX = 6
# a pixel counts as a lit amber lamp in this HSV range (OpenCV hue is 0-179)
AMBER_HUE_RANGE, AMBER_MIN_SATURATION, AMBER_MIN_BRIGHTNESS = (5, 32), 90, 150
MIN_LIT_PIXELS = 2  # a frame counts as lit above max(this, half the run's maximum)

blueprint_names = DEFAULT_BLUEPRINTS
ring_angle_by_distance = RING_ANGLE_BY_DISTANCE
results_suffix = ""
if len(sys.argv) > 1:
    blueprint_names = sys.argv[1].split(",")
    results_suffix = "_extra"
if len(sys.argv) > 2:
    ring_angle_by_distance = {int(d): RING_ANGLE_BY_DISTANCE[int(d)] for d in sys.argv[2].split(",")}
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = carla.Client(CARLA_HOST, CARLA_PORT)
client.set_timeout(CARLA_TIMEOUT_S)
world = client.get_world()
original_settings = world.get_settings()
sync_settings = world.get_settings()
sync_settings.synchronous_mode, sync_settings.fixed_delta_seconds = True, FRAME_SECONDS
world.apply_settings(sync_settings)

blueprint_library = world.get_blueprint_library()
camera_blueprint = blueprint_library.find("sensor.camera.rgb")
for attribute, value in (("image_size_x", IMAGE_WIDTH), ("image_size_y", IMAGE_HEIGHT), ("fov", FIELD_OF_VIEW_DEG)):
    camera_blueprint.set_attribute(attribute, str(value))
camera = world.spawn_actor(camera_blueprint, CAMERA_POSE)
image_queue: queue.Queue = queue.Queue()
camera.listen(image_queue.put)

focal_length_px = IMAGE_WIDTH / (2 * math.tan(math.radians(FIELD_OF_VIEW_DEG) / 2))
camera_intrinsics = np.array([[focal_length_px, 0, IMAGE_WIDTH / 2],
                              [0, focal_length_px, IMAGE_HEIGHT / 2],
                              [0, 0, 1]])
# the pose we set (camera.get_transform() is stale before the first tick)
world_to_camera = np.array(CAMERA_POSE.get_inverse_matrix())


def vehicle_box_in_image(vehicle, margin_px: int = BOX_MARGIN_PX) -> list[int]:
    """[left, top, right, bottom] pixel box around the vehicle's 3D bounding box, plus a margin."""
    corner_pixels = []
    for corner in vehicle.bounding_box.get_world_vertices(vehicle.get_transform()):
        # CARLA camera axes are (forward, right, up); image axes are (right, down, depth)
        corner_in_camera = world_to_camera @ np.array([corner.x, corner.y, corner.z, 1.0])
        forward, right, up = corner_in_camera[0], corner_in_camera[1], corner_in_camera[2]
        projected = camera_intrinsics @ np.array([right, -up, forward])
        corner_pixels.append((projected[0] / projected[2], projected[1] / projected[2]))
    pixel_xs = [pixel_x for pixel_x, _ in corner_pixels]
    pixel_ys = [pixel_y for _, pixel_y in corner_pixels]
    return [max(0, int(min(pixel_xs)) - margin_px), max(0, int(min(pixel_ys)) - margin_px),
            min(IMAGE_WIDTH, int(max(pixel_xs)) + margin_px), min(IMAGE_HEIGHT, int(max(pixel_ys)) + margin_px)]


def count_amber_pixels(crop_bgr: np.ndarray) -> int:
    """Pixels that look like a lit amber lamp: orange-yellow hue, saturated and bright."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, brightness = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return int(((hue >= AMBER_HUE_RANGE[0]) & (hue <= AMBER_HUE_RANGE[1]) & (saturation >= AMBER_MIN_SATURATION)
                & (brightness >= AMBER_MIN_BRIGHTNESS)).sum())


def contact_sheet(labelled_crops: list[tuple[int, int, np.ndarray]], columns: int = 10,
                  cell_height: int = 150) -> np.ndarray:
    """Crops in a grid, each labelled with its frame number and amber pixel count (e.g. "13 a46")."""
    cells = []
    for frame_index, amber_pixels, crop in labelled_crops:
        crop_height, crop_width = crop.shape[:2]
        cell_width = max(1, round(crop_width * cell_height / crop_height))
        cell = cv2.resize(crop, (cell_width, cell_height), interpolation=cv2.INTER_NEAREST)
        cv2.putText(cell, f"{frame_index} a{amber_pixels}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cells.append(cell)
    widest = max(cell.shape[1] for cell in cells)
    cells = [cv2.copyMakeBorder(cell, 0, 2, 0, widest - cell.shape[1] + 2, cv2.BORDER_CONSTANT) for cell in cells]
    rows = [np.hstack(cells[start:start + columns]) for start in range(0, len(cells), columns)]
    return np.vstack(rows)


def next_camera_image(frame_id: int):
    """The camera image for the world frame just ticked (skipping any older images still queued)."""
    while True:
        image = image_queue.get(timeout=10)
        if image.frame >= frame_id:
            return image


results = []
try:
    for blueprint_name in blueprint_names:
        vehicle_blueprint = blueprint_library.find(blueprint_name)
        if vehicle_blueprint.has_attribute("color"):
            vehicle_blueprint.set_attribute("color", VEHICLE_COLOR)
        for distance_m, ring_angle_deg in ring_angle_by_distance.items():
            parking_spot = carla.Location(RING_RADIUS_M * math.cos(math.radians(ring_angle_deg)),
                                          RING_RADIUS_M * math.sin(math.radians(ring_angle_deg)), 0.05)
            heading_along_ring = carla.Rotation(yaw=ring_angle_deg + 90.0)
            vehicle = world.try_spawn_actor(vehicle_blueprint, carla.Transform(parking_spot, heading_along_ring))
            if vehicle is None:
                print(blueprint_name, distance_m, "no spawn")
                continue
            vehicle.set_simulate_physics(False)
            vehicle.set_light_state(carla.VehicleLightState(
                carla.VehicleLightState.LeftBlinker | carla.VehicleLightState.RightBlinker))
            for _ in range(TEXTURE_WARMUP_TICKS):
                world.tick()
            while not image_queue.empty():
                image_queue.get()
            left, top, right, bottom = vehicle_box_in_image(vehicle)

            amber_counts, brightest, strip_crops = [], None, []
            for frame_index in range(FRAMES_PER_RUN):
                image = next_camera_image(world.tick())
                pixels_bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 4)
                vehicle_crop = pixels_bgra[top:bottom, left:right, :3].copy()
                amber_pixels = count_amber_pixels(vehicle_crop)
                amber_counts.append(amber_pixels)
                if frame_index < STRIP_FRAMES:
                    strip_crops.append((frame_index, amber_pixels, vehicle_crop))
                if brightest is None or amber_pixels > brightest[0]:
                    brightest = (amber_pixels, vehicle_crop)
            run_name = f"{blueprint_name}_{distance_m}m"
            cv2.imwrite(str(OUTPUT_DIR / f"{run_name}.png"), brightest[1])
            cv2.imwrite(str(OUTPUT_DIR / f"{run_name}_strip.png"), contact_sheet(strip_crops))

            amber_counts = np.array(amber_counts)
            lamp_lit = amber_counts > max(MIN_LIT_PIXELS, amber_counts.max() / 2)
            switch_on_frames = [i for i in range(1, FRAMES_PER_RUN) if lamp_lit[i] and not lamp_lit[i - 1]]
            period_s = (round(float(np.mean(np.diff(switch_on_frames))) * FRAME_SECONDS, 2)
                        if len(switch_on_frames) >= 2 else None)
            result = {"bp": blueprint_name, "dist_m": distance_m, "box": [right - left, bottom - top],
                      "lit_px_max": int(amber_counts.max()), "dark_px_min": int(amber_counts.min()),
                      "period_s": period_s, "duty_on": round(float(lamp_lit.mean()), 2),
                      "pattern": "".join("#" if lit else "." for lit in lamp_lit)}
            results.append(result)
            print(json.dumps(result))
            vehicle.destroy()
            world.tick()
finally:
    camera.stop()
    camera.destroy()
    world.apply_settings(original_settings)
    (OUTPUT_DIR / f"results{results_suffix}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
