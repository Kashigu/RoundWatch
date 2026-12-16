"""Registry of the roundabout maps RoundWatch can co-simulate (CARLA + SUMO).

Each map bundles everything that differs between scenarios: the SUMO config, how CARLA gets
the world (a built-in town or an OpenDRIVE file it generates a mesh from), the two camera
poses, which SUMO edges form the roundabout (its legs and ring, from which the lane map is
built: roundwatch/compliance/lane_map.py), the old radius-based geometry used by
RoundaboutGeometry, and the ground-plane homography.

All positions are CARLA world coordinates (metres; the y axis is mirrored w.r.t. SUMO/netedit).
The registry itself imports nothing heavy (no ultralytics, cv2 or CARLA), so lightweight
modules such as the lane map can read it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from roundwatch.perception.homography import RoadwayHomography

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class CameraPose:
    position: Vec3   # (x, y, z) metres
    rotation: Vec3   # (pitch, yaw, roll) degrees


@dataclass(frozen=True)
class LegSpec:
    """One road meeting the roundabout, as SUMO edge ids in the direction of travel.

    A road the ring cannot be left onto (Town03's road 61) has no ``exit_edge``; a road that
    cannot be entered from has no ``entry_edge``. Only roads with an exit count when numbering
    exits ("1st exit", "2nd exit"). Where a leg is a chain of edges (networks converted from
    OpenDRIVE), give the outermost edge: the lane map follows the chain to the ring.
    """

    name: str
    entry_edge: Optional[str]
    exit_edge: Optional[str]

    @property
    def is_entry(self) -> bool:
        return self.entry_edge is not None

    @property
    def is_exit(self) -> bool:
        return self.exit_edge is not None


@dataclass(frozen=True)
class MapSpec:
    name: str
    sumo_cfg: str
    sumo_net: str                          # the network sumo_cfg runs (lane map, scenario routes)
    cam_south: CameraPose
    cam_north: CameraPose
    legs: Tuple[LegSpec, ...]              # every road at the roundabout, in the direction of travel
    ring_edges: Tuple[str, ...]            # SUMO edges of the ring itself
    geometry: Dict[str, Any]               # RoundaboutGeometry kwargs (old radius-based rules)
    carla_town: Optional[str] = None      # built-in CARLA map (e.g. "Town03_Opt")
    xodr: Optional[str] = None            # OpenDRIVE file -> client.generate_opendrive_world()
    homography_json: Optional[str] = None  # calibrated homographies; else derived from camera poses
    scenery: bool = False                  # dress the generated world (roundwatch/simulation/scenery.py)
    tracking_roi: Tuple[Tuple[float, float], float] = ((2.0, 6.0), 38.0)  # (centre, radius) where vehicles get IDs
    description: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def entry_legs(self) -> Tuple[LegSpec, ...]:
        return tuple(leg for leg in self.legs if leg.is_entry)

    @property
    def exit_legs(self) -> Tuple[LegSpec, ...]:
        return tuple(leg for leg in self.legs if leg.is_exit)


MAPS: Dict[str, MapSpec] = {
    "town03": MapSpec(
        name="town03",
        description="CARLA Town03 roundabout (SUMO net converted from Town03.xodr)",
        sumo_cfg="assets/sumo/roundabout.sumocfg",
        sumo_net="assets/sumo/Town03.net.xml",
        carla_town="Town03_Opt",
        cam_south=CameraPose((0.71, -26.2, 12.0), (-29.0, 88.0, 0.0)),
        cam_north=CameraPose((-2.31, 27.2, 12.0), (-29.0, -80.0, 0.0)),
        # Four roads named after their OpenDRIVE road ids, but only three exits: road 61 (west)
        # is entry-only. Its outbound lane (-61) is reached by a right turn from R28's approach
        # (-25) before the ring; nothing in the ring connects to it. R28 and R61 both join the
        # ring on edge -13. See work/guides/maps_explained.html.
        legs=(LegSpec("R28", "28", "-28"), LegSpec("R61", "61", None),
              LegSpec("R30", "30", "-30"), LegSpec("R8", "-8", "8")),
        ring_edges=("-10", "-11", "-13", "-14", "-35", "-36", "-37", "-9"),
        # RoundaboutGeometry defaults (centre (2, 6), 4 legs every 90 deg) were tuned by eye for
        # Town03 and are known to be off (real centre (-0.4, 0.4), 3 exits). Left as they are so
        # the old rule engine's baseline stays reproducible; 1.3 replaces it with the lane map.
        geometry={},
        homography_json="assets/configs/homography_town03.json",
    ),
    "roundabout_2lane": MapSpec(
        name="roundabout_2lane",
        description="Synthetic 2-lane roundabout (tools/build_roundabout_2lane.py), CARLA world generated from OpenDRIVE",
        sumo_cfg="assets/sumo/roundabout_2lane/roundabout_2lane.sumocfg",
        sumo_net="assets/sumo/roundabout_2lane/roundabout_2lane.net.xml",
        xodr="assets/sumo/roundabout_2lane/roundabout_2lane.xodr",
        # Poles on the centre line of the south / north approaches, 30 m from the centre
        cam_south=CameraPose((0.0, -30.0, 12.0), (-29.0, 90.0, 0.0)),
        cam_north=CameraPose((0.0, 30.0, 12.0), (-29.0, -90.0, 0.0)),
        # Leg names follow SUMO (+y = north), the cameras CARLA (-y = "south"): cam_south stands on leg N.
        legs=(LegSpec("E", "in_E", "out_E"), LegSpec("N", "in_N", "out_N"),
              LegSpec("W", "in_W", "out_W"), LegSpec("S", "in_S", "out_S")),
        ring_edges=("ring_EN", "ring_NW", "ring_WS", "ring_SE"),
        geometry={"center": (0.0, 0.0), "r_island": 14.0, "r_inner": 18.0, "r_outer": 22.0},
        scenery=True,
        tracking_roi=((0.0, 0.0), 60.0),
    ),
    "roundabout_oval": MapSpec(
        name="roundabout_oval",
        description="roundabout_2lane's layout made deliberately different (tools/build_roundabout_2lane.py "
                    "--design roundabout_oval): off-origin, elliptical, narrower lanes, uneven legs",
        sumo_cfg="assets/sumo/roundabout_oval/roundabout_oval.sumocfg",
        sumo_net="assets/sumo/roundabout_oval/roundabout_oval.net.xml",
        xodr="assets/sumo/roundabout_oval/roundabout_oval.xodr",
        # Centre CARLA (150, 90). Poles on the splitter islands of SUMO legs N and S, 8 m beyond the
        # ring's outer edge (30.4 m from the centre), looking at the centre.
        cam_south=CameraPose((144.73, 60.10, 12.0), (-29.0, 80.0, 0.0)),
        cam_north=CameraPose((155.27, 119.90, 12.0), (-29.0, -100.0, 0.0)),
        legs=(LegSpec("E", "in_E", "out_E"), LegSpec("N", "in_N", "out_N"),
              LegSpec("W", "in_W", "out_W"), LegSpec("S", "in_S", "out_S")),
        ring_edges=("ring_EN", "ring_NW", "ring_WS", "ring_SE"),
        # Best circle the old radius rules can use: correct centre and leg angles, radii averaged
        # around the ellipse (ring centreline 17-21.5 m, mean 19.05 m; lanes 3.5 m). A circle can't
        # follow an ellipse, which is the point of this map.
        geometry={"center": (150.0, 90.0), "r_island": 15.6, "r_inner": 19.1, "r_outer": 22.6,
                  "leg_angles": [350.0, 260.0, 175.0, 80.0]},
        scenery=True,
        tracking_roi=((150.0, 90.0), 60.0),
        # Ring outline for the runtime scenery (SUMO frame), as built by the design
        extra={"ring": {"centre": (150.0, -90.0), "semi_axes": (21.5, 17.0), "rotation_deg": 55.0, "lane_w": 3.5}},
    ),
}


def get_map(name: str) -> MapSpec:
    try:
        return MAPS[name]
    except KeyError:
        raise ValueError(f"Unknown map {name!r}; available: {', '.join(MAPS)}") from None


def homography_from_pose(cam: CameraPose, w: int = 1280, h: int = 720, fov: float = 90.0) -> RoadwayHomography:
    """Ground-plane homography (pixel <-> road) computed exactly from the camera pose."""
    from roundwatch.perception.homography import RoadwayHomography
    from roundwatch.perception.tracker import pixel_to_road_ray

    corners = [(0.1 * w, 0.6 * h), (0.9 * w, 0.6 * h), (0.9 * w, 0.95 * h), (0.1 * w, 0.95 * h)]
    dst = []
    for u, v in corners:
        pt = pixel_to_road_ray(u, v, cam.position, cam.rotation, fov=fov, w=w, h=h)
        if pt is None:
            raise ValueError("Camera does not see the ground at the homography reference pixels")
        dst.append(pt)
    return RoadwayHomography(corners, dst)


def load_homographies(spec: MapSpec, w: int = 1280, h: int = 720) -> Tuple[RoadwayHomography, RoadwayHomography]:
    """(south, north) homographies: calibrated file if the map has one, else derived from the poses."""
    from roundwatch.perception.homography import RoadwayHomography

    if spec.homography_json and Path(spec.homography_json).exists():
        with open(spec.homography_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        hs, hn = RoadwayHomography(), RoadwayHomography()
        if "cameras_720" in cfg:
            for hom, key in ((hs, "cam_south"), (hn, "cam_north")):
                hom.H = np.array(cfg["cameras_720"][key]["H_matrix"], dtype=np.float64)
                hom.H_inv = np.array(cfg["cameras_720"][key]["H_inv_matrix"], dtype=np.float64)
            return hs, hn
        hs.H = np.array(cfg["H_matrix"], dtype=np.float64)
        hs.H_inv = np.array(cfg["H_inv_matrix"], dtype=np.float64)
        return hs, hs
    return homography_from_pose(spec.cam_south, w, h), homography_from_pose(spec.cam_north, w, h)


def load_carla_world(client: Any, spec: MapSpec) -> Any:
    """Make the CARLA server run this map's world and return it."""
    import carla  # imported lazily so the registry is usable without the CARLA API

    if spec.xodr:
        xodr_text = Path(spec.xodr).read_text(encoding="utf-8")
        params = carla.OpendriveGenerationParameters(
            vertex_distance=1.0,
            max_road_length=200.0,
            wall_height=0.0,
            additional_width=0.0,  # >0 widens roads but not junction connectors -> stepped edges
            smooth_junctions=True,
            enable_mesh_visibility=True,
            enable_pedestrian_navigation=False,
        )
        return client.generate_opendrive_world(xodr_text, params)

    current = client.get_world().get_map().name
    if spec.carla_town and spec.carla_town.replace("_Opt", "") not in current:
        return client.load_world(spec.carla_town)
    return client.get_world()


def dress_world(client: Any, world: Any, spec: MapSpec) -> Optional[Any]:
    """Spawn the map's runtime scenery (buildings, markings, ...) if it has any. Returns a Scenery handle."""
    if not spec.scenery:
        return None
    from roundwatch.simulation.scenery import RingOutline, decorate_roundabout

    ring = RingOutline(**spec.extra["ring"]) if "ring" in spec.extra else None  # default: circle at the origin
    return decorate_roundabout(client, world, spec.sumo_net, ring=ring)
