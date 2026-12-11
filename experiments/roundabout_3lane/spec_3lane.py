"""The 3-lane experiment map as a roundwatch MapSpec, registered only inside the running process.

``register()`` adds ``roundabout_3lane`` to ``roundwatch.simulation.maps.MAPS`` in memory, so
the recorder, the lane map, the perception stack and the evaluator can use it by name; the
registry file itself is not changed. ``dress_world_3lane`` replaces ``dress_world`` for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from build_3lane import DESIGN, NAME, OUT_DIR, ring_edge_id
from roundwatch.simulation.maps import MAPS, CameraPose, LegSpec, MapSpec

RING_EDGES = tuple(ring_edge_id(DESIGN, i) for i in range(len(DESIGN.legs)))
LEGS = tuple(LegSpec(name, f"in_{name}", f"out_{name}") for name, _, _ in DESIGN.legs)

# Poles on the splitter islands of SUMO legs N and S, 40 m from the centre (8 m beyond the ring's
# outer edge, like roundabout_oval), same height / pitch / FOV as the other maps. Leg names follow
# SUMO (+y = north), the cameras CARLA (-y = "south"): cam_south stands on leg N.
CAM_SOUTH = CameraPose((0.0, -40.0, 11.5), (-28.0, 90.0, 0.0))
CAM_NORTH = CameraPose((0.0, 40.0, 11.5), (-28.0, -90.0, 0.0))


def make_spec(seed: int = 101, out_dir: Path = OUT_DIR) -> MapSpec:
    return MapSpec(
        name=NAME,
        description="Experimental 3-lane roundabout (experiments/roundabout_3lane), not in the registry file",
        sumo_cfg=str(out_dir / f"s{seed}.sumocfg"),
        sumo_net=str(out_dir / f"{NAME}.net.xml"),
        xodr=str(out_dir / f"{NAME}.xodr"),
        cam_south=CAM_SOUTH,
        cam_north=CAM_NORTH,
        legs=LEGS,
        ring_edges=RING_EDGES,
        geometry={"center": (0.0, 0.0), "r_island": DESIGN.island_r, "r_inner": DESIGN.island_r + 2 * DESIGN.ring_lane_w,
                  "r_outer": DESIGN.outer_r},
        scenery=True,
        tracking_roi=((0.0, 0.0), 70.0),
    )


def register(seed: int = 101, out_dir: Path = OUT_DIR) -> MapSpec:
    spec = make_spec(seed, out_dir)
    MAPS[NAME] = spec
    return spec


def dress_world_3lane(client: Any, world: Any, spec: MapSpec) -> Any:
    from scenery_3lane import RingN, decorate_roundabout_3lane

    ring = RingN(centre=DESIGN.centre, island_r=DESIGN.island_r, lanes=DESIGN.ring_lanes, lane_w=DESIGN.ring_lane_w)
    return decorate_roundabout_3lane(client, world, spec.sumo_net, ring=ring)
