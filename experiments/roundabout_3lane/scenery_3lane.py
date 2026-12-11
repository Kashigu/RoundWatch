"""Runtime CARLA scenery for the 3-lane experiment map (a 3-lane variant of roundwatch/simulation/scenery.py).

roundwatch's ``decorate_roundabout`` assumes 2 ring lanes (one dashed divider, the island one lane
inside the ring shape, street lights two lanes outside). This copy places everything from an
N-lane ring: the island edge, N-1 dashed dividers, the curb, the lights, and props pushed out
for the wider carriageway and the camera poles 40 m from the centre. It reuses the helpers and
assets of the original module; nothing there is changed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from roundwatch.simulation.scenery import (
    BOLLARD, BUILDINGS, BUSHES, CURB_SCALE, CURB_W, CYPRESS, DASH, GIVEWAY_SCALE, GROUND_SCALE,
    HIGHWAY_LIGHT, ISLAND_GRASS_SCALE, ISLAND_LINE_GAP, ISLAND_Z, MARK_SCALE, MARK_STEP, MARK_Z, PLANE,
    PLANE_PITCH, PLANE_SIZE, STREET_LIGHT, TREES, Scenery, _grid_tiles, _offset_polyline, _sample,
    _Spawner, give_way_lines, splitter_islands,
)

Pt = Tuple[float, float]
PAINT_RADIUS = 72.0     # wider ring and poles further out: paint further than the 2-lane maps
ISLAND_RADIUS = 72.0


@dataclass(frozen=True)
class RingN:
    """Circular ring with ``lanes`` lanes in the SUMO frame; ``island_r`` is the island's edge."""

    centre: Pt = (0.0, 0.0)
    island_r: float = 20.0
    lanes: int = 3
    lane_w: float = 4.0

    @property
    def outer_r(self) -> float:
        return self.island_r + self.lanes * self.lane_w

    def circle(self, r: float, n: int = 360) -> List[Pt]:
        """Closed polyline at radius r, counter-clockwise (SUMO frame)."""
        return [(self.centre[0] + r * math.cos(2 * math.pi * k / n), self.centre[1] + r * math.sin(2 * math.pi * k / n))
                for k in range(n + 1)]


def marking_polylines_n(net: Any, ring: RingN) -> List[Tuple[List[Pt], Optional[Tuple[float, float]]]]:
    lines: List[Tuple[List[Pt], Optional[Tuple[float, float]]]] = [(ring.circle(ring.island_r), None)]
    for k in range(1, ring.lanes):                        # dashed dividers between ring lanes
        lines.append((ring.circle(ring.island_r + k * ring.lane_w), DASH))
    for edge in net.getEdges():
        eid = edge.getID()
        lanes = edge.getLanes()
        if eid.startswith("ring_"):
            lane0 = lanes[0]                              # outer lane: its right border is the outer edge
            lines.append((_offset_polyline(lane0.getShape(), lane0.getWidth() / 2.0), None))
        elif eid.startswith(("in_", "out_")):
            for lane in lanes:                            # entry lanes are separated by solid lines
                shape, w = lane.getShape(), lane.getWidth() / 2.0
                lines.append((_offset_polyline(shape, w), None))
                if lane.getIndex() == len(lanes) - 1:
                    lines.append((_offset_polyline(shape, -w), None))
    return lines


def decorate_roundabout_3lane(client: Any, world: Any, net_file: str, ring: RingN = RingN(), seed: int = 7) -> Scenery:
    import sumolib

    world = client.get_world()
    net = sumolib.net.readNet(net_file)
    ox, oy = net.getLocationOffset()

    def to_carla(p: Pt) -> Pt:
        return (p[0] - ox, -(p[1] - oy))

    def rel(p: Pt) -> Pt:
        return p[0] - ring.centre[0], p[1] - ring.centre[1]

    ccx, ccy = to_carla(ring.centre)

    def around(r: float, a: float) -> Pt:
        return ccx + r * math.cos(a), ccy + r * math.sin(a)

    sp = _Spawner(client, world, to_carla)
    rng = random.Random(seed)
    plane_mark = sp.mesh_bp(PLANE, MARK_SCALE)
    plane_ground = sp.mesh_bp(PLANE, GROUND_SCALE)

    # 1. Grass ground
    gw, gh = PLANE_SIZE[0] * GROUND_SCALE, PLANE_SIZE[1] * GROUND_SCALE
    ground, extent = [], 160.0
    x = -extent
    while x < extent:
        y = -extent
        while y < extent:
            ground.append((plane_ground, sp.tf(ccx + x + gw / 2, ccy + y + gh / 2, -0.06 - 0.1 * GROUND_SCALE, pitch=PLANE_PITCH)))
            y += gh
        x += gw
    sp.paint(ground, (72, 112, 48), noise=16, seed=seed)

    # 2. Road markings
    def keep(p: Pt) -> bool:
        return math.hypot(*rel(p)) <= PAINT_RADIUS

    tiles = []
    for poly, dash in marking_polylines_n(net, ring):
        for p, heading in _sample(poly, MARK_STEP, dash, keep):
            cx, cy = to_carla(p)
            tiles.append((plane_mark, sp.tf(cx, cy, MARK_Z, yaw=-math.degrees(heading), pitch=PLANE_PITCH)))
    plane_giveway = sp.mesh_bp(PLANE, GIVEWAY_SCALE)
    gstep = PLANE_SIZE[0] * GIVEWAY_SCALE
    for line in give_way_lines(net):
        for p, heading in _sample(line, gstep, (2 * gstep, gstep)):
            cx, cy = to_carla(p)
            tiles.append((plane_giveway, sp.tf(cx, cy, MARK_Z, yaw=-math.degrees(heading), pitch=PLANE_PITCH)))
    sp.paint(tiles, (235, 235, 230))

    # 2b. Raised splitter islands and the central-island curb
    plane_curb = sp.mesh_bp(PLANE, CURB_SCALE)
    plane_igrass = sp.mesh_bp(PLANE, ISLAND_GRASS_SCALE)
    curb_tiles, grass_tiles = [], []
    cstep = PLANE_SIZE[0] * CURB_SCALE
    islands = splitter_islands(net, max_r=ISLAND_RADIUS, centre=ring.centre)
    for edge, poly in islands:
        curb_line = poly.buffer(-CURB_W / 2.0)
        for part in getattr(curb_line, "geoms", [curb_line]):
            for p, heading in _sample(list(part.exterior.coords), cstep):
                cx, cy = to_carla(p)
                curb_tiles.append((plane_curb, sp.tf(cx, cy, ISLAND_Z + 0.005, yaw=-math.degrees(heading), pitch=PLANE_PITCH)))
        axis = math.degrees(math.atan2(*reversed(rel(edge.getToNode().getCoord()))))
        gdu, gdv = PLANE_SIZE[0] * ISLAND_GRASS_SCALE, PLANE_SIZE[1] * ISLAND_GRASS_SCALE
        for p, a in _grid_tiles(poly.buffer(-0.05), axis, gdu, gdv):
            cx, cy = to_carla(p)
            grass_tiles.append((plane_igrass, sp.tf(cx, cy, ISLAND_Z, yaw=-math.degrees(a), pitch=PLANE_PITCH)))
    for p, heading in _sample(ring.circle(ring.island_r - ISLAND_LINE_GAP - CURB_W / 2.0), cstep):
        cx, cy = to_carla(p)
        curb_tiles.append((plane_curb, sp.tf(cx, cy, ISLAND_Z + 0.005, yaw=-math.degrees(heading), pitch=PLANE_PITCH)))
    sp.paint(grass_tiles, (88, 128, 56), noise=14, seed=seed + 1)
    sp.paint(curb_tiles, (196, 194, 186))

    # 3. Central island (20 m radius): fountain, two rings of bushes, cypresses, garden lamps
    props = [(sp.lib.find("static.prop.fountain"), sp.tf(ccx, ccy, 0.0))]
    for k in range(16):
        a = 2 * math.pi * (k + 0.5) / 16
        props.append((sp.mesh_bp(rng.choice(BUSHES)), sp.tf(*around(ring.island_r - 2.5, a), 0.0, yaw=rng.uniform(0, 360))))
    for k in range(8):
        a = 2 * math.pi * k / 8
        props.append((sp.mesh_bp(CYPRESS), sp.tf(*around(8.0, a), 0.0)))
        props.append((sp.mesh_bp(rng.choice(BUSHES)), sp.tf(*around(13.5, a + 0.4), 0.0, yaw=rng.uniform(0, 360))))
        props.append((sp.lib.find("static.prop.gardenlamp"), sp.tf(*around(11.0, a + 0.4), 0.0)))

    # 4. Splitter islands: double-arm lights and cypresses behind the camera poles (40 m), bollard at the nose
    from shapely.geometry import LineString

    for edge, poly in islands:
        axis = math.atan2(*reversed(rel(edge.getToNode().getCoord())))
        ux, uy = math.cos(axis), math.sin(axis)
        sx, sy = ring.centre

        def on_island(r: float, ux: float = ux, uy: float = uy, poly: Any = poly) -> Optional[Pt]:
            cut = LineString([(sx + r * ux - 10 * uy, sy + r * uy + 10 * ux), (sx + r * ux + 10 * uy, sy + r * uy - 10 * ux)])
            seg = cut.intersection(poly)
            return None if seg.is_empty else to_carla(tuple(seg.centroid.coords[0]))

        yaw_across = -math.degrees(axis) + 90.0
        for r in (48.0, 62.0):
            pt = on_island(r)
            if pt:
                for mesh in HIGHWAY_LIGHT:
                    props.append((sp.mesh_bp(mesh), sp.tf(pt[0], pt[1], ISLAND_Z, yaw=yaw_across)))
        for r in (55.0, 68.0):
            pt = on_island(r)
            if pt:
                props.append((sp.mesh_bp(CYPRESS), sp.tf(pt[0], pt[1], ISLAND_Z, yaw=rng.uniform(0, 360))))
        nose_r = min(math.hypot(*rel(c)) for c in poly.exterior.coords) + 0.8
        pt = on_island(nose_r)
        if pt:
            props.append((sp.mesh_bp(BOLLARD), sp.tf(pt[0], pt[1], ISLAND_Z, yaw=yaw_across)))

    # 5. Street lights 4.5 m outside the ring, trees along the approaches (clear of 3-lane entries)
    legs = []
    for e in net.getEdges():
        if e.getID().startswith("in_"):
            nx_, ny_ = to_carla(e.getToNode().getCoord())
            legs.append(math.degrees(math.atan2(ny_ - ccy, nx_ - ccx)))
    for leg in legs:
        for off in (-45.0, 45.0):
            a = math.radians(leg + off)
            props.append((sp.mesh_bp(STREET_LIGHT), sp.tf(*around(ring.outer_r + 4.5, a), 0.0, yaw=math.degrees(a) + 180.0)))
        rad = math.radians(leg)
        ux, uy, nx, ny = math.cos(rad), math.sin(rad), -math.sin(rad), math.cos(rad)
        for d in range(50, 120, 12):
            for side in (-1, 1):
                lat = side * rng.uniform(17.5, 20.0)
                props.append((sp.mesh_bp(rng.choice(TREES), rng.uniform(0.8, 1.1)),
                              sp.tf(ccx + d * ux + lat * nx, ccy + d * uy + lat * ny, 0.0, yaw=rng.uniform(0, 360))))

    # 6. Buildings in the quadrants between the legs, facing the roundabout
    for leg in legs:
        for r, da in ((68.0, 45.0), (95.0, 30.0), (95.0, 60.0)):
            a = math.radians(leg + da)
            props.append((sp.mesh_bp(rng.choice(BUILDINGS)), sp.tf(*around(r, a), 0.0, yaw=math.degrees(a) + 180.0)))
        for d in (56.0, 80.0):
            a = math.radians(leg + 45.0)
            bx, by = around(d - 12, a)
            props.append((sp.mesh_bp(rng.choice(BUSHES)), sp.tf(bx + 6, by, 0.0)))
    props.append((sp.lib.find("static.prop.busstop"), sp.tf(*to_carla((ring.centre[0] + 60.0, ring.centre[1] - 10.5)), 0.0, yaw=0.0)))
    props.append((sp.lib.find("static.prop.bench01"), sp.tf(*to_carla((ring.centre[0] - 60.0, ring.centre[1] + 10.0)), 0.0, yaw=180.0)))
    sp.batch(props)

    world.tick()
    return sp.scenery
