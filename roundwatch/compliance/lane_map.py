"""Lane map: the roundabout's lanes as polygons in road coordinates, and where a point is in lane terms.

The lane map is the one place that knows the geometry. The rule engine and (later) the route
model ask it the same question through ``LaneMap.locate(x, y)``: zone (entry / ring / exit /
island / outside), leg, lane counted from the inside, angle around the ring, offset within the
lane and distance to the nearest lane line. Whether the map was built from the SUMO network
(exact, here) or by a lane model from camera images (Phase 4) does not matter to its users.

Coordinates are CARLA world metres. SUMO networks are converted the way CARLA's co-simulation
bridge converts vehicle positions: ``x = x_sumo - offset_x``, ``y = -(y_sumo - offset_y)``.

What is built from the network:

* ring lanes: the lanes of the ring edges, plus the junction lanes that connect ring to ring.
  In Town03 most of the ring is junction area, and SUMO numbers single-lane junction
  connections 0 whatever ring lane they belong to; their lane is taken from the ring lane
  they start from, not from that index.
* entry / exit lanes: the legs' edges, plus the junction lanes from an entry edge or to an exit
  edge. Lane fields of a junction connection describe the lane it starts from, so an exit
  connection says which ring lane the vehicle left from.
* lane lines: boundaries between neighbouring lanes of the ring and leg edges, solid where SUMO
  forbids passenger cars to change lanes (``changeLeft`` / ``changeRight``).

Where lanes overlap (junction connections crossing each other), ring wins over exit over entry,
then the nearest centreline: a point on the ring's tarmac is "in the ring". A connection from an
entry straight to an exit (Town03's R8 -> R28 right turn) loses to the entry lanes it overlaps:
where it and the way into the ring start together, the car has not chosen yet.

Usage:
    from roundwatch.compliance.lane_map import load_lane_map
    lane_map = load_lane_map("town03")
    pos = lane_map.locate(3.0, -21.5)        # LanePosition(zone="ring", lane_from_inside=1, ...)
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon

from roundwatch.paths import configure_sumo_environment, project_file
from roundwatch.simulation.maps import LegSpec, get_map

Point2 = Tuple[float, float]

ZONE_PRIORITY = {"ring": 0, "exit": 1, "entry": 2}  # lower wins where lanes overlap
BYPASS_PRIORITY = 3  # an entry -> exit turn that skips the ring loses to the entry lanes it overlaps
NEAR_LANE_M = 1.0  # a point this close outside every lane still belongs to the nearest one


def _sumolib():
    tools = str(configure_sumo_environment() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import sumolib  # noqa: WPS433 (needs SUMO_HOME on sys.path first)

    return sumolib


@dataclass(frozen=True)
class Leg:
    name: str
    angle_deg: float          # direction of the leg seen from the ring centre (CARLA frame)
    entry_edge: Optional[str]  # None: the ring cannot be entered from this road
    exit_edge: Optional[str]   # None: the ring cannot be left onto this road (not counted as an exit)

    @property
    def is_entry(self) -> bool:
        return self.entry_edge is not None

    @property
    def is_exit(self) -> bool:
        return self.exit_edge is not None


@dataclass(frozen=True)
class LaneArea:
    """One lane (or junction connection) of the roundabout."""

    lane_id: str            # SUMO lane id, e.g. "-10_1" or ":1082_7_0"
    zone: str               # "entry" | "ring" | "exit"
    leg: Optional[str]      # leg name for entry/exit lanes
    lane_from_inside: int   # 0 = innermost (left in the direction of travel)
    lanes_here: int         # lanes of the road this lane belongs to
    width: float
    centreline: LineString
    polygon: Polygon
    is_connection: bool     # junction connection (SUMO internal lane), not a normal edge lane
    bypass: bool = False    # connection from an entry straight to an exit, without using the ring

    @property
    def priority(self) -> int:
        """Lower wins where lanes overlap: ring, exit, entry; an entry -> exit bypass last. Where
        a bypass and the way into the ring start together the car has not chosen yet: entry."""
        return BYPASS_PRIORITY if self.bypass else ZONE_PRIORITY[self.zone]


@dataclass(frozen=True)
class LaneLine:
    """Boundary between two neighbouring lanes of one edge."""

    edge_id: str
    between: Tuple[int, int]  # lane_from_inside of the lanes on each side
    solid: bool               # lane changes across it are forbidden
    line: LineString


@dataclass(frozen=True)
class LanePosition:
    zone: str                       # "entry" | "ring" | "exit" | "island" | "outside"
    leg: Optional[str]              # leg name in entry/exit zones
    lane_from_inside: Optional[int]  # 0 = innermost
    lanes_here: Optional[int]
    ring_angle: float               # degrees around the ring centre, atan2(y, x) in the CARLA frame
    radius_m: float                 # distance from the ring centre
    lateral_offset: Optional[float]  # -1 left/inner edge of the lane .. +1 right/outer edge
    dist_to_line_m: Optional[float]  # to the boundary with a neighbouring lane; None if no neighbour
    lane_id: Optional[str]          # SUMO lane id (debugging, comparison with ground truth)


@dataclass
class LaneMap:
    name: str
    centre: Point2
    island_radius: float    # smallest distance from the centre to the ring (the island may be oval)
    legs: Tuple[Leg, ...]
    lanes: Tuple[LaneArea, ...]
    lines: Tuple[LaneLine, ...]
    ring_lane_count: int
    _tree: STRtree = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._tree = STRtree([lane.polygon for lane in self.lanes])
        self._island = self._island_shape()

    def _island_shape(self) -> Polygon:
        """The central island: the hole the ring's lanes enclose around the centre (follows an
        oval ring); a circle of ``island_radius`` if the ring lanes don't close."""
        from shapely.ops import unary_union

        c = Point(self.centre)
        ring = unary_union([ln.polygon for ln in self.lanes if ln.zone == "ring"])
        for part in getattr(ring, "geoms", [ring]):
            for hole in part.interiors:
                island = Polygon(hole)
                if island.contains(c):
                    return island
        return c.buffer(self.island_radius)

    # --- queries ---------------------------------------------------------------------------
    def lanes_at(self, x: float, y: float) -> List[LaneArea]:
        """Every lane whose area contains (x, y), best first: zone priority, then normal lanes before
        junction connections (where a connection overlaps the start of a road, the road's lane is
        the better answer), then centreline distance."""
        p = Point(x, y)
        hits = [self.lanes[i] for i in self._tree.query(p, predicate="intersects")]
        return sorted(hits, key=lambda lane: (lane.priority, lane.is_connection, lane.centreline.distance(p)))

    def locate(self, x: float, y: float) -> LanePosition:
        """Where (x, y) is in lane terms."""
        dx, dy = x - self.centre[0], y - self.centre[1]
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        radius = math.hypot(dx, dy)

        hits = self.lanes_at(x, y)
        lane = hits[0] if hits else None
        if lane is None:
            p = Point(x, y)
            near = self._tree.query_nearest(p, max_distance=NEAR_LANE_M)
            if len(near) and not self._island.contains(p):
                lane = min((self.lanes[i] for i in near),
                           key=lambda ln: (ln.priority, ln.is_connection, ln.polygon.distance(p)))
        if lane is None:
            zone = "island" if self._island.contains(Point(x, y)) else "outside"
            return LanePosition(zone, None, None, None, angle, radius, None, None, None)

        lateral = self._lateral_offset(lane, x, y)
        return LanePosition(
            zone=lane.zone, leg=lane.leg, lane_from_inside=lane.lane_from_inside, lanes_here=lane.lanes_here,
            ring_angle=angle, radius_m=radius, lateral_offset=lateral,
            dist_to_line_m=self._dist_to_line(lane, lateral), lane_id=lane.lane_id,
        )

    @staticmethod
    def _lateral_offset(lane: LaneArea, x: float, y: float) -> float:
        """Signed offset from the centreline in half-widths; + is the right side in the direction
        of travel (the outer side on the ring). CARLA's y axis is mirrored, so "right" is the
        mathematically left normal here."""
        p = Point(x, y)
        s = lane.centreline.project(p)
        a = lane.centreline.interpolate(max(0.0, s - 0.5))
        b = lane.centreline.interpolate(min(lane.centreline.length, s + 0.5))
        tx, ty = b.x - a.x, b.y - a.y
        norm = math.hypot(tx, ty) or 1.0
        c = lane.centreline.interpolate(s)
        side = (-ty * (x - c.x) + tx * (y - c.y)) / norm
        return side / (lane.width / 2.0)

    @staticmethod
    def _dist_to_line(lane: LaneArea, lateral: float) -> Optional[float]:
        half = lane.width / 2.0
        dists = []
        if lane.lane_from_inside > 0:                      # neighbour on the left / inner side
            dists.append(half * (1.0 + lateral))
        if lane.lane_from_inside < lane.lanes_here - 1:    # neighbour on the right / outer side
            dists.append(half * (1.0 - lateral))
        return max(0.0, min(dists)) if dists else None

    def ring_lane_radius(self, lane_from_inside: int, angle_deg: float) -> float:
        """Distance from the centre to the centreline of ring lane ``lane_from_inside`` at
        ``angle_deg`` (atan2 in the CARLA frame). Follows the real ring: Town03's uneven one, an oval."""
        profiles = self.__dict__.setdefault("_radius_profiles", {})
        if lane_from_inside not in profiles:
            profiles[lane_from_inside] = self._radius_profile(lane_from_inside)
        bins = profiles[lane_from_inside]
        a = (angle_deg % 360.0)
        i = int(math.floor(a)) % 360
        t = a - math.floor(a)
        return float(bins[i] * (1.0 - t) + bins[(i + 1) % 360] * t)

    def _radius_profile(self, lane_from_inside: int) -> np.ndarray:
        """Median centreline radius per 1-degree bin, gaps filled around the circle."""
        cx, cy = self.centre
        samples: Dict[int, List[float]] = {}
        for lane in self.lanes:
            if lane.zone != "ring" or lane.lane_from_inside != lane_from_inside:
                continue
            line = lane.centreline
            for s in np.arange(0.0, line.length + 0.25, 0.25):
                p = line.interpolate(min(s, line.length))
                a = math.degrees(math.atan2(p.y - cy, p.x - cx)) % 360.0
                samples.setdefault(int(round(a)) % 360, []).append(math.hypot(p.x - cx, p.y - cy))
        if not samples:
            raise ValueError(f"{self.name}: no ring lane {lane_from_inside}")
        known = sorted(samples)
        vals = np.array([float(np.median(samples[k])) for k in known])
        xs = np.array(known, dtype=float)
        # periodic interpolation over the empty bins
        xs_ext = np.concatenate([xs - 360.0, xs, xs + 360.0])
        vals_ext = np.concatenate([vals, vals, vals])
        return np.interp(np.arange(360, dtype=float), xs_ext, vals_ext)

    def leg_by_name(self, name: str) -> Leg:
        return next(leg for leg in self.legs if leg.name == name)

    @property
    def exits(self) -> Tuple[Leg, ...]:
        """Legs the ring can be left onto, in the direction of travel."""
        return tuple(leg for leg in self.legs if leg.is_exit)

    @property
    def angle_decreases(self) -> bool:
        """True if the ring angle decreases in the direction of travel (clockwise in the CARLA
        frame, the usual case for right-hand traffic). Read from the order of the legs."""
        legs = self.legs
        return sum((a.angle_deg - b.angle_deg) % 360.0 for a, b in zip(legs, legs[1:] + legs[:1])) <= 360.0 + 1e-6

    def travelled_deg(self, from_angle: float, to_angle: float) -> float:
        """Degrees around the ring from ``from_angle`` to ``to_angle`` in the direction of travel."""
        return (from_angle - to_angle) % 360.0 if self.angle_decreases else (to_angle - from_angle) % 360.0

    def previous_exit(self, entry_leg: str, exit_leg: str) -> Optional[str]:
        """The exit just before ``exit_leg`` for a car from ``entry_leg``; None for the 1st exit."""
        names = [leg.name for leg in self.legs]
        i, prev = names.index(entry_leg), None
        for k in range(1, len(names) + 1):
            leg = self.legs[(i + k) % len(names)]
            if leg.name == exit_leg:
                return prev
            if leg.is_exit:
                prev = leg.name
        return prev

    def exit_number(self, entry_leg: str, exit_leg: str) -> int:
        """Which exit ``exit_leg`` is for a vehicle that entered from ``entry_leg``: 1 = first exit.

        Counts only roads that can be left onto, in the direction of travel, so passing an
        entry-only road does not count. Leaving where it entered (a U-turn) is the last exit,
        ``len(self.exits)``.
        """
        names = [leg.name for leg in self.legs]
        start, end = names.index(entry_leg), names.index(exit_leg)
        if not self.legs[end].is_exit:
            raise ValueError(f"{self.name}: leg {exit_leg} is not an exit")
        steps = (end - start) % len(names) or len(names)
        return sum(self.legs[(start + k) % len(names)].is_exit for k in range(1, steps + 1))


# --- building from a SUMO network --------------------------------------------------------------

def _lane_change_rules(net_file: Path) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """lane id -> (changeLeft, changeRight) attributes (sumolib does not read them)."""
    rules = {}
    for _, elem in ET.iterparse(str(net_file), events=("end",)):
        if elem.tag == "lane":
            left, right = elem.get("changeLeft"), elem.get("changeRight")
            if left is not None or right is not None:
                rules[elem.get("id")] = (left, right)
        elif elem.tag == "edge":
            elem.clear()
    return rules


def _passenger_may_cross(rule: Optional[str]) -> bool:
    if rule is None:
        return True
    classes = rule.split()
    return "all" in classes or "passenger" in classes


def _fit_circle(points: np.ndarray) -> Tuple[Point2, float]:
    """Least-squares circle (Kasa) through 2-D points: (centre, radius)."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    (cx2, cy2, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = cx2 / 2.0, cy2 / 2.0
    return (float(cx), float(cy)), float(math.sqrt(c + cx ** 2 + cy ** 2))


def _boundary(right: LineString, left: LineString, samples: int = 24) -> LineString:
    """Line halfway between two neighbouring lane centrelines."""
    pts = []
    for t in np.linspace(0.0, 1.0, samples):
        a = right.interpolate(t, normalized=True)
        b = left.interpolate(t, normalized=True)
        pts.append(((a.x + b.x) / 2.0, (a.y + b.y) / 2.0))
    return LineString(pts)


def _path_to_ring(net, leg_edge: str, ring_edges: Sequence[str], towards_ring: bool) -> List[str]:
    """Edges of a leg: ``leg_edge`` plus the non-ring edges on the shortest path between it and
    the nearest ring edge (towards the ring for an entry, from the ring for an exit)."""
    leg = net.getEdge(leg_edge)
    best: Optional[List[str]] = None
    best_cost = math.inf
    for ring_id in ring_edges:
        ring = net.getEdge(ring_id)
        path, cost = net.getShortestPath(leg, ring) if towards_ring else net.getShortestPath(ring, leg)
        if path and cost < best_cost:
            best, best_cost = [e.getID() for e in path], cost
    if best is None:
        return [leg_edge]
    return [e for e in best if e not in ring_edges]


def build_lane_map(name: str, net_file: str | Path, legs: Sequence[LegSpec], ring_edges: Sequence[str]) -> LaneMap:
    """Lane map of one roundabout from its SUMO network.

    ``legs`` and ``ring_edges`` say which edges form the roundabout (the network may contain a
    whole town); legs in the direction of travel.
    """
    net_file = project_file(net_file)
    sumolib = _sumolib()
    net = sumolib.net.readNet(str(net_file), withInternal=True)
    ox, oy = net.getLocationOffset()

    def carla(points) -> List[Point2]:
        return [(px - ox, -(py - oy)) for px, py, *_ in points]

    ring_edges = tuple(ring_edges)
    ring_lane_count = net.getEdge(ring_edges[0]).getLaneNumber()
    edge_role: Dict[str, Tuple[str, Optional[str]]] = {e: ("ring", None) for e in ring_edges}
    for leg in legs:
        # A leg can be several edges: in networks converted from OpenDRIVE (Town03) short linking
        # edges sit between the leg's main edge and the ring. Take every edge on SUMO's shortest
        # path from the entry edge to the ring, and from the ring to the exit edge.
        if leg.entry_edge:
            for edge_id in _path_to_ring(net, leg.entry_edge, ring_edges, towards_ring=True):
                edge_role.setdefault(edge_id, ("entry", leg.name))
        if leg.exit_edge:
            for edge_id in _path_to_ring(net, leg.exit_edge, ring_edges, towards_ring=False):
                edge_role.setdefault(edge_id, ("exit", leg.name))

    def from_inside(lane) -> Tuple[int, int]:
        n = lane.getEdge().getLaneNumber()
        return n - 1 - lane.getIndex(), n

    lanes: List[LaneArea] = []

    def add(lane_id: str, zone: str, leg: Optional[str], index_from_inside: int, lanes_here: int,
            width: float, shape, is_connection: bool, bypass: bool = False) -> None:
        pts = carla(shape)
        if len(pts) < 2 or LineString(pts).length < 1e-3:
            return
        centreline = LineString(pts)
        polygon = centreline.buffer(width / 2.0, cap_style="flat")
        lanes.append(LaneArea(lane_id, zone, leg, index_from_inside, lanes_here, width, centreline,
                              polygon, is_connection, bypass))

    # Normal lanes of the ring and the legs
    for edge_id, (zone, leg) in edge_role.items():
        for lane in net.getEdge(edge_id).getLanes():
            k, n = from_inside(lane)
            add(lane.getID(), zone, leg, k, n, lane.getWidth(), lane.getShape(), False)

    # Junction connections: classify by the normal lanes they connect, following chains of
    # internal lanes (SUMO splits a connection at internal junctions).
    via: Dict[str, Tuple[object, object]] = {}
    for edge in net.getEdges(withInternal=True):
        for conns in edge.getOutgoing().values():
            for conn in conns:
                if conn.getViaLaneID():
                    via[conn.getViaLaneID()] = (conn.getFromLane(), conn.getToLane())

    def origin(lane):
        seen = set()
        while lane.getID().startswith(":") and lane.getID() in via and lane.getID() not in seen:
            seen.add(lane.getID())
            lane = via[lane.getID()][0]
        return lane

    for lane_id, (_, to_lane) in via.items():
        start = origin(net.getLane(lane_id))
        end = to_lane
        while end.getID().startswith(":"):  # walk forward to the next normal lane
            nxt = [c.getToLane() for c in end.getOutgoing()]
            if not nxt:
                break
            end = nxt[0]
        from_role = edge_role.get(start.getEdge().getID())
        to_role = edge_role.get(end.getEdge().getID())
        if from_role is None or to_role is None:
            continue  # connection to/from a road that is not part of the modelled roundabout
        if to_role[0] == "exit":
            zone, leg = "exit", to_role[1]
        elif from_role[0] == "entry":
            zone, leg = "entry", from_role[1]
        elif from_role[0] == "ring" and to_role[0] == "ring":
            zone, leg = "ring", None
        else:
            continue  # e.g. exit -> entry (U-turn)
        k, n = from_inside(start)
        internal = net.getLane(lane_id)
        bypass = zone == "exit" and from_role[0] == "entry"
        add(lane_id, zone, leg, k, n, internal.getWidth(), internal.getShape(), True, bypass)

    # Ring centre and island from the ring's own lanes
    ring_pts = np.array([p for ln in lanes if ln.zone == "ring" and not ln.is_connection
                         for p in ln.centreline.coords])
    centre, _ = _fit_circle(ring_pts)
    inner = [ln for ln in lanes if ln.zone == "ring" and ln.lane_from_inside == 0]
    c = Point(centre)
    island_radius = min(c.distance(ln.polygon.exterior) for ln in inner) if inner else 0.0

    # Legs: direction of the leg's axis (midway between the entry's end and the exit's start;
    # just the one that exists for an entry-only or exit-only road)
    leg_objs = []
    for leg in legs:
        ends = []
        if leg.entry_edge:
            ends += [carla(lane.getShape())[-1] for lane in net.getEdge(leg.entry_edge).getLanes()]
        if leg.exit_edge:
            ends += [carla(lane.getShape())[0] for lane in net.getEdge(leg.exit_edge).getLanes()]
        mx, my = np.mean(ends, axis=0)
        angle = math.degrees(math.atan2(my - centre[1], mx - centre[0])) % 360.0
        leg_objs.append(Leg(leg.name, round(float(angle), 1), leg.entry_edge, leg.exit_edge))

    # Lane lines between neighbouring lanes of ring and leg edges
    rules = _lane_change_rules(net_file)
    lines: List[LaneLine] = []
    for edge_id in edge_role:
        edge_lanes = net.getEdge(edge_id).getLanes()
        n = len(edge_lanes)
        for right, left in zip(edge_lanes, edge_lanes[1:]):  # SUMO index 0 is the rightmost lane
            solid = not (_passenger_may_cross(rules.get(right.getID(), (None, None))[0])
                         and _passenger_may_cross(rules.get(left.getID(), (None, None))[1]))
            line = _boundary(LineString(carla(right.getShape())), LineString(carla(left.getShape())))
            lines.append(LaneLine(edge_id, (n - 1 - left.getIndex(), n - 1 - right.getIndex()), solid, line))

    return LaneMap(name=name, centre=centre, island_radius=island_radius, legs=tuple(leg_objs),
                   lanes=tuple(lanes), lines=tuple(lines), ring_lane_count=ring_lane_count)


@lru_cache(maxsize=None)
def load_lane_map(map_name: str) -> LaneMap:
    """Lane map of a registered map (roundwatch.simulation.maps), built from its SUMO network
    and the legs and ring edges its MapSpec lists (cached per process)."""
    spec = get_map(map_name)
    return build_lane_map(map_name, spec.sumo_net, spec.legs, spec.ring_edges)
