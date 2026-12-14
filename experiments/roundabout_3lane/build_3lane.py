"""Build an experimental 3-lane roundabout (SUMO network + OpenDRIVE) and labelled 3-lane traffic.

Standalone experiment: it does not change tools/build_roundabout_2lane.py or the map registry.
Everything it writes goes to work/experiments/roundabout_3lane/ (git-ignored).

Layout (SUMO frame, +y = north; CARLA mirrors y):
    circle centred at (0, 0), 3 ring lanes of 4 m: island < 20 m | inner 20-24 | middle 24-28 |
    outer 28-32 m. Four legs every 90 deg, 80 m long. Legs E and W have 3-lane entries, N and S
    2-lane entries (decision 2: either is allowed). Exits are 1 lane, reached from the outer
    ring lane only. Entry lanes are separated by solid lines and feed the ring like this:

        3-lane entry   right -> outer, middle -> middle, left -> inner
        2-lane entry   right -> outer, left -> middle or inner

    The lane-to-lane connections are written explicitly (.con.xml) so netconvert does not guess.

Lane use (Art. 14.º-A n.º 1, with the project's 3-lane decisions):
    exit 1   outer lane
    exit 2   middle lane, outer lane after passing exit 1
    exit 3+  inner lane, middle lane after passing exit n-2, outer lane after passing exit n-1

Driver kinds in the demand (label in the vehicle id, like roundabout_2lane):
    c_exit1        exit 1 in the outer lane                         COMPLIANT_EXIT1
    c_exit2plus    exit 2 / 3 following the lane plan above          COMPLIANT_EXIT2PLUS
    outer_misuse   exit 2 / 3 in the outer lane from the start       INF_OUTER_MISUSE
    middle_misuse  exit 3 in the middle lane before exit 1           INF_MIDDLE_MISUSE (new)

SUMO's own lane changing will not follow the plan on its own (a 2-lane entry's left lane lands
in the middle lane, and strategic changes happen late), so ``lane_plan`` is applied with TraCI
while the traffic runs (see run_benchmark.py). It is also written to plan.json.

Usage:
    python experiments/roundabout_3lane/build_3lane.py                 # network + demand (seed 101)
    python experiments/roundabout_3lane/build_3lane.py --seed 102 --demand-only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from roundwatch.paths import WORK_DIR, sumo_binary

Pt = Tuple[float, float]
OUT_DIR = WORK_DIR / "experiments" / "roundabout_3lane"
NAME = "roundabout_3lane"

SPEED_RING = 8.33       # 30 km/h
SPEED_APPROACH = 13.89  # 50 km/h
NO_CHANGE = "emergency authority"  # vClasses still allowed to cross a solid line


@dataclass(frozen=True)
class Design3:
    """Geometry of the 3-lane roundabout (SUMO frame, metres, degrees counter-clockwise)."""

    name: str = NAME
    centre: Pt = (0.0, 0.0)
    ring_lanes: int = 3
    ring_lane_w: float = 4.0
    island_r: float = 20.0
    approach_lane_w: float = 3.5
    leg_length: float = 80.0
    # (name, angle, entry lanes), counter-clockwise = circulation order for right-hand traffic
    legs: Tuple[Tuple[str, float, int], ...] = (("E", 0.0, 3), ("N", 90.0, 2), ("W", 180.0, 3), ("S", 270.0, 2))
    splitter_w: float = 3.0

    @property
    def centreline_r(self) -> float:
        """Radius of the ring edges' shape: spreadType="center" centres the lanes on it."""
        return self.island_r + self.ring_lanes * self.ring_lane_w / 2.0

    @property
    def outer_r(self) -> float:
        return self.island_r + self.ring_lanes * self.ring_lane_w

    def lane_centre_r(self, sumo_index: int) -> float:
        """Radius of a ring lane's centre (SUMO index: 0 = outer)."""
        from_inside = self.ring_lanes - 1 - sumo_index
        return self.island_r + (from_inside + 0.5) * self.ring_lane_w

    def pt(self, r: float, deg: float) -> Pt:
        rad = math.radians(deg)
        return self.centre[0] + r * math.cos(rad), self.centre[1] + r * math.sin(rad)

    def splitter_profile(self) -> Tuple[float, float, float]:
        r = self.outer_r
        return r + 14.0, r + 7.0, r + 2.5

    def splitter_half_width(self, r: float) -> float:
        _, full, nose = self.splitter_profile()
        if r >= full:
            return self.splitter_w / 2.0
        return 0.4 + (self.splitter_w / 2.0 - 0.4) * (r - nose) / (full - nose)


DESIGN = Design3()


def _fmt(points) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def ring_edge_id(d: Design3, i: int) -> str:
    a = d.legs[i % len(d.legs)][0]
    b = d.legs[(i + 1) % len(d.legs)][0]
    return f"ring_{a}{b}"


def _entry_lane_xml(n: int) -> str:
    """Solid lines between all entry lanes: the lane picked on arrival is kept into the ring."""
    out = []
    for k in range(n):
        attrs = []
        if k < n - 1:
            attrs.append(f'changeLeft="{NO_CHANGE}"')
        if k > 0:
            attrs.append(f'changeRight="{NO_CHANGE}"')
        out.append(f'        <lane index="{k}" {" ".join(attrs)}/>')
    return "\n".join(out)


def write_plain_xml(out_dir: Path, d: Design3 = DESIGN) -> Tuple[Path, Path, Path]:
    nodes, edges, conns = [], [], []
    r_c = d.centreline_r
    for name, ang, n_in in d.legs:
        rx, ry = d.pt(r_c, ang)
        far_r = r_c + d.leg_length
        fx, fy = d.pt(far_r, ang)
        nodes.append(f'    <node id="ring_{name}" x="{rx:.2f}" y="{ry:.2f}" type="priority"/>')
        nodes.append(f'    <node id="far_{name}" x="{fx:.2f}" y="{fy:.2f}" type="dead_end"/>')
        side = (-math.sin(math.radians(ang)), math.cos(math.radians(ang)))

        def leg_pts(sign: float, ang: float = ang, far_r: float = far_r, side: Pt = side) -> List[Pt]:
            pts = []
            for r in (far_r, *d.splitter_profile()):
                off = sign * d.splitter_half_width(r)
                bx, by = d.pt(r, ang)
                pts.append((bx + off * side[0], by + off * side[1]))
            return pts

        edges.append(
            f'    <edge id="in_{name}" from="far_{name}" to="ring_{name}" numLanes="{n_in}" '
            f'speed="{SPEED_APPROACH}" width="{d.approach_lane_w}" priority="1" shape="{_fmt(leg_pts(+1.0))}">\n'
            f'{_entry_lane_xml(n_in)}\n'
            f'    </edge>'
        )
        edges.append(
            f'    <edge id="out_{name}" from="ring_{name}" to="far_{name}" numLanes="1" '
            f'speed="{SPEED_APPROACH}" width="{d.approach_lane_w}" priority="1" '
            f'shape="{_fmt(list(reversed(leg_pts(-1.0))))}"/>'
        )

    n_legs = len(d.legs)
    for i, (name, ang, _) in enumerate(d.legs):
        nxt_name, nxt_ang, _ = d.legs[(i + 1) % n_legs]
        end_ang = nxt_ang if nxt_ang > ang else nxt_ang + 360.0
        arc = [d.pt(r_c, ang + t * (end_ang - ang) / 16.0) for t in range(17)]
        edges.append(
            f'    <edge id="{ring_edge_id(d, i)}" from="ring_{name}" to="ring_{nxt_name}" numLanes="{d.ring_lanes}" '
            f'speed="{SPEED_RING}" width="{d.ring_lane_w}" priority="2" spreadType="center" shape="{_fmt(arc)}"/>'
        )

    # Explicit lane-to-lane connections at every ring node (SUMO lane 0 = rightmost = outer)
    for i, (name, _, n_in) in enumerate(d.legs):
        ring_in, ring_out = ring_edge_id(d, i - 1), ring_edge_id(d, i)
        for k in range(d.ring_lanes):
            conns.append(f'    <connection from="{ring_in}" to="{ring_out}" fromLane="{k}" toLane="{k}"/>')
        conns.append(f'    <connection from="{ring_in}" to="out_{name}" fromLane="0" toLane="0"/>')
        if n_in == d.ring_lanes:
            for k in range(n_in):
                conns.append(f'    <connection from="in_{name}" to="{ring_out}" fromLane="{k}" toLane="{k}"/>')
        elif n_in == 2 and d.ring_lanes == 3:
            conns.append(f'    <connection from="in_{name}" to="{ring_out}" fromLane="0" toLane="0"/>')
            conns.append(f'    <connection from="in_{name}" to="{ring_out}" fromLane="1" toLane="1"/>')
            conns.append(f'    <connection from="in_{name}" to="{ring_out}" fromLane="1" toLane="2"/>')
        else:
            raise ValueError(f"no entry layout for {n_in} entry lanes on a {d.ring_lanes}-lane ring")

    ring_nodes = " ".join(f"ring_{n}" for n, _, _ in d.legs)
    ring_ids = " ".join(ring_edge_id(d, i) for i in range(n_legs))
    edges.append(f'    <roundabout nodes="{ring_nodes}" edges="{ring_ids}"/>')

    nod, edg, con = (out_dir / f"{d.name}.{ext}.xml" for ext in ("nod", "edg", "con"))
    nod.write_text("<nodes>\n" + "\n".join(nodes) + "\n</nodes>\n", encoding="utf-8")
    edg.write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n", encoding="utf-8")
    con.write_text("<connections>\n" + "\n".join(conns) + "\n</connections>\n", encoding="utf-8")
    return nod, edg, con


def run_netconvert(nod: Path, edg: Path, con: Path, out_dir: Path, d: Design3 = DESIGN) -> Path:
    netconvert = sumo_binary().parent / ("netconvert.exe" if sumo_binary().suffix == ".exe" else "netconvert")
    net = out_dir / f"{d.name}.net.xml"
    subprocess.run([
        str(netconvert),
        "--node-files", str(nod), "--edge-files", str(edg), "--connection-files", str(con),
        "--output-file", str(net),
        "--opendrive-output", str(out_dir / f"{d.name}.xodr"),
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "8",
        "--junctions.limit-turn-speed", "5.5",
        "--rectangular-lane-cut", "true",
        "--offset.disable-normalization", "true",
        "--opendrive-output.straight-threshold", "1e-6",
    ], check=True)
    return net


# --- lane plan and demand ----------------------------------------------------------------------

KINDS = ("c_exit1", "c_exit2plus", "outer_misuse", "middle_misuse")
LABEL_OF_KIND = {"c_exit1": "COMPLIANT_EXIT1", "c_exit2plus": "COMPLIANT_EXIT2PLUS",
                 "outer_misuse": "INF_OUTER_MISUSE", "middle_misuse": "INF_MIDDLE_MISUSE"}


def legal_ring_lane(exit_number: int, ring_edge_k: int, ring_lanes: int = 3) -> int:
    """SUMO lane index (0 = outer) the law wants on the k-th ring edge after the entry (k = 0
    runs from the entry to exit 1, so ring edge k lies after passing exit k)."""
    exits_ahead = exit_number - ring_edge_k          # 1 = the next exit is ours
    return min(ring_lanes - 1, exits_ahead - 1)      # 1 -> outer, 2 -> middle, 3+ -> inner


def lane_plan(kind: str, exit_number: int, ring_lanes: int = 3) -> List[int]:
    """SUMO lane index per ring edge on the way to ``exit_number``."""
    plan = []
    for k in range(exit_number):
        legal = legal_ring_lane(exit_number, k, ring_lanes)
        if kind == "outer_misuse":
            plan.append(0)
        elif kind == "middle_misuse":
            plan.append(min(legal, 1))               # never the inner lane
        else:
            plan.append(legal)
    return plan


def entry_lane(kind: str, exit_number: int, n_entry: int) -> int:
    """Departure lane on the entry (SUMO index, 0 = right)."""
    target = lane_plan(kind, exit_number)[0]          # ring lane on the first ring edge
    return min(target, n_entry - 1)


def route_edges(d: Design3, entry_idx: int, exit_number: int) -> List[str]:
    n = len(d.legs)
    edges = [f"in_{d.legs[entry_idx][0]}"]
    edges += [ring_edge_id(d, entry_idx + k) for k in range(exit_number)]
    edges.append(f"out_{d.legs[(entry_idx + exit_number) % n][0]}")
    return edges


VTYPES = """\
    <!-- Compliant drivers: keep their lane; ring lanes are set by TraCI from plan.json. -->
    <vType id="vehicle.audi.tt" vClass="passenger" length="4.2" width="1.9" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="0,220,70"/>
    <vType id="vehicle.mercedes.coupe" vClass="passenger" length="4.7" width="2.0" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="30,140,250"/>
    <vType id="vehicle.seat.leon" vClass="passenger" length="4.3" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="200,200,200"/>
    <vType id="vehicle.citroen.c3" vClass="passenger" length="4.0" width="1.8" maxSpeed="13.9" accel="2.0" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="240,150,20"/>
    <vType id="vehicle.carlamotors.carlacola" vClass="truck" length="5.3" width="2.6" maxSpeed="11.1" accel="1.2" decel="3.0" minGap="3.0" tau="1.5" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="220,180,20"/>
    <!-- Infraction drivers (outer / middle lane misuse) -->
    <vType id="vehicle.mini.cooper_s" vClass="passenger" length="3.8" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="230,40,40"/>
    <vType id="vehicle.nissan.micra" vClass="passenger" length="3.8" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="230,120,40"/>
"""
COMPLIANT_TYPES = ["vehicle.audi.tt", "vehicle.mercedes.coupe", "vehicle.seat.leon", "vehicle.citroen.c3",
                   "vehicle.carlamotors.carlacola"]
COMPLIANT_WEIGHTS = [3, 3, 3, 3, 1]
TYPE_OF_KIND = {"outer_misuse": "vehicle.mini.cooper_s", "middle_misuse": "vehicle.nissan.micra"}
# Vehicles per kind and the exits they take
MIX = (("c_exit1", 1, 30), ("c_exit2plus", 2, 16), ("c_exit2plus", 3, 16),
       ("outer_misuse", 2, 10), ("outer_misuse", 3, 10), ("middle_misuse", 3, 20))


def write_demand(out_dir: Path, seed: int, headway_s: float = 3.0, d: Design3 = DESIGN) -> Tuple[Path, Path]:
    """Balanced labelled demand in random order: routes, sumocfg and plan.json (per vehicle:
    kind, label, entry, exit number, ring lane plan)."""
    rng = random.Random(seed)
    jobs = [(kind, x) for kind, x, count in MIX for _ in range(count)]
    rng.shuffle(jobs)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>", VTYPES]
    for e in range(len(d.legs)):
        for x in (1, 2, 3):
            lines.append(f'    <route id="r_{d.legs[e][0]}_exit{x}" edges="{" ".join(route_edges(d, e, x))}"/>')
    plan: Dict[str, dict] = {}
    t = 0.0
    for k, (kind, x) in enumerate(jobs, start=1):
        t += rng.uniform(0.5, 2.0) * headway_s
        e = rng.randrange(len(d.legs))
        leg, _, n_in = d.legs[e]
        label = LABEL_OF_KIND[kind]
        vtype = TYPE_OF_KIND.get(kind) or rng.choices(COMPLIANT_TYPES, COMPLIANT_WEIGHTS)[0]
        vid = f"{leg}_exit{x}_{label}_{k:03d}"
        lane = entry_lane(kind, x, n_in)
        lines.append(f'    <vehicle id="{vid}" type="{vtype}" route="r_{leg}_exit{x}" depart="{t:.2f}" '
                     f'departLane="{lane}" departSpeed="max" arrivalLane="current"/>')
        plan[vid] = {"kind": kind, "label": label, "entry_leg": leg, "entry_lanes": n_in, "exit_number": x,
                     "exit_leg": d.legs[(e + x) % len(d.legs)][0], "entry_lane": lane,
                     "route": route_edges(d, e, x), "ring_lane_plan": lane_plan(kind, x, d.ring_lanes)}
    lines.append("</routes>")
    tag = f"s{seed}"
    rou = out_dir / f"{tag}.rou.xml"
    rou.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{tag}.plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    end = t + 90.0
    cfg = out_dir / f"{tag}.sumocfg"
    cfg.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="{d.name}.net.xml"/>
        <route-files value="{rou.name}"/>
    </input>
    <time><begin value="0"/><end value="{end:.0f}"/><step-length value="0.05"/></time>
    <processing>
        <collision.action value="warn"/>
        <collision.check-junctions value="true"/>
        <time-to-teleport value="-1"/>
    </processing>
    <random_number><seed value="{seed}"/></random_number>
</configuration>
""", encoding="utf-8")
    print(f"[build3] {len(jobs)} vehicles, last departure {t:.0f} s -> {cfg}")
    return cfg, out_dir / f"{tag}.plan.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--headway", type=float, default=3.0)
    ap.add_argument("--demand-only", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.demand_only:
        nod, edg, con = write_plain_xml(args.out_dir)
        print(f"[build3] network -> {run_netconvert(nod, edg, con, args.out_dir)}")
    write_demand(args.out_dir, args.seed, args.headway)


if __name__ == "__main__":
    main()
