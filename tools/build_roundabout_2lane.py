"""Build a 2-lane RoundWatch roundabout for CARLA + SUMO co-simulation.

Based on Pedro's single-lane SUMO roundabout (assets/sumo/sumo.net.xml: 4 legs, ring at ~20 m),
rebuilt with a 2-lane circulatory ring and 2-lane entries so the Portuguese Highway Code
lane rules (Art. 14.º-A) can actually be exercised.

Each leg: 2-lane entry (right lane -> outer ring lane, left lane -> inner ring lane, solid line
between them) and a 1-lane exit that leaves only from the outer ring lane.

Designs (--design):
    roundabout_2lane  circle centred at (0, 0), ring centreline 18 m, 4 m ring lanes
                      (island < 14 m | inner lane 14-18 m | outer lane 18-22 m, as in
                      assets/configs/roundabout.yaml), legs every 90 deg, 80 m long.
    roundabout_oval   the same layout made deliberately different, to test that nothing
                      depends on roundabout_2lane's exact numbers: centred at SUMO (150, -90)
                      (CARLA (150, 90)), an ellipse (ring centreline semi-axes 21.5 x 17 m,
                      turned 55 deg), 3.5 m ring lanes, 3.25 m approach lanes, legs at
                      uneven angles, 65 m long.

Outputs (in --out-dir, file names start with the design name):
    <name>.nod.xml / .edg.xml   plain-XML sources (editable in netedit)
    <name>.net.xml              SUMO network
    <name>.xodr                 OpenDRIVE map for CARLA (generate_opendrive_world)
    <name>.rou.xml              vehicle types + labelled demand (compliant / infractions)
    <name>.sumocfg              SUMO configuration (step 0.05 s, 20 FPS)

The output defaults to work/maps/<name>/. The maps the simulator uses are tracked in git
(assets/sumo/<name>/); replacing one has to be asked for with --out-dir.

Coordinates: leg names follow the SUMO/netedit view (+y = north). CARLA mirrors the y axis,
so in CARLA world coordinates the "north" leg is at negative y.

Usage:
    python tools/build_roundabout_2lane.py                              # build roundabout_2lane into work/maps/
    python tools/build_roundabout_2lane.py --design roundabout_oval     # build the oval one into work/maps/
    python tools/build_roundabout_2lane.py --out-dir assets/sumo/roundabout_2lane   # replace the tracked map
    python tools/build_roundabout_2lane.py --routes-only --seed 7 --infraction-share 0.3
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from roundwatch.paths import PROJECT_ROOT, SUMO_DIR, WORK_DIR, project_file, sumo_binary

Pt = Tuple[float, float]


@dataclass(frozen=True)
class Design:
    """Geometry of one generated roundabout (SUMO frame, metres, degrees counter-clockwise)."""

    name: str
    centre: Pt = (0.0, 0.0)
    semi_axes: Pt = (18.0, 18.0)        # ring centreline ellipse (a along rotation_deg, b across)
    rotation_deg: float = 0.0
    ring_lane_w: float = 4.0            # 2 ring lanes spread either side of the centreline
    approach_lane_w: float = 3.5
    leg_length: float = 80.0
    # Legs in counter-clockwise order (= circulation order for right-hand traffic)
    legs: Tuple[Tuple[str, float], ...] = (("E", 0.0), ("N", 90.0), ("W", 180.0), ("S", 270.0))
    splitter_w: float = 3.0             # splitter-island width between entry and exit (m)

    def ring_radius(self, deg: float) -> float:
        """Distance from the centre to the ring centreline in direction ``deg``."""
        a, b = self.semi_axes
        psi = math.radians(deg - self.rotation_deg)
        return a * b / math.hypot(b * math.cos(psi), a * math.sin(psi))

    def pt(self, r: float, deg: float) -> Pt:
        rad = math.radians(deg)
        return self.centre[0] + r * math.cos(rad), self.centre[1] + r * math.sin(rad)

    def outer_edge(self, deg: float) -> float:
        return self.ring_radius(deg) + self.ring_lane_w

    def splitter_profile(self, deg: float) -> Tuple[float, float, float]:
        """Radii of the leg shape points nearest the ring (34 / 28 / 24.5 m on roundabout_2lane)."""
        r = self.outer_edge(deg)
        return r + 12.0, r + 6.0, r + 2.5

    def splitter_half_width(self, r: float, deg: float) -> float:
        """Half the island width at radius r: full width out to the 2nd profile point, tapering
        to a nose near the ring."""
        _, full, nose = self.splitter_profile(deg)
        if r >= full:
            return self.splitter_w / 2.0
        return 0.4 + (self.splitter_w / 2.0 - 0.4) * (r - nose) / (full - nose)


DESIGNS: Dict[str, Design] = {
    "roundabout_2lane": Design("roundabout_2lane"),
    "roundabout_oval": Design(
        "roundabout_oval",
        centre=(150.0, -90.0),
        semi_axes=(21.5, 17.0),
        rotation_deg=55.0,  # legs between the ellipse's tight ends (smooth inner-lane junctions)
        ring_lane_w=3.5,
        approach_lane_w=3.25,
        leg_length=65.0,
        legs=(("E", 10.0), ("N", 100.0), ("W", 185.0), ("S", 280.0)),
    ),
}

# Defaults kept for importers (roundwatch/simulation/record_dataset.py) and older commands
NAME = "roundabout_2lane"
OUT_DIR = SUMO_DIR / NAME                     # the tracked map used by maps.py
DEFAULT_OUT_DIR = WORK_DIR / "maps" / NAME    # where the CLI builds unless told otherwise
LEGS = list(DESIGNS[NAME].legs)

SPEED_RING = 8.33    # 30 km/h
SPEED_APPROACH = 13.89  # 50 km/h

NO_CHANGE = "emergency authority"  # vClasses still allowed to cross a solid line

SIM_END = 300.0
SEED = 42


def _fmt(points) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_plain_xml(out_dir: Path = OUT_DIR, design: Design = DESIGNS[NAME]) -> tuple[Path, Path]:
    d = design
    nodes, edges = [], []
    for name, ang in d.legs:
        rx, ry = d.pt(d.ring_radius(ang), ang)
        far_r = d.ring_radius(ang) + d.leg_length
        fx, fy = d.pt(far_r, ang)
        nodes.append(f'    <node id="ring_{name}" x="{rx:.2f}" y="{ry:.2f}" type="priority"/>')
        nodes.append(f'    <node id="far_{name}" x="{fx:.2f}" y="{fy:.2f}" type="dead_end"/>')
        # Splitter island: entry and exit carriageways are pushed apart by splitter_w, tapering to
        # a nose near the ring. Lanes spread to the right of each edge's shape, so each shape is
        # offset towards its own lanes' side.
        side = (-math.sin(math.radians(ang)), math.cos(math.radians(ang)))  # entry lanes' side

        def leg_pts(sign: float, ang: float = ang, far_r: float = far_r, side: Pt = side) -> List[Pt]:
            pts = []
            for r in (far_r, *d.splitter_profile(ang)):
                off = sign * d.splitter_half_width(r, ang)
                bx, by = d.pt(r, ang)
                pts.append((bx + off * side[0], by + off * side[1]))
            return pts
        in_shape = leg_pts(+1.0)
        out_shape = list(reversed(leg_pts(-1.0)))
        # Solid line between the two entry lanes: the lane chosen on arrival (by intended exit) is
        # kept into the ring. Only emergency/authority vehicles may cross it.
        edges.append(
            f'    <edge id="in_{name}" from="far_{name}" to="ring_{name}" numLanes="2" '
            f'speed="{SPEED_APPROACH}" width="{d.approach_lane_w}" priority="1" shape="{_fmt(in_shape)}">\n'
            f'        <lane index="0" changeLeft="{NO_CHANGE}"/>\n'
            f'        <lane index="1" changeRight="{NO_CHANGE}"/>\n'
            f'    </edge>'
        )
        edges.append(
            f'    <edge id="out_{name}" from="ring_{name}" to="far_{name}" numLanes="1" '
            f'speed="{SPEED_APPROACH}" width="{d.approach_lane_w}" priority="1" shape="{_fmt(out_shape)}"/>'
        )

    ring_ids = []
    for i, (name, ang) in enumerate(d.legs):
        nxt_name, nxt_ang = d.legs[(i + 1) % len(d.legs)]
        end_ang = nxt_ang if nxt_ang > ang else nxt_ang + 360.0
        arc = []
        for t in range(13):
            a = ang + t * (end_ang - ang) / 12.0
            arc.append(d.pt(d.ring_radius(a), a))
        edge_id = f"ring_{name}{nxt_name}"
        ring_ids.append(edge_id)
        edges.append(
            f'    <edge id="{edge_id}" from="ring_{name}" to="ring_{nxt_name}" numLanes="2" '
            f'speed="{SPEED_RING}" width="{d.ring_lane_w}" priority="2" spreadType="center" '
            f'shape="{_fmt(arc)}"/>'
        )

    ring_nodes = " ".join(f"ring_{n}" for n, _ in d.legs)
    edges.append(f'    <roundabout nodes="{ring_nodes}" edges="{" ".join(ring_ids)}"/>')

    nod = out_dir / f"{d.name}.nod.xml"
    edg = out_dir / f"{d.name}.edg.xml"
    nod.write_text("<nodes>\n" + "\n".join(nodes) + "\n</nodes>\n", encoding="utf-8")
    edg.write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n", encoding="utf-8")
    return nod, edg


def run_netconvert(nod: Path, edg: Path, out_dir: Path = OUT_DIR, design: Design = DESIGNS[NAME]) -> None:
    netconvert = sumo_binary().parent / ("netconvert.exe" if sumo_binary().suffix == ".exe" else "netconvert")
    cmd = [
        str(netconvert),
        "--node-files", str(nod),
        "--edge-files", str(edg),
        "--output-file", str(out_dir / f"{design.name}.net.xml"),
        "--opendrive-output", str(out_dir / f"{design.name}.xodr"),
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "8",
        "--junctions.limit-turn-speed", "5.5",
        "--rectangular-lane-cut", "true",
        "--offset.disable-normalization", "true",  # keep the design's coordinates (and its centre)
        "--opendrive-output.straight-threshold", "1e-6",
    ]
    subprocess.run(cmd, check=True)


VTYPES = """\
    <!-- vType ids are CARLA blueprint names, so the CARLA bridge spawns that exact model. -->
    <!-- Compliant drivers: stay in the lane they entered on (keepRight 0) and change only when the route demands it. -->
    <vType id="vehicle.audi.tt" vClass="passenger" length="4.2" width="1.9" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="0,220,70"/>
    <vType id="vehicle.mercedes.coupe" vClass="passenger" length="4.7" width="2.0" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="30,140,250"/>
    <vType id="vehicle.seat.leon" vClass="passenger" length="4.3" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="200,200,200"/>
    <vType id="vehicle.citroen.c3" vClass="passenger" length="4.0" width="1.8" maxSpeed="13.9" accel="2.0" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="240,150,20"/>
    <vType id="vehicle.carlamotors.carlacola" vClass="truck" length="5.3" width="2.6" maxSpeed="11.1" accel="1.2" decel="3.0" minGap="3.0" tau="1.5" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="220,180,20"/>
    <vType id="vehicle.yamaha.yzf" vClass="motorcycle" length="2.2" width="0.8" maxSpeed="13.9" accel="3.0" decel="5.0" minGap="2.0" tau="1.0" lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0" color="230,40,230"/>
    <!-- Infraction driver: always prefers the outer (right) lane, even for exit 2+ (INFRACTION_OUTER_MISUSE). -->
    <vType id="vehicle.mini.cooper_s" vClass="passenger" length="3.8" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2" lcKeepRight="10" lcSpeedGain="0" lcCooperative="0" lcStrategic="0.2" color="230,40,40"/>
"""

COMPLIANT_TYPES = ["vehicle.audi.tt", "vehicle.mercedes.coupe", "vehicle.seat.leon", "vehicle.citroen.c3",
                   "vehicle.carlamotors.carlacola", "vehicle.yamaha.yzf"]
COMPLIANT_WEIGHTS = [3, 3, 3, 3, 1, 1]
INFRACTION_TYPE = "vehicle.mini.cooper_s"


def route_edges(entry_idx: int, exit_number: int, design: Design = DESIGNS[NAME]) -> list[str]:
    """Edges from leg `entry_idx` to its `exit_number`-th exit (1 = first exit, 3 = third)."""
    legs = design.legs
    edges = [f"in_{legs[entry_idx][0]}"]
    for k in range(exit_number):
        a = legs[(entry_idx + k) % len(legs)][0]
        b = legs[(entry_idx + k + 1) % len(legs)][0]
        edges.append(f"ring_{a}{b}")
    edges.append(f"out_{legs[(entry_idx + exit_number) % len(legs)][0]}")
    return edges


def write_routes(infraction_share: float = 0.2, mean_headway_s: float = 4.0, seed: int = SEED,
                 path: Path | None = None, sim_end: float = SIM_END, design: Design = DESIGNS[NAME]) -> Path:
    """Random labelled demand; departures stop 60 s before ``sim_end`` so every vehicle can finish."""
    legs = design.legs
    rng = random.Random(seed)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
             'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">', VTYPES]
    for e in range(len(legs)):
        for x in (1, 2, 3):
            lines.append(f'    <route id="r_{legs[e][0]}_exit{x}" edges="{" ".join(route_edges(e, x, design))}"/>')

    # Vehicle ids carry the ground-truth label: <entry>_exit<n>_<label>_<k>
    t, k = 0.0, 0
    while t < sim_end - 60.0:
        t += rng.expovariate(1.0 / mean_headway_s)
        e = rng.randrange(len(legs))
        x = rng.choice((1, 2, 3))
        if x >= 2 and rng.random() < infraction_share:
            vtype, label, lane = INFRACTION_TYPE, "INF_OUTER_MISUSE", 0  # stays outer for exit 2+
        else:
            vtype = rng.choices(COMPLIANT_TYPES, COMPLIANT_WEIGHTS)[0]
            label = "COMPLIANT_EXIT1" if x == 1 else "COMPLIANT_EXIT2PLUS"
            lane = 0 if x == 1 else 1  # exit 1 -> right entry lane, exit 2+ -> left entry lane
        k += 1
        lines.append(
            f'    <vehicle id="{legs[e][0]}_exit{x}_{label}_{k:03d}" type="{vtype}" route="r_{legs[e][0]}_exit{x}" '
            f'depart="{t:.2f}" departLane="{lane}" departSpeed="max" arrivalLane="current"/>'
        )
    lines.append("</routes>")
    path = path or SUMO_DIR / design.name / f"{design.name}.rou.xml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[build] {k} vehicles written -> {path.name}")
    return path


def write_sumocfg(routes: str | None = None, path: Path | None = None, seed: int = SEED,
                  sim_end: float = SIM_END, design: Design = DESIGNS[NAME]) -> Path:
    """SUMO config; `routes` is relative to the config's folder (alternative demands for training data)."""
    routes = routes or f"{design.name}.rou.xml"
    path = path or SUMO_DIR / design.name / f"{design.name}.sumocfg"
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- RoundWatch: 2-lane roundabout for CARLA + SUMO co-simulation (generated by tools/build_roundabout_2lane.py) -->
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{design.name}.net.xml"/>
        <route-files value="{routes}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{sim_end:.0f}"/>
        <step-length value="0.05"/>
    </time>
    <processing>
        <collision.action value="warn"/>
        <collision.check-junctions value="true"/>
        <time-to-teleport value="-1"/>
    </processing>
    <random_number>
        <seed value="{seed}"/>
    </random_number>
</configuration>
""", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a 2-lane roundabout map (SUMO network, OpenDRIVE for CARLA, routes, config).",
    )
    parser.add_argument("--design", choices=sorted(DESIGNS), default=NAME,
                        help="which roundabout to build (default: %(default)s)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: work/maps/<design>). Pass assets/sumo/<design> "
                             "to replace the map the simulator uses (tracked in git)")
    parser.add_argument("--routes-only", action="store_true",
                        help="only rewrite the routes and the SUMO config; keep the existing network")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed for routes and SUMO (default: %(default)s)")
    parser.add_argument("--infraction-share", type=float, default=0.2,
                        help="share of exit-2+ vehicles that misuse the outer lane (default: %(default)s)")
    parser.add_argument("--headway", type=float, default=4.0,
                        help="mean time between departures in seconds (default: %(default)s)")
    parser.add_argument("--sim-end", type=float, default=SIM_END,
                        help="simulation length in seconds; departures stop 60 s earlier (default: %(default)s)")
    args = parser.parse_args()

    if not 0.0 <= args.infraction_share <= 1.0:
        parser.error("--infraction-share must be between 0 and 1")
    if args.headway <= 0:
        parser.error("--headway must be positive")
    if args.sim_end <= 60.0:
        parser.error("--sim-end must be longer than 60 s")

    design = DESIGNS[args.design]
    out_dir = project_file(args.out_dir) if args.out_dir else WORK_DIR / "maps" / design.name
    if args.routes_only and not (out_dir / f"{design.name}.net.xml").is_file():
        parser.error(f"--routes-only needs an existing network: {out_dir / f'{design.name}.net.xml'} not found")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.routes_only:
        nod, edg = write_plain_xml(out_dir, design)
        run_netconvert(nod, edg, out_dir, design)
    write_routes(infraction_share=args.infraction_share, mean_headway_s=args.headway, seed=args.seed,
                 path=out_dir / f"{design.name}.rou.xml", sim_end=args.sim_end, design=design)
    write_sumocfg(path=out_dir / f"{design.name}.sumocfg", seed=args.seed, sim_end=args.sim_end, design=design)
    print(f"[build] Done -> {out_dir}")
    if out_dir.resolve() == (SUMO_DIR / design.name).resolve():
        print(f"[build] This replaced the tracked map; review the changes with: git diff assets/sumo/{design.name}")


if __name__ == "__main__":
    main()
