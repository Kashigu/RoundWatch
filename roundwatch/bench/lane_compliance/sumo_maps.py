"""Map adapters: translate a map-independent scenario into SUMO files for one map.

Each adapter only knows the map's legs (entry and exit edge, in the direction of travel),
its ring edges and which entry lane feeds which ring lane; legs and ring edges are read from
the map registry (roundwatch/simulation/maps.py). Routes through the ring are found
with SUMO's own router (sumolib), so no ring path is written by hand.

Compiled output (next to the scenario, so it is versioned with it):

    scenarios/<name>/<map>/routes.rou.xml   vehicle types + one route and vehicle per car
    scenarios/<name>/<map>/scenario.sumocfg net + routes + SUMO seed (what SUMO/CARLA runs)
    scenarios/<name>/<map>/compiled.json    adapter facts used to label recordings

Usage (preview a scenario in sumo-gui, no CARLA needed):
    python -m roundwatch.bench.lane_compliance.sumo_maps --scenario s101 --map town03 --gui
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from roundwatch.bench.lane_compliance.scenario import Scenario, ScenarioVehicle, load_scenario, scenario_dir
from roundwatch.paths import PROJECT_ROOT, configure_sumo_environment
from roundwatch.simulation.maps import MAPS, MapSpec
from roundwatch.simulation.vehicle_lights import USES_BLINKER_PARAM


def _sumolib():
    tools = str(configure_sumo_environment() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import sumolib  # noqa: WPS433 (imported lazily: needs SUMO_HOME)

    return sumolib


@dataclass(frozen=True)
class Leg:
    name: str
    entry_edge: str
    exit_edge: str


@dataclass(frozen=True)
class MapAdapter:
    name: str                      # key in roundwatch.simulation.maps.MAPS
    net_file: Path
    legs: Tuple[Leg, ...]          # in the direction of travel around the ring
    ring_edges: Tuple[str, ...]
    outer_lane: int = 0            # entry/ring lane index of the outer (right) lane
    inner_lane: int = 1

    @property
    def n_legs(self) -> int:
        return len(self.legs)


def _adapter_from_map(spec: MapSpec) -> MapAdapter:
    # Scenarios use only roads that are both an entry and an exit: the leg index doubles as the
    # exit count, and keeping Town03's entry-only road 61 out leaves the compiled benchmark
    # scenarios (s101) exactly as they were recorded. Scenario legs a map lacks are spread over
    # its legs (map_entry).
    return MapAdapter(
        name=spec.name,
        net_file=PROJECT_ROOT / spec.sumo_net,
        legs=tuple(Leg(leg.name, leg.entry_edge, leg.exit_edge) for leg in spec.legs
                   if leg.is_entry and leg.is_exit),
        ring_edges=spec.ring_edges,
    )


# Legs and ring edges come from the map registry (roundwatch/simulation/maps.py).
ADAPTERS: Dict[str, MapAdapter] = {name: _adapter_from_map(spec) for name, spec in MAPS.items() if spec.legs}


def get_adapter(name: str) -> MapAdapter:
    try:
        return ADAPTERS[name]
    except KeyError:
        raise KeyError(f"No lane-compliance adapter for map {name!r}; known: {sorted(ADAPTERS)}") from None


# --- vehicle types ---------------------------------------------------------------------------
# The vType id doubles as the CARLA blueprint for the co-simulation bridge, so behaviour
# variants get a suffix that the recorder strips (see blueprint_id()).
BEHAVIOUR_SUFFIX = "__"
_MODEL_PARAMS = {
    "vehicle.audi.tt": 'vClass="passenger" length="4.2" width="1.9" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.mercedes.coupe": 'vClass="passenger" length="4.7" width="2.0" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.seat.leon": 'vClass="passenger" length="4.3" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.citroen.c3": 'vClass="passenger" length="4.0" width="1.8" maxSpeed="13.9" accel="2.0" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.mini.cooper_s": 'vClass="passenger" length="3.8" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.carlamotors.carlacola": 'vClass="truck" length="5.3" width="2.6" maxSpeed="11.1" accel="1.2" decel="3.0" minGap="3.0" tau="1.5"',
    "vehicle.yamaha.yzf": 'vClass="motorcycle" length="2.2" width="0.8" maxSpeed="13.9" accel="3.0" decel="5.0" minGap="2.0" tau="1.0"',
    # Models with visible blinkers; length and width are the CARLA bounding boxes (measured in CARLA 0.9.15).
    "vehicle.ford.crown": 'vClass="passenger" length="5.4" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.nissan.patrol_2021": 'vClass="passenger" length="5.6" width="2.2" maxSpeed="13.9" accel="2.0" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.lincoln.mkz_2020": 'vClass="passenger" length="4.9" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.chevrolet.impala": 'vClass="passenger" length="5.4" width="2.0" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.mercedes.coupe_2020": 'vClass="passenger" length="4.7" width="1.8" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.audi.etron": 'vClass="passenger" length="4.9" width="2.0" maxSpeed="13.9" accel="2.2" decel="4.0" minGap="2.5" tau="1.2"',
    "vehicle.mercedes.sprinter": 'vClass="delivery" length="5.9" width="2.0" maxSpeed="13.9" accel="1.6" decel="3.5" minGap="2.5" tau="1.3"',
}
_BEHAVIOUR_PARAMS = {
    # Stays in the lane it entered on and changes only when the route requires it.
    "compliant": 'lcKeepRight="0" lcSpeedGain="0" lcStrategic="1.0"',
    # Always prefers the outer (right) lane, even when going to the 2nd exit or further.
    "outer_misuse": 'lcKeepRight="10" lcSpeedGain="0" lcCooperative="0" lcStrategic="0.2"',
}


def vtype_id(model: str, behaviour: str) -> str:
    return model if behaviour == "compliant" else f"{model}{BEHAVIOUR_SUFFIX}{behaviour}"


def blueprint_id(sumo_type_id: str) -> str:
    """CARLA blueprint for a SUMO vType id written by this module."""
    return sumo_type_id.split(BEHAVIOUR_SUFFIX, 1)[0]


def _vtype_xml(models: Sequence[str], behaviours: Sequence[str]) -> List[str]:
    lines = []
    for model in sorted(models):
        if model not in _MODEL_PARAMS:
            raise KeyError(f"No SUMO parameters for model {model!r}; add it to _MODEL_PARAMS")
        for behaviour in sorted(behaviours):
            lines.append(f'    <vType id="{vtype_id(model, behaviour)}" {_MODEL_PARAMS[model]} '
                         f'{_BEHAVIOUR_PARAMS[behaviour]}/>')
    return lines


# --- routes ----------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load_net(net_file: str):
    return _sumolib().net.readNet(net_file, withInternal=False)


def route_edges(adapter: MapAdapter, entry: int, exit_number: int) -> List[str]:
    """Edges from leg `entry` to its `exit_number`-th exit, via SUMO's shortest path."""
    net = _load_net(str(adapter.net_file))
    leg_in = adapter.legs[entry]
    leg_out = adapter.legs[(entry + exit_number) % adapter.n_legs]
    path, _ = net.getShortestPath(net.getEdge(leg_in.entry_edge), net.getEdge(leg_out.exit_edge))
    if not path:
        raise ValueError(f"{adapter.name}: no route {leg_in.entry_edge} -> {leg_out.exit_edge}")
    return [edge.getID() for edge in path]


def ring_junctions(adapter: MapAdapter) -> List[str]:
    """Junctions at the ends of the ring edges: their internal lanes are part of the ring."""
    net = _load_net(str(adapter.net_file))
    nodes = set()
    for edge_id in adapter.ring_edges:
        edge = net.getEdge(edge_id)
        nodes.update((edge.getFromNode().getID(), edge.getToNode().getID()))
    return sorted(nodes)


def validate_adapter(adapter: MapAdapter) -> None:
    """Every exit must be reachable, through more ring edges the further the exit is."""
    for entry in range(adapter.n_legs):
        ring_counts = []
        for exit_number in range(1, adapter.n_legs + 1):
            edges = route_edges(adapter, entry, exit_number)
            ring_counts.append(sum(1 for e in edges if e in adapter.ring_edges))
        if ring_counts != sorted(ring_counts) or len(set(ring_counts)) != len(ring_counts):
            raise ValueError(f"{adapter.name}: legs are not in the direction of travel "
                             f"(ring edges per exit from {adapter.legs[entry].name}: {ring_counts})")


def map_entry(adapter: MapAdapter, vehicle: ScenarioVehicle) -> int:
    """Scenario leg -> map leg. Maps with fewer legs spread the extra legs' traffic evenly."""
    if vehicle.entry < adapter.n_legs:
        return vehicle.entry
    return int(vehicle.vid.lstrip("v") or 0) % adapter.n_legs


def sumo_vehicle_id(vehicle: ScenarioVehicle, leg: Leg) -> str:
    # Keeps the label in the id, like the roundabout_2lane demand: <vid>_<leg>_exit<n>_<label>
    return f"{vehicle.vid}_{leg.name}_exit{vehicle.exit_number}_{vehicle.label}"


def compile_scenario(scenario: Scenario, adapter: MapAdapter, out_dir: Path | None = None,
                     drain_s: float = 120.0) -> Path:
    """Write routes.rou.xml, scenario.sumocfg and compiled.json; return the .sumocfg path."""
    out_dir = out_dir or scenario_dir(scenario.name) / adapter.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(v.exit_number > adapter.n_legs for v in scenario.vehicles):
        raise ValueError(f"{adapter.name} has {adapter.n_legs} legs; scenario uses exits up to "
                         f"{max(v.exit_number for v in scenario.vehicles)}")

    routes: Dict[Tuple[int, int], str] = {}
    route_lines, vehicle_lines, vehicles_meta = [], [], []
    for v in sorted(scenario.vehicles, key=lambda item: (item.depart, item.vid)):
        entry = map_entry(adapter, v)
        key = (entry, v.exit_number)
        if key not in routes:
            routes[key] = f"r_{adapter.legs[entry].name}_exit{v.exit_number}"
            route_lines.append(f'    <route id="{routes[key]}" edges="{" ".join(route_edges(adapter, *key))}"/>')
        leg = adapter.legs[entry]
        sid = sumo_vehicle_id(v, leg)
        lane = adapter.outer_lane if v.lane == "outer" else adapter.inner_lane
        vehicle_attributes = (f'id="{sid}" type="{vtype_id(v.model, v.behaviour)}" route="{routes[key]}" '
                              f'depart="{v.depart:.2f}" departLane="{lane}" departSpeed="max" arrivalLane="current"')
        if v.uses_blinker:
            vehicle_lines.append(f'    <vehicle {vehicle_attributes}/>')
        else:
            # Only cars without blinkers get the parameter, so older scenarios compile unchanged.
            vehicle_lines.append(f'    <vehicle {vehicle_attributes}>\n'
                                 f'        <param key="{USES_BLINKER_PARAM}" value="no"/>\n'
                                 f'    </vehicle>')
        vehicles_meta.append({"vid": v.vid, "sumo_id": sid, "entry_leg": leg.name,
                              "exit_leg": adapter.legs[(entry + v.exit_number) % adapter.n_legs].name,
                              "exit_number": v.exit_number, "intended_label": v.label})

    vtypes = _vtype_xml({v.model for v in scenario.vehicles}, {"compliant", "outer_misuse"})
    routes_xml = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- RoundWatch scenario {scenario.name} (seed {scenario.seed}) compiled for {adapter.name}. "
        "Generated by roundwatch/bench/lane_compliance/sumo_maps.py: edit vehicles.csv, not this file. -->",
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
        *vtypes, *sorted(route_lines), *vehicle_lines, "</routes>", "",
    ])
    (out_dir / "routes.rou.xml").write_text(routes_xml, encoding="utf-8")

    try:
        net_rel = Path(os.path.relpath(adapter.net_file, out_dir)).as_posix()
    except ValueError:
        # Cross-drive output folders (e.g. C:\Temp vs E:\RoundWatch on Windows) cannot use a relative path.
        net_rel = adapter.net_file.resolve().as_posix()
    end = scenario.end_time + drain_s
    cfg = out_dir / "scenario.sumocfg"
    cfg.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- RoundWatch scenario {scenario.name} on {adapter.name} (generated by roundwatch/bench/lane_compliance/sumo_maps.py) -->
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{net_rel}"/>
        <route-files value="routes.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{end:.0f}"/>
        <step-length value="0.05"/>
    </time>
    <processing>
        <collision.action value="warn"/>
        <collision.check-junctions value="true"/>
        <time-to-teleport value="-1"/>
    </processing>
    <random_number>
        <seed value="{scenario.seed}"/>
    </random_number>
</configuration>
""", encoding="utf-8")

    compiled = {
        "scenario": scenario.name,
        "map": adapter.name,
        "net_file": net_rel,
        "legs": [leg.__dict__ for leg in adapter.legs],
        "ring_edges": list(adapter.ring_edges),
        "ring_junctions": ring_junctions(adapter),
        "outer_lane": adapter.outer_lane,
        "inner_lane": adapter.inner_lane,
        "sim_end_s": round(end, 2),
        "vehicles": vehicles_meta,
    }
    (out_dir / "compiled.json").write_text(json.dumps(compiled, indent=2) + "\n", encoding="utf-8")
    return cfg


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True, help="Scenario name (folder under scenarios/) or path")
    parser.add_argument("--map", required=True, choices=sorted(ADAPTERS))
    parser.add_argument("--gui", action="store_true", help="Open the compiled scenario in sumo-gui")
    args = parser.parse_args(argv)
    adapter = get_adapter(args.map)
    validate_adapter(adapter)
    cfg = compile_scenario(load_scenario(args.scenario), adapter)
    print(f"[compile] {cfg}")
    if args.gui:
        sumolib = _sumolib()
        subprocess.run([sumolib.checkBinary("sumo-gui"), "-c", str(cfg)], check=False)


if __name__ == "__main__":
    main()
