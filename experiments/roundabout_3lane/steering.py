"""TraCI lane steering for the 3-lane experiment: drives each car's ring lane to its lane plan.

Used by the SUMO-only benchmark (run_benchmark.py) and the CARLA recording (record_3lane.py), so
both runs produce the same traffic. Call ``step()`` once after every SUMO simulation step.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Sequence

# SUMO laneChangeMode bits: strategic only if not against TraCI (01), no cooperative (00), no
# speed gain (00), no keep-right (00), TraCI requests respect others' gaps (10). Most of this ring
# is junction area, where SUMO lets cars change lanes too; its cooperative model would otherwise
# move ring cars inwards to let entering cars merge.
LANE_CHANGE_MODE = 0b10_00_00_00_01
HOLD_S = 3.0  # a lane request is held this long: also through the following junction (~25 m of ring)

# SUMO options for both runs. CARLA's bridge starts SUMO with the sublane model
# (--lateral-resolution 0.25); there the gradual changes into the outer lane find no gaps before
# the 1-lane exits and the ring gridlocks. The standard lane model with a lane-change duration
# moves cars across smoothly (no one-frame jumps in the video) and keeps the traffic flowing.
SUMO_ARGS = ["--step-length", "0.05", "--lanechange.duration", "2.5", "--collision.check-junctions"]


def bridge_args_to_experiment(args: Sequence[str]) -> list:
    """The bridge's traci.start command with its SUMO options replaced by SUMO_ARGS."""
    args = list(args)
    out = [args[0]]
    i = 1
    while i < len(args):
        if args[i] in ("--configuration-file", "-c"):
            out += ["--configuration-file", args[i + 1]]
            i += 2
        else:
            i += 2 if args[i] in ("--step-length", "--lateral-resolution") else 1
    return out + SUMO_ARGS


class LaneSteering:
    def __init__(self, plan: Dict[str, dict], ring_edges: Sequence[str]) -> None:
        self.plan = plan
        self.ring_edges = set(ring_edges)
        self.stats: Counter = Counter()

    @classmethod
    def from_file(cls, plan_json: Path, ring_edges: Sequence[str]) -> "LaneSteering":
        return cls(json.loads(Path(plan_json).read_text(encoding="utf-8")), ring_edges)

    def step(self, traci) -> None:
        for vid in traci.simulation.getDepartedIDList():
            traci.vehicle.setLaneChangeMode(vid, LANE_CHANGE_MODE)
        self.stats["teleports"] += traci.simulation.getStartingTeleportNumber()
        for vid in traci.vehicle.getIDList():
            p = self.plan.get(vid)
            if p is None:
                continue
            edge = traci.vehicle.getRoadID(vid)
            if edge not in self.ring_edges:
                continue
            target = p["ring_lane_plan"][p["route"].index(edge) - 1]
            self.stats["steered"] += traci.vehicle.getLaneIndex(vid) != target
            traci.vehicle.changeLane(vid, target, HOLD_S)
