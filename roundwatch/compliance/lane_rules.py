"""Lane-rule engine on the lane map (Art. 14.º-A, lane use only): judges a trajectory in lane terms.

Replaces the radius thresholds of ``RoundaboutGeometry.evaluate_compliance`` (work plan Phase 1.3).
Every point is placed with ``LaneMap.locate``, so the rules work on any roundabout the lane map
describes (Town03's irregular ring, an oval, an entry-only road), and exits are counted with
``LaneMap.exit_number`` (only roads that can be left onto).

Per trajectory (CARLA metres, in time order, any frame rate):

    entry leg        first point in an entry lane (else the entry leg nearest the first ring point)
    exit leg         last point in an exit lane; none -> TRANSIT_INCOMPLETE (not judged)
    exit number      LaneMap.exit_number(entry, exit)
    inner before     share of the ring distance driven in an inner lane *before passing the previous
      prev. exit     exit* (exit 2+). The law asks for the inner lane up to there and allows moving
                     over after it, so this does not depend on when the car moved over.
    last inner run   metres of the last inner-lane stretch on the ring
    settled outer    metres driven along the outer lane (moving within ``parallel_deg`` of the
                     lane's direction) between the last inner-lane point and leaving the ring

Rules:
    an inner-lane stretch, then left without settling in the outer lane  -> INFRACTION_DIRECT_CUTOFF
                                                (only with detect_cutoff=True; off by default)
    exit 1                                                              -> COMPLIANT_EXIT_1
    exit 2+, inner lane up to the previous exit                          -> COMPLIANT_EXIT_2PLUS
    exit 2+, outer lane before the previous exit                         -> INFRACTION_OUTER_MISUSE

The labels and the result keys match ``evaluate_compliance`` so callers can switch engines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shapely.geometry import Point

from roundwatch.compliance.lane_map import LaneMap, LanePosition, load_lane_map

Point2 = Tuple[float, float]

CITATIONS = {
    "COMPLIANT_EXIT_1": "Código da Estrada, Art. 14.º-A, n.º 1, al. a) (Conforme)",
    "COMPLIANT_EXIT_2PLUS": "Código da Estrada, Art. 14.º-A, n.º 1, al. b) e c) (Conforme)",
    "INFRACTION_OUTER_MISUSE": "Infração ao Art. 14.º-A, n.º 1 e 2: Utilização indevida da via mais à direita",
    "INFRACTION_DIRECT_CUTOFF": "Infração ao Art. 14.º-A, n.º 1, al. c): Saída direta da via interior sem transição prévia",
}


@dataclass(frozen=True)
class LaneRuleConfig:
    step_m: float = 1.0             # resample spacing: makes the rules independent of speed and frame rate
    inner_share_min: float = 0.5    # inner-lane share before the previous exit that counts as "used the inner lane"
    # An inner-lane stretch shorter than this is not "driving in the inner lane": Town03's R8 -> R28
    # right turn cuts across 4-6 m of inner-lane tarmac inside the junction.
    min_inner_run_m: float = 8.0
    # Direct cutoffs are off for now (work plan, Phase 1.3 decision): a lane change made in the same
    # move as leaving looks the same whether SUMO logged it as compliant or as a cutoff, so the
    # project detects three classes. With it off, those cars are judged on the other rules.
    detect_cutoff: bool = False
    settle_m: float = 2.0           # outer-lane distance, driven along the lane, that counts as having moved over
    parallel_deg: float = 12.0      # moving within this angle of the lane's direction = driving along it
    min_points: int = 5


def _resample(points: Sequence[Point2], step: float) -> List[Point2]:
    out = [tuple(points[0])]
    for p in points[1:]:
        if math.dist(p, out[-1]) >= step:
            out.append(tuple(p))
    return out


def _angle_diff(a: float, b: float) -> float:
    return abs((math.degrees(a - b) + 180.0) % 360.0 - 180.0)


class LaneRuleEngine:
    """Judge vehicle trajectories with the lane map of one roundabout."""

    def __init__(self, lane_map: LaneMap, config: LaneRuleConfig = LaneRuleConfig()) -> None:
        self.lane_map = lane_map
        self.config = config
        self._lanes = {lane.lane_id: lane for lane in lane_map.lanes}

    @classmethod
    def for_map(cls, map_name: str, config: LaneRuleConfig = LaneRuleConfig()) -> "LaneRuleEngine":
        return cls(load_lane_map(map_name), config)

    # --- pieces ------------------------------------------------------------------------------
    def _lane_direction(self, pos: LanePosition, x: float, y: float) -> float:
        line = self._lanes[pos.lane_id].centreline
        s = line.project(Point(x, y))
        a = line.interpolate(max(0.0, s - 0.5))
        b = line.interpolate(min(line.length, s + 0.5))
        return math.atan2(b.y - a.y, b.x - a.x)

    def _nearest_entry_leg(self, angle_deg: float) -> Optional[str]:
        entries = [leg for leg in self.lane_map.legs if leg.is_entry]
        if not entries:
            return None
        return min(entries, key=lambda leg: abs((angle_deg - leg.angle_deg + 180.0) % 360.0 - 180.0)).name

    def _travelled_deg(self, entry_angle: float, angle: float) -> float:
        """Degrees travelled around the ring from ``entry_angle`` to ``angle`` in the direction of
        travel (legs are listed in that order; in the CARLA frame it is usually clockwise)."""
        legs = self.lane_map.legs
        decreasing = sum((a.angle_deg - b.angle_deg) % 360.0 for a, b in zip(legs, legs[1:] + legs[:1])) <= 360.0 + 1e-6
        return (entry_angle - angle) % 360.0 if decreasing else (angle - entry_angle) % 360.0

    def _previous_exit(self, entry: str, exit_: str) -> Optional[str]:
        """The exit just before ``exit_`` for a car from ``entry``; None for the 1st exit."""
        names = [leg.name for leg in self.lane_map.legs]
        i, prev = names.index(entry), None
        for k in range(1, len(names) + 1):
            leg = self.lane_map.legs[(i + k) % len(names)]
            if leg.name == exit_:
                return prev
            if leg.is_exit:
                prev = leg.name
        return prev

    def legs_and_exit_number(self, locs: Sequence[LanePosition]) -> Tuple[Optional[str], Optional[str], Optional[int]]:
        entry = next((p.leg for p in locs if p.zone == "entry"), None)
        exit_ = next((p.leg for p in reversed(locs) if p.zone == "exit"), None)
        if entry is None:
            first_ring = next((p for p in locs if p.zone == "ring"), None)
            entry = self._nearest_entry_leg(first_ring.ring_angle) if first_ring else None
        if entry is None or exit_ is None:
            return entry, exit_, None
        return entry, exit_, self.lane_map.exit_number(entry, exit_)

    # --- judging -----------------------------------------------------------------------------
    def evaluate(self, trajectory: Sequence[Point2]) -> Dict[str, Any]:
        cfg = self.config
        if len(trajectory) < cfg.min_points:
            return self._result(True, "INSUFFICIENT_DATA", "Trajectory too short to evaluate.", 0.0)
        pts = _resample(trajectory, cfg.step_m)
        locs = [self.lane_map.locate(x, y) for x, y in pts]
        entry, exit_, exit_number = self.legs_and_exit_number(locs)

        prev_exit = self._previous_exit(entry, exit_) if exit_number else None
        entry_angle = self.lane_map.leg_by_name(entry).angle_deg if entry else 0.0
        prev_deg = self._travelled_deg(entry_angle, self.lane_map.leg_by_name(prev_exit).angle_deg) if prev_exit else None

        inner_m = outer_m = settled_m = run_inner = last_inner_run = 0.0
        before_inner = before_total = 0.0
        lanes: List[str] = []
        for (a, pa), b in zip(zip(pts, locs), pts[1:]):
            if pa.zone != "ring":
                continue
            d = math.dist(a, b)
            outer = pa.lane_from_inside == pa.lanes_here - 1
            if prev_deg is not None and self._travelled_deg(entry_angle, pa.ring_angle) < prev_deg:
                before_total += d
                before_inner += 0.0 if outer else d
            if outer:
                outer_m += d
                lanes.append("outer_ring")
                move = math.atan2(b[1] - a[1], b[0] - a[0])
                if _angle_diff(move, self._lane_direction(pa, *a)) <= cfg.parallel_deg:
                    settled_m += d
                run_inner = 0.0
            else:
                inner_m += d
                lanes.append("inner_ring")
                run_inner += d
                last_inner_run = run_inner
                settled_m = 0.0                           # count only after the last inner-lane stretch
        features = {"entry_leg": entry, "exit_leg": exit_, "exit_number": exit_number, "previous_exit": prev_exit,
                    "inner_m": round(inner_m, 1), "outer_m": round(outer_m, 1),
                    "last_inner_run_m": round(last_inner_run, 1), "settled_outer_m": round(settled_m, 1)}

        if inner_m + outer_m < 2 * cfg.step_m:
            return self._result(True, "TRANSIT_INCOMPLETE", "Vehicle did not circulate the roundabout.", 0.5, lanes, features)
        if exit_number is None:
            return self._result(True, "TRANSIT_INCOMPLETE", "Entry or exit not seen.", 0.5, lanes, features)

        if before_total:
            features["inner_share_before_previous_exit"] = round(before_inner / before_total, 2)
        used_inner = before_total > 0 and before_inner / before_total >= cfg.inner_share_min

        if cfg.detect_cutoff and last_inner_run >= cfg.min_inner_run_m and settled_m < cfg.settle_m:
            return self._result(False, "INFRACTION_DIRECT_CUTOFF",
                                f"Art. 14.º-A Infraction: left the roundabout from the inner lane at exit {exit_number} "
                                f"(only {settled_m:.1f} m driven in the outer lane before leaving).", 0.9, lanes, features)
        if exit_number == 1:
            return self._result(True, "COMPLIANT_EXIT_1",
                                "Exited at the 1st exit using the outer lane (Art. 14.º-A n.º 1).", 0.95, lanes, features)
        if used_inner:
            return self._result(True, "COMPLIANT_EXIT_2PLUS",
                                f"Used the inner lane and moved to the outer lane before exit {exit_number}.", 0.9, lanes, features)
        return self._result(False, "INFRACTION_OUTER_MISUSE",
                            f"Art. 14.º-A n.º 2 Infraction: took exit {exit_number} in the outer lane "
                            f"before passing the previous exit ({prev_exit}).", 0.9, lanes, features)

    def verdict(self, trajectory: Sequence[Point2]) -> Dict[str, Any]:
        """``evaluate`` plus what the pipeline, live view and AR overlay show: the legal citation,
        ``metrics["num_exits"]`` and the entry point (keys the old TrajectoryClassifier returned)."""
        res = self.evaluate(trajectory)
        exit_number = res["features"].get("exit_number")
        res["citation"] = CITATIONS.get(res["label"], "Código da Estrada, Art. 14.º-A")
        res["metrics"] = {"num_exits": exit_number} if exit_number else {}
        if trajectory:
            res["entry_x"], res["entry_y"] = float(trajectory[0][0]), float(trajectory[0][1])
        return res

    @staticmethod
    def _result(ok: bool, label: str, reason: str, confidence: float, lanes: Optional[List[str]] = None,
                features: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"is_compliant": ok, "label": label, "reason": reason, "lane_sequence": lanes or [],
                "confidence": confidence, "features": features or {}}
