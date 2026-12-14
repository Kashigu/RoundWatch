"""3-lane lane rules for the roundabout_3lane experiment (does not change roundwatch/).

Adds one class to the project's three: INF_MIDDLE_MISUSE, a car going to exit 3+ that is not
in the inner lane before passing exit n-2 (decision 3). The other rules are the current
``LaneRuleEngine`` unchanged: on a 3-lane ring it treats "not the outer lane" as the inner
lane, which is what Art. 14.º-A n.º 1 b) asks before the previous exit.

    exit 1                                                   COMPLIANT_EXIT_1
    exit 2+, outer lane before passing exit n-1              INFRACTION_OUTER_MISUSE
    exit 3+, < 8 m in the inner lane before passing exit n-2 INFRACTION_MIDDLE_MISUSE   (new)
    otherwise                                                COMPLIANT_EXIT_2PLUS

``realized_label_3lane`` is the ground truth from SUMO: per ring *edge* (edge k runs from exit
k to exit k+1, so it is independent of the lane map's geometry), which lanes the car used.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from roundwatch.compliance.lane_map import LaneMap
from roundwatch.compliance.lane_rules import CITATIONS, LaneRuleConfig, LaneRuleEngine, _resample

Point2 = Tuple[float, float]

COMPLIANT_EXIT1 = "COMPLIANT_EXIT1"
COMPLIANT_EXIT2PLUS = "COMPLIANT_EXIT2PLUS"
INF_OUTER_MISUSE = "INF_OUTER_MISUSE"
INF_MIDDLE_MISUSE = "INF_MIDDLE_MISUSE"
UNDETERMINED = "UNDETERMINED"
CLASSES_4 = (COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS, INF_OUTER_MISUSE, INF_MIDDLE_MISUSE)

RULE_TO_LABEL = {
    "COMPLIANT_EXIT_1": COMPLIANT_EXIT1,
    "COMPLIANT_EXIT_2PLUS": COMPLIANT_EXIT2PLUS,
    "INFRACTION_OUTER_MISUSE": INF_OUTER_MISUSE,
    "INFRACTION_MIDDLE_MISUSE": INF_MIDDLE_MISUSE,
}
CITATION_MIDDLE = ("Infração ao Art. 14.º-A, n.º 1, al. b): via central ocupada antes de passar a saída "
                   "anterior à penúltima (saída 3+ pela via interior)")


class LaneRuleEngine3(LaneRuleEngine):
    """``LaneRuleEngine`` plus the middle-lane rule for exit 3+ on rings with 3+ lanes."""

    def __init__(self, lane_map: LaneMap, config: LaneRuleConfig = LaneRuleConfig()) -> None:
        super().__init__(lane_map, config)

    def inner_before(self, trajectory: Sequence[Point2], entry: str, before_leg: str) -> Tuple[float, float]:
        """(metres in the innermost lane, ring metres) driven before passing ``before_leg``."""
        lm = self.lane_map
        pts = _resample(trajectory, self.config.step_m)
        entry_angle = lm.leg_by_name(entry).angle_deg
        limit = lm.travelled_deg(entry_angle, lm.leg_by_name(before_leg).angle_deg)
        inner = total = 0.0
        for a, b in zip(pts, pts[1:]):
            pos = lm.locate(*a)
            if pos.zone != "ring" or lm.travelled_deg(entry_angle, pos.ring_angle) >= limit:
                continue
            d = math.dist(a, b)
            total += d
            inner += d if pos.lane_from_inside == 0 else 0.0
        return inner, total

    def evaluate(self, trajectory: Sequence[Point2]) -> Dict[str, Any]:
        res = super().evaluate(trajectory)
        f = res["features"]
        if res["label"] != "COMPLIANT_EXIT_2PLUS" or self.lane_map.ring_lane_count < 3 or (f.get("exit_number") or 0) < 3:
            return res
        prev = self.lane_map.previous_exit(f["entry_leg"], f["exit_leg"])
        before = self.lane_map.previous_exit(f["entry_leg"], prev) if prev else None
        if before is None:
            return res
        # "Reached the inner lane before exit n-2", not a share of the stretch: from a 2-lane entry
        # the car arrives in the middle lane and needs a lane change's length (~20 m at 30 km/h)
        # to reach the inner lane, which can be most of the short stretch to the 1st exit.
        inner_m, total_m = self.inner_before(trajectory, f["entry_leg"], before)
        f["inner_m_before_exit_n_minus_2"] = round(inner_m, 1)
        f["ring_m_before_exit_n_minus_2"] = round(total_m, 1)
        if total_m > 0 and inner_m < self.config.min_inner_run_m:
            return self._result(False, "INFRACTION_MIDDLE_MISUSE",
                                f"Art. 14.º-A n.º 1 b) Infraction: going to exit {f['exit_number']} but not in the "
                                f"inner lane before passing exit {f['exit_number'] - 2} ({before}).",
                                0.9, res["lane_sequence"], f)
        return res

    def verdict(self, trajectory: Sequence[Point2]) -> Dict[str, Any]:
        res = super().verdict(trajectory)
        if res["label"] == "INFRACTION_MIDDLE_MISUSE":
            res["citation"] = CITATION_MIDDLE
        return res


def realized_label_3lane(samples: Sequence[Tuple[str, int]], route: Sequence[str], exit_number: int,
                         inner_lane: int = 2, min_run: int = 10) -> str:
    """Ground truth from SUMO (edge, lane index) samples; lane 0 = outer. ``route`` is the
    vehicle's edge list: in_X, ring edge 0..n-1, out_Y. A lane counts as used on a ring edge
    only for a run of at least ``min_run`` samples (0.5 s at 20 Hz): a car that crosses a lane
    in one move has not driven in it."""
    from itertools import groupby

    if not any(edge == route[-1] for edge, _ in samples):
        return UNDETERMINED
    ring_k = {edge: k for k, edge in enumerate(route[1:-1])}
    used: Dict[int, set] = {}
    for (edge, lane), run in groupby(samples):
        if edge in ring_k and len(list(run)) >= min_run:
            used.setdefault(ring_k[edge], set()).add(lane)
    if not used:
        return UNDETERMINED
    if exit_number == 1:
        return COMPLIANT_EXIT1
    before_prev = set().union(*(used.get(k, set()) for k in range(exit_number - 1)))
    if before_prev <= {0}:
        return INF_OUTER_MISUSE
    if exit_number >= 3:
        before_n2 = set().union(*(used.get(k, set()) for k in range(exit_number - 2)))
        if inner_lane not in before_n2:
            return INF_MIDDLE_MISUSE
    return COMPLIANT_EXIT2PLUS


__all__ = ["LaneRuleEngine3", "realized_label_3lane", "CLASSES_4", "RULE_TO_LABEL", "CITATIONS"]
