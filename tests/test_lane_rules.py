"""Tests for the lane-map rule engine (synthetic trajectories on the SUMO-built lane maps; no CARLA)."""

from __future__ import annotations

import math

import pytest

from roundwatch.compliance.lane_rules import LaneRuleConfig, LaneRuleEngine


@pytest.fixture(scope="module")
def engine():
    return LaneRuleEngine.for_map("roundabout_2lane")


def lane_coords(lm, lane_id):
    return list(next(ln for ln in lm.lanes if ln.lane_id == lane_id).centreline.coords)


def drive(lm, entry, entry_lane, exit_, radius_at):
    """Entry lane centreline, then an arc around the ring (clockwise in CARLA = the direction of
    travel) with radius ``radius_at(fraction of the arc)``, then the exit lane centreline."""
    cx, cy = lm.centre
    start = lane_coords(lm, f"in_{entry}_{entry_lane}")
    end = lane_coords(lm, f"out_{exit_}_0")
    a0 = math.degrees(math.atan2(start[-1][1] - cy, start[-1][0] - cx))
    a1 = math.degrees(math.atan2(end[0][1] - cy, end[0][0] - cx))
    sweep = (a0 - a1) % 360.0
    arc = []
    for k in range(1, int(sweep) * 2):
        f = k / (sweep * 2)
        a = math.radians(a0 - f * sweep)
        r = radius_at(f)
        arc.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return start + arc + end


INNER, OUTER = 16.0, 20.0   # ring lane centres on roundabout_2lane


def test_exit_numbers_and_legs(engine):
    lm = engine.lane_map
    res = engine.evaluate(drive(lm, "E", 1, "W", lambda f: INNER if f < 0.7 else OUTER))
    assert res["features"]["entry_leg"] == "E" and res["features"]["exit_leg"] == "W"
    assert res["features"]["exit_number"] == 2


def test_each_label(engine):
    lm = engine.lane_map
    assert engine.evaluate(drive(lm, "E", 0, "N", lambda f: OUTER))["label"] == "COMPLIANT_EXIT_1"
    # 2nd exit: inner lane, moves to the outer lane after passing the 1st exit
    assert engine.evaluate(drive(lm, "E", 1, "W", lambda f: INNER if f < 0.6 else OUTER))["label"] == "COMPLIANT_EXIT_2PLUS"
    assert engine.evaluate(drive(lm, "E", 0, "W", lambda f: OUTER))["label"] == "INFRACTION_OUTER_MISUSE"
    # Stays in the inner lane up to the exit and leaves across the outer lane. Cutoffs are out of
    # scope by default (3 classes): judged on the other rules it is a compliant 2nd+ exit.
    cutoff = drive(lm, "E", 1, "S", lambda f: INNER)
    assert engine.evaluate(cutoff)["label"] == "COMPLIANT_EXIT_2PLUS"
    with_cutoffs = LaneRuleEngine(lm, LaneRuleConfig(detect_cutoff=True))
    assert with_cutoffs.evaluate(cutoff)["label"] == "INFRACTION_DIRECT_CUTOFF"
    assert with_cutoffs.evaluate(drive(lm, "E", 1, "W", lambda f: INNER if f < 0.6 else OUTER))["label"] == \
        "COMPLIANT_EXIT_2PLUS"


def test_moving_over_right_after_the_previous_exit_is_compliant(engine):
    # E -> W is the 2nd exit; N (the previous exit) is about halfway. Inner lane until just past N,
    # outer from there: less than half the ring distance is in the inner lane (the inner lane is
    # shorter), which a whole-ring share would call misuse. The law allows it.
    lm = engine.lane_map
    path = drive(lm, "E", 1, "W", lambda f: INNER if f < 0.55 else OUTER)
    res = engine.evaluate(path)
    assert res["features"]["previous_exit"] == "N"
    assert res["features"]["inner_m"] < res["features"]["outer_m"]
    assert res["label"] == "COMPLIANT_EXIT_2PLUS"
    # ...but in the outer lane already well before passing N is outer-lane misuse
    assert engine.evaluate(drive(lm, "E", 1, "W", lambda f: INNER if f < 0.2 else OUTER))["label"] == \
        "INFRACTION_OUTER_MISUSE"


def test_frame_rate_does_not_matter(engine):
    lm = engine.lane_map
    path = drive(lm, "N", 1, "S", lambda f: INNER if f < 0.6 else OUTER)
    dense = []
    for a, b in zip(path, path[1:]):  # ~10x the points
        dense += [(a[0] + (b[0] - a[0]) * t / 10, a[1] + (b[1] - a[1]) * t / 10) for t in range(10)]
    assert engine.evaluate(path)["label"] == engine.evaluate(dense)["label"] == "COMPLIANT_EXIT_2PLUS"


def test_incomplete_trips_are_not_judged(engine):
    lm = engine.lane_map
    path = drive(lm, "E", 1, "W", lambda f: INNER)
    ring_only = path[len(lane_coords(lm, "in_E_1")) + 5: -len(lane_coords(lm, "out_W_0")) - 5]
    assert engine.evaluate(ring_only)["label"] == "TRANSIT_INCOMPLETE"
    assert engine.evaluate(path[:3])["label"] == "INSUFFICIENT_DATA"

    # A stray exit-zone point BEFORE entering the ring must not count as the vehicle's exit
    entry_splitter_tip = [(-23.77, -0.07), (-23.49, 0.10), (-20.97, 5.67), (-20.12, 6.55), (-19.05, 7.66), (-18.64, 8.07)]
    res = engine.evaluate(entry_splitter_tip)
    assert res["label"] == "TRANSIT_INCOMPLETE" and res["features"]["exit_leg"] is None


def test_verdict_has_what_the_pipeline_and_overlay_show(engine):
    lm = engine.lane_map
    path = drive(lm, "E", 0, "W", lambda f: OUTER)
    res = engine.verdict(path)
    assert res["label"] == "INFRACTION_OUTER_MISUSE" and not res["is_compliant"]
    assert "14.º-A" in res["citation"]
    assert res["metrics"] == {"num_exits": 2}
    assert (res["entry_x"], res["entry_y"]) == pytest.approx(path[0])


def test_three_class_scoring_keeps_the_four_class_label():
    from roundwatch.bench.lane_compliance.evaluate import collapse_rows, to_3class

    assert to_3class("INF_DIRECT_CUTOFF", 1) == "COMPLIANT_EXIT1"
    assert to_3class("INF_DIRECT_CUTOFF", 3) == "COMPLIANT_EXIT2PLUS"
    assert to_3class("INF_OUTER_MISUSE", 2) == "INF_OUTER_MISUSE"
    rows = [{"true": "INF_DIRECT_CUTOFF", "pred": "COMPLIANT_EXIT2PLUS", "exit_number": 2, "inferred_exits": 2}]
    collapse_rows(rows)
    assert rows[0]["true"] == rows[0]["pred"] == "COMPLIANT_EXIT2PLUS"
    assert rows[0]["true_4class"] == "INF_DIRECT_CUTOFF"


def test_town03_counts_exits_past_road_61():
    town03 = LaneRuleEngine.for_map("town03")
    lm = town03.lane_map
    # A car from R28 leaving at R30: passes road 61 on the way, but that is its 1st exit.
    entry = lane_coords(lm, "28_0")
    exit_ = lane_coords(lm, "-30_0")
    cx, cy = lm.centre
    a0 = math.degrees(math.atan2(entry[-1][1] - cy, entry[-1][0] - cx))
    a1 = math.degrees(math.atan2(exit_[0][1] - cy, exit_[0][0] - cx))
    sweep = (a0 - a1) % 360.0
    arc = [(cx + 23.4 * math.cos(math.radians(a0 - sweep * k / 60)), cy + 23.4 * math.sin(math.radians(a0 - sweep * k / 60)))
           for k in range(1, 60)]
    res = town03.evaluate(entry + arc + exit_)
    assert (res["features"]["entry_leg"], res["features"]["exit_leg"], res["features"]["exit_number"]) == ("R28", "R30", 1)


@pytest.mark.parametrize("map_name", ["roundabout_2lane", "roundabout_oval", "town03"])
def test_the_legal_path_is_judged_compliant(map_name):
    # What the AR overlay shows as legal must pass the rules, for every entry and exit.
    rules = LaneRuleEngine.for_map(map_name)
    lm = rules.lane_map
    for entry in (leg.name for leg in lm.legs if leg.is_entry):
        for exit_ in (leg.name for leg in lm.exits):
            if exit_ == entry:
                continue  # U-turns: not in the scenarios
            n = lm.exit_number(entry, exit_)
            res = rules.evaluate(rules.legal_path(entry, exit_))
            assert (res["features"]["entry_leg"], res["features"]["exit_leg"], res["features"]["exit_number"]) == \
                (entry, exit_, n), (map_name, entry, exit_)
            assert res["label"] == ("COMPLIANT_EXIT_1" if n == 1 else "COMPLIANT_EXIT_2PLUS"), (map_name, entry, exit_, res["reason"])
