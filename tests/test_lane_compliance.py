import json

import pytest

from roundwatch.bench.lane_compliance.labels import (
    COMPLIANT_EXIT1,
    COMPLIANT_EXIT2PLUS,
    INF_DIRECT_CUTOFF,
    INF_OUTER_MISUSE,
    UNDETERMINED,
    junction_of,
    realized_label,
)
from roundwatch.bench.lane_compliance.scenario import (
    BLINKER_MODELS,
    LABELS,
    ScenarioVehicle,
    generate_scenario,
    load_scenario,
    save_scenario,
)
from roundwatch.bench.lane_compliance.sumo_maps import blueprint_id, vtype_id


# --- scenarios ------------------------------------------------------------------------------

def test_same_seed_gives_identical_scenario():
    a = generate_scenario("a", 7)
    b = generate_scenario("b", 7)
    assert a.vehicles == b.vehicles
    assert generate_scenario("c", 8).vehicles != a.vehicles


def test_labels_are_exactly_balanced_and_consistent():
    scenario = generate_scenario("x", 101)
    counts = list(scenario.label_counts.values())
    assert max(counts) - min(counts) <= 1
    for v in scenario.vehicles:
        if v.label == "COMPLIANT_EXIT1":
            assert (v.exit_number, v.lane, v.behaviour) == (1, "outer", "compliant")
        elif v.label == "COMPLIANT_EXIT2PLUS":
            assert v.exit_number >= 2 and (v.lane, v.behaviour) == ("inner", "compliant")
        else:
            assert v.exit_number >= 2 and (v.lane, v.behaviour) == ("outer", "outer_misuse")
    departs = [v.depart for v in scenario.vehicles]
    assert departs == sorted(departs)


def test_behaviour_is_independent_of_car_model():
    scenario = generate_scenario("x", 3, duration_s=900)
    violator_models = {v.model for v in scenario.vehicles if v.behaviour == "outer_misuse"}
    assert len(violator_models) >= 4


def test_save_and_load_round_trip(tmp_path):
    scenario = generate_scenario("s1", 5)
    folder = save_scenario(scenario, root=tmp_path)
    loaded = load_scenario(folder)
    assert loaded.vehicles == scenario.vehicles
    meta = json.loads((folder / "scenario.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 5 and set(meta["label_counts"]) == set(LABELS)
    with pytest.raises(FileExistsError):
        save_scenario(scenario, root=tmp_path)


def test_uses_blinker_share_is_exact_and_independent_of_the_label():
    scenario = generate_scenario("x", 21, duration_s=900, no_blinker_share=0.5)
    without = [v for v in scenario.vehicles if not v.uses_blinker]
    assert abs(len(without) - len(scenario.vehicles) / 2) <= 1
    # every lane-use class has cars with and without blinkers
    assert {v.label for v in without} == set(LABELS)
    assert {v.label for v in scenario.vehicles if v.uses_blinker} == set(LABELS)


def test_uses_blinker_share_changes_nothing_else():
    def without_blinker_column(scenario):
        return [(v.vid, v.depart, v.entry, v.exit_number, v.lane, v.behaviour, v.model, v.label)
                for v in scenario.vehicles]

    everyone = generate_scenario("x", 9, no_blinker_share=0.0)
    half = generate_scenario("x", 9, no_blinker_share=0.5)
    assert all(v.uses_blinker for v in everyone.vehicles)
    assert without_blinker_column(everyone) == without_blinker_column(half)


def test_default_models_all_show_blinkers():
    scenario = generate_scenario("x", 4, duration_s=600)
    assert {v.model for v in scenario.vehicles} <= set(BLINKER_MODELS)


def test_uses_blinker_round_trip_and_older_scenarios_default_to_yes(tmp_path):
    scenario = generate_scenario("s1", 6)
    folder = save_scenario(scenario, root=tmp_path)
    assert load_scenario(folder).vehicles == scenario.vehicles
    rows = (folder / "vehicles.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith(",uses_blinker") and {row.rsplit(",", 1)[1] for row in rows[1:]} == {"yes", "no"}
    # a scenario written before the column existed (s101, s102): every car uses its blinkers
    old_rows = [row.rsplit(",", 1)[0] for row in rows]
    (folder / "vehicles.csv").write_text("\n".join(old_rows) + "\n", encoding="utf-8")
    assert all(v.uses_blinker for v in load_scenario(folder).vehicles)


def test_invalid_vehicle_is_rejected():
    with pytest.raises(ValueError):
        ScenarioVehicle("v1", 1.0, 0, 1, "middle", "compliant", "vehicle.audi.tt", "COMPLIANT_EXIT1")


def test_behaviour_suffix_maps_back_to_blueprint():
    assert vtype_id("vehicle.audi.tt", "compliant") == "vehicle.audi.tt"
    assert vtype_id("vehicle.audi.tt", "outer_misuse") == "vehicle.audi.tt__outer_misuse"
    assert blueprint_id("vehicle.audi.tt__outer_misuse") == "vehicle.audi.tt"
    assert blueprint_id("vehicle.audi.tt") == "vehicle.audi.tt"


# --- realized labels ------------------------------------------------------------------------

RING = ("ring_EN", "ring_NW", "ring_WS")


def label(samples, exit_number, ring_junctions=()):
    return realized_label(samples, exit_number, RING, entry_edge="in_E", exit_edge="out_X",
                          ring_junctions=ring_junctions)


def test_realized_labels_for_each_class():
    assert label([("in_E", 0), ("ring_EN", 0), ("out_X", 0)], 1) == COMPLIANT_EXIT1
    assert label([("in_E", 1), ("ring_EN", 1), ("ring_NW", 0), ("out_X", 0)], 2) == COMPLIANT_EXIT2PLUS
    assert label([("in_E", 0), ("ring_EN", 0), ("ring_NW", 0), ("out_X", 0)], 2) == INF_OUTER_MISUSE
    assert label([("in_E", 1), ("ring_EN", 1), ("ring_NW", 1), ("out_X", 0)], 2) == INF_DIRECT_CUTOFF


def test_unfinished_trip_is_undetermined():
    assert label([("in_E", 0), ("ring_EN", 0)], 1) == UNDETERMINED


def test_lane_change_inside_ring_junction_counts():
    # Town03-style: the move to the outer lane happens on a ring junction's internal edge.
    samples = [("in_E", 1), ("ring_EN", 1), (":J7_1", 1), (":J7_1", 0), ("out_X", 0)]
    assert label(samples, 2, ring_junctions=("J7",)) == COMPLIANT_EXIT2PLUS
    assert label(samples, 2) == INF_DIRECT_CUTOFF  # without junction knowledge it looks late


def test_town03_single_lane_junction_connections_keep_their_ring_lane():
    # Logged for v006 (R30 -> 2nd exit R28) in the s101 Town03 recording: it stays in the inner
    # ring lane (index 1) and leaves from it. The junction connections :1205_3 and :1082_6 have
    # one lane, so SUMO reports index 0 ("outer") there; read raw, the car looked compliant.
    from roundwatch.bench.lane_compliance.labels import junction_lane_table
    from roundwatch.simulation.maps import get_map

    spec = get_map("town03")
    table = junction_lane_table("town03")
    assert table[":1205_3_0"] == 1 and table[":1082_6_0"] == 1  # inner ring lane
    assert table[":1736_0_1"] is None                            # entry connection, not the ring yet
    samples = [("30", 1), (":1736_0", 1), ("-10", 1), (":1205_3", 0), (":1082_6", 0), (":1682_2", 1), ("-28", 1)]
    kw = dict(entry_edge="30", exit_edge="-28", ring_junctions=("1205", "1082", "1736"))
    assert realized_label(samples, 2, spec.ring_edges, **kw) == COMPLIANT_EXIT2PLUS  # the old, wrong answer
    assert realized_label(samples, 2, spec.ring_edges, junction_lanes=table, **kw) == INF_DIRECT_CUTOFF


def test_exit_one_at_entry_junction_uses_entry_lane():
    assert label([("in_E", 0), ("out_X", 0)], 1) == COMPLIANT_EXIT1


def test_junction_id_parsing():
    assert junction_of(":35.11_0") == "35.11"
    assert junction_of(":1205_1") == "1205"
    assert junction_of("ring_EN") is None


# --- map adapters (need SUMO) ---------------------------------------------------------------

def _sumo_available():
    try:
        from roundwatch.bench.lane_compliance.sumo_maps import _sumolib

        _sumolib()
        return True
    except Exception:  # noqa: BLE001
        return False


sumo = pytest.mark.skipif(not _sumo_available(), reason="SUMO_HOME / sumolib not available")


@sumo
@pytest.mark.parametrize("map_name", ["roundabout_2lane", "town03"])
def test_adapters_are_valid(map_name):
    from roundwatch.bench.lane_compliance.sumo_maps import get_adapter, validate_adapter

    validate_adapter(get_adapter(map_name))


@sumo
def test_custom_map_routes_follow_the_ring():
    from roundwatch.bench.lane_compliance.sumo_maps import get_adapter, route_edges

    adapter = get_adapter("roundabout_2lane")
    assert route_edges(adapter, 0, 1) == ["in_E", "ring_EN", "out_N"]
    assert route_edges(adapter, 0, 2) == ["in_E", "ring_EN", "ring_NW", "out_W"]


@sumo
def test_compile_writes_runnable_files(tmp_path):
    from roundwatch.bench.lane_compliance.sumo_maps import compile_scenario, get_adapter

    scenario = generate_scenario("t", 11, duration_s=60)
    adapter = get_adapter("town03")
    cfg = compile_scenario(scenario, adapter, out_dir=tmp_path)
    routes = (tmp_path / "routes.rou.xml").read_text(encoding="utf-8")
    compiled = json.loads((tmp_path / "compiled.json").read_text(encoding="utf-8"))
    assert cfg.exists() and routes.count("<vehicle ") == len(scenario.vehicles)
    assert "__outer_misuse" in routes
    without_blinker = sum(1 for v in scenario.vehicles if not v.uses_blinker)
    assert without_blinker > 0 and routes.count('<param key="uses_blinker" value="no"/>') == without_blinker
    # Town03 has 3 legs: scenario leg 3 is spread over the map's legs.
    assert {v["entry_leg"] for v in compiled["vehicles"]} <= {"R28", "R30", "R8"}
    assert compiled["ring_junctions"]


# --- benchmark 1 evaluation -----------------------------------------------------------------

import math  # noqa: E402

from roundwatch.bench.lane_compliance.evaluate import (  # noqa: E402
    MISSED,
    associate,
    inferred_exits,
    judge,
    make_geometry,
    score,
)


def _drive(exit_number, radius_at):
    """Synthetic drive on roundabout_2lane: east entry, clockwise in CARLA coordinates."""
    pts = [(60.0 - i, 0.0) for i in range(0, 38, 2)]
    steps = 40 * exit_number
    for k in range(steps + 1):
        a = math.radians(-90.0 * exit_number * k / steps)
        r = radius_at(k / steps)
        pts.append((r * math.cos(a), r * math.sin(a)))
    end = math.radians(-90.0 * exit_number)
    pts += [((22 + d) * math.cos(end), (22 + d) * math.sin(end)) for d in range(2, 40, 2)]
    return pts


@pytest.mark.parametrize("engine", ["radius", "lane_map"])
@pytest.mark.parametrize("exit_number, radius_at, expected", [
    (1, lambda f: 20.0, COMPLIANT_EXIT1),
    (2, lambda f: 20.0, INF_OUTER_MISUSE),
    (2, lambda f: 16.0 if f < 0.8 else 20.0, COMPLIANT_EXIT2PLUS),
    (2, lambda f: 16.0, INF_DIRECT_CUTOFF),
])
def test_rule_engine_on_custom_map_geometry(engine, exit_number, radius_at, expected):
    if engine == "lane_map" and expected == INF_DIRECT_CUTOFF:
        expected = COMPLIANT_EXIT2PLUS  # cutoffs are out of scope for the lane-map engine (3 classes)
    geometry = make_geometry("roundabout_2lane", engine)
    trajectory = _drive(exit_number, radius_at)
    assert judge(geometry, trajectory)[0] == expected
    assert inferred_exits(geometry, trajectory) == exit_number


def test_score_counts_false_accusations_and_coverage():
    pairs = [
        (COMPLIANT_EXIT1, COMPLIANT_EXIT1),
        (COMPLIANT_EXIT2PLUS, INF_OUTER_MISUSE),   # false accusation
        (INF_OUTER_MISUSE, INF_OUTER_MISUSE),
        (INF_OUTER_MISUSE, MISSED),                # not judged
    ]
    m = score(pairs, ghost_violations=1)
    assert m["coverage"] == 0.75 and m["accuracy"] == 0.5
    v = m["violation"]
    assert v["flagged"] == 3 and v["false_accusations"] == 2
    assert v["precision"] == round(1 / 3, 3) and v["recall"] == 0.5
    assert m["per_class"][INF_OUTER_MISUSE] == {"support": 2, "precision": 0.5, "recall": 0.5}


def test_tracks_are_associated_to_the_nearest_vehicle():
    rec = {"frames": [
        {"frame": 0, "vehicles": [{"sumo_id": "a", "x": 0.0, "y": 0.0}, {"sumo_id": "b", "x": 10.0, "y": 0.0}]},
        {"frame": 1, "vehicles": [{"sumo_id": "a", "x": 1.0, "y": 0.0}, {"sumo_id": "b", "x": 11.0, "y": 0.0}]},
    ]}
    tracks = {0: {7: (0.5, 0.0), 8: (9.0, 0.5), 9: (40.0, 40.0)}, 1: {7: (1.2, 0.0), 8: (10.8, 0.0)}}
    follows = associate(rec, tracks)
    assert follows[7] == {"a": 2} and follows[8] == {"b": 2}
    assert not follows[9]  # ghost: never near a vehicle
