"""SUMO signal bits -> CARLA light state (roundwatch/simulation/vehicle_lights.py)."""

from __future__ import annotations

from roundwatch.simulation import vehicle_lights as vl


def test_blinker_side():
    assert vl.blinker_side(None) is None
    assert vl.blinker_side(0) is None
    assert vl.blinker_side(vl.SUMO_BLINKER_RIGHT) == "right"
    assert vl.blinker_side(vl.SUMO_BLINKER_LEFT | vl.SUMO_BRAKELIGHT) == "left"
    assert vl.blinker_side(vl.SUMO_BLINKER_EMERGENCY) == "both"
    assert vl.blinker_side(vl.SUMO_BRAKELIGHT) is None


def test_light_state_keeps_headlights_and_copies_blinkers_and_brake():
    bits = vl.carla_light_state(vl.CARLA_HEADLIGHTS, vl.SUMO_BLINKER_LEFT | vl.SUMO_BRAKELIGHT)
    assert bits == vl.CARLA_HEADLIGHTS | vl.CARLA_LEFT_BLINKER | vl.CARLA_BRAKE
    assert vl.carla_light_state(0, vl.SUMO_BLINKER_RIGHT) == vl.CARLA_RIGHT_BLINKER
    assert vl.carla_light_state(0, None) == 0


def test_light_state_clears_blinkers_that_went_off():
    # the base may carry last tick's blinker/brake bits; only SUMO's current signals count
    stale = vl.CARLA_HEADLIGHTS | vl.CARLA_RIGHT_BLINKER | vl.CARLA_BRAKE
    assert vl.carla_light_state(stale, 0) == vl.CARLA_HEADLIGHTS


def test_vehicle_without_blinkers_shows_none_but_keeps_brake():
    sig = vl.SUMO_BLINKER_RIGHT | vl.SUMO_BRAKELIGHT
    assert vl.carla_light_state(0, sig, blinkers=False) == vl.CARLA_BRAKE


def test_uses_blinker_param_only_no_turns_blinkers_off():
    assert vl.uses_blinker_from_param("no") is False
    assert vl.uses_blinker_from_param(" No ") is False
    assert vl.uses_blinker_from_param("") is True  # SUMO returns "" when the car has no such parameter
    assert vl.uses_blinker_from_param(None) is True
    assert vl.uses_blinker_from_param("yes") is True
