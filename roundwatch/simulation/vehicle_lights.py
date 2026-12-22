"""SUMO vehicle signals -> CARLA vehicle light state, for blinkers and brake lights.

SUMO's drivers switch their blinkers on by themselves before a lane change or a turn, and SUMO
reports them as signal bits (``traci.vehicle.getSignals``). The CARLA bridge's own converter
(``BridgeHelper.get_carla_lights_state``) also copies SUMO's front-light and door bits, which
SUMO never sets in our runs, so it would switch off the headlights the recorder turns on at
night. This module copies only what we want: blinkers and brake lights, on top of a base state
(the headlights, or nothing).

A vehicle that "doesn't use blinkers" keeps SUMO's driving but never shows a blinker: pass
``blinkers=False``. The raw SUMO bits are still logged, so the ground truth says when it
*would* have signalled.

Plain ints, no ``carla`` import: wrap the result with ``carla.VehicleLightState(int)``.
"""

from __future__ import annotations

from typing import Optional

# SUMO signal bits (libsumo/traci VehicleSignal)
SUMO_BLINKER_RIGHT = 1 << 0
SUMO_BLINKER_LEFT = 1 << 1
SUMO_BLINKER_EMERGENCY = 1 << 2
SUMO_BRAKELIGHT = 1 << 3

# CARLA carla.VehicleLightState bits (0.9.15)
CARLA_POSITION = 1
CARLA_LOW_BEAM = 2
CARLA_BRAKE = 8
CARLA_RIGHT_BLINKER = 16
CARLA_LEFT_BLINKER = 32
CARLA_HEADLIGHTS = CARLA_POSITION | CARLA_LOW_BEAM

# SUMO vehicle parameter (<param key=... value="no"/> in the routes file) for a car that never
# shows its blinkers; written by roundwatch/bench/lane_compliance/sumo_maps.py, read by the recorder.
USES_BLINKER_PARAM = "uses_blinker"


def uses_blinker_from_param(value: Optional[str]) -> bool:
    """The parameter's value as read from SUMO ("" when the car has none): only "no" turns blinkers off."""
    return (value or "").strip().lower() != "no"


def blinker_side(sumo_signals: Optional[int]) -> Optional[str]:
    """Which blinker SUMO has on: "left", "right", "both" (hazards or both bits) or None."""
    if not sumo_signals:
        return None
    right = bool(sumo_signals & (SUMO_BLINKER_RIGHT | SUMO_BLINKER_EMERGENCY))
    left = bool(sumo_signals & (SUMO_BLINKER_LEFT | SUMO_BLINKER_EMERGENCY))
    if right and left:
        return "both"
    return "right" if right else "left" if left else None


def carla_light_state(base: int, sumo_signals: Optional[int], blinkers: bool = True, brake: bool = True) -> int:
    """CARLA light bits for one vehicle: ``base`` plus SUMO's blinkers (if ``blinkers``) and brake light."""
    light_bits = base & ~(CARLA_RIGHT_BLINKER | CARLA_LEFT_BLINKER | CARLA_BRAKE)
    signal_bits = sumo_signals or 0
    side_on = blinker_side(signal_bits) if blinkers else None
    if side_on in ("right", "both"):
        light_bits |= CARLA_RIGHT_BLINKER
    if side_on in ("left", "both"):
        light_bits |= CARLA_LEFT_BLINKER
    if brake and signal_bits & SUMO_BRAKELIGHT:
        light_bits |= CARLA_BRAKE
    return light_bits
