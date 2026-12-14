"""Realized lane-use labels: what a vehicle actually did, from the SUMO lanes it drove in.

The intended label in ``vehicles.csv`` is what the driver was told to do; SUMO may not
manage it (e.g. no room to change lanes before the exit). Benchmarks score against the
realized label computed here from the per-step (edge, lane index) samples.

Rules (Art. 14.º-A, lane use only):
    exit 1   stays in the outer lane                     -> COMPLIANT_EXIT1
    exit 2+  uses the inner lane, leaves from the outer  -> COMPLIANT_EXIT2PLUS
    exit 2+  never uses the inner lane                   -> INF_OUTER_MISUSE
    any exit leaves the ring from the inner lane         -> INF_DIRECT_CUTOFF
    not seen on the ring/entry, or never reached its exit -> UNDETERMINED
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

COMPLIANT_EXIT1 = "COMPLIANT_EXIT1"
COMPLIANT_EXIT2PLUS = "COMPLIANT_EXIT2PLUS"
INF_OUTER_MISUSE = "INF_OUTER_MISUSE"
INF_DIRECT_CUTOFF = "INF_DIRECT_CUTOFF"
UNDETERMINED = "UNDETERMINED"
REALIZED_LABELS = (COMPLIANT_EXIT1, COMPLIANT_EXIT2PLUS, INF_OUTER_MISUSE, INF_DIRECT_CUTOFF, UNDETERMINED)

Sample = Tuple[str, int]  # (SUMO edge id, lane index)


def _dedupe(samples: Iterable[Sample]) -> List[Sample]:
    out: List[Sample] = []
    for sample in samples:
        if not out or out[-1] != sample:
            out.append(sample)
    return out


def junction_of(edge: str) -> str | None:
    """Junction id of a SUMO internal edge (':<junction>_<n>'), else None."""
    if not edge.startswith(":"):
        return None
    return edge[1:].rsplit("_", 1)[0]


def junction_lane_table(map_name: str) -> Dict[str, Optional[int]]:
    """Internal (junction) lane id -> the ring lane it belongs to, counted like SUMO's ring lane
    indices (0 = outer); None for connections that are still part of the entry.

    SUMO's index of an internal lane says nothing about the ring lane: a junction connection
    with a single lane is always index 0, so a car on the inner ring lane inside a junction
    (most of Town03's ring) looks like it is in the outer lane. The lane map classifies each
    connection by the normal lane it starts from; that lane's index is used instead. Exit
    connections keep the lane the car left the ring from, which is what the cutoff rule needs.
    """
    from roundwatch.compliance.lane_map import load_lane_map

    table: Dict[str, Optional[int]] = {}
    for lane in load_lane_map(map_name).lanes:
        if not lane.is_connection:
            continue
        table[lane.lane_id] = None if lane.zone == "entry" else lane.lanes_here - 1 - lane.lane_from_inside
    return table


def realized_label(
    samples: Sequence[Sample],
    exit_number: int,
    ring_edges: Sequence[str],
    entry_edge: str,
    exit_edge: str,
    outer_lane: int = 0,
    inner_lane: int = 1,
    ring_junctions: Sequence[str] = (),
    junction_lanes: Optional[Mapping[str, Optional[int]]] = None,
) -> str:
    """Classify one vehicle from its ordered (edge, lane) samples.

    Internal edges of the ring's junctions count as ring: on maps like Town03 most of the
    ring is junction area and lane changes happen there. Internal edges of other junctions
    are ignored.

    ``junction_lanes`` (from ``junction_lane_table``) gives the real ring lane of each internal
    lane and should always be passed. Without it the internal lane's own SUMO index is used,
    which is wrong for single-lane connections (always 0, "outer"); kept only for
    hand-written samples in tests.
    """
    ring_edges, ring_junctions = set(ring_edges), set(ring_junctions)

    def on_ring(edge: str) -> bool:
        return edge in ring_edges or junction_of(edge) in ring_junctions

    def resolve(sample: Sample) -> Optional[Sample]:
        edge, lane = sample
        if not edge.startswith(":"):
            return sample
        if junction_lanes is not None:
            ring_lane = junction_lanes.get(f"{edge}_{lane}")
            return None if ring_lane is None else (edge, ring_lane)
        return sample if on_ring(edge) else None

    samples = _dedupe(r for r in (resolve(s) for s in samples) if r is not None)
    if not any(edge == exit_edge for edge, _ in samples):
        return UNDETERMINED
    # Every internal lane left after resolve() is part of the ring (or leaves it)
    ring = [lane for edge, lane in samples if edge.startswith(":") or on_ring(edge)]
    if not ring:
        # Exit 1 can leave at the same junction it entered (e.g. Town03 road 8), never
        # touching a ring edge: judge it by the lane it used on the entry.
        entry = [lane for edge, lane in samples if edge == entry_edge]
        if exit_number == 1 and entry:
            return COMPLIANT_EXIT1 if entry[-1] == outer_lane else INF_DIRECT_CUTOFF
        return UNDETERMINED
    if ring[-1] == inner_lane:
        return INF_DIRECT_CUTOFF
    if exit_number == 1:
        return COMPLIANT_EXIT1
    return COMPLIANT_EXIT2PLUS if inner_lane in ring else INF_OUTER_MISUSE
