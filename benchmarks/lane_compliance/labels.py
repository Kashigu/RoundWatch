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

from typing import Iterable, List, Sequence, Tuple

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


def realized_label(
    samples: Sequence[Sample],
    exit_number: int,
    ring_edges: Sequence[str],
    entry_edge: str,
    exit_edge: str,
    outer_lane: int = 0,
    inner_lane: int = 1,
    ring_junctions: Sequence[str] = (),
) -> str:
    """Classify one vehicle from its ordered (edge, lane) samples.

    Internal edges of the ring's junctions count as ring: on maps like Town03 most of the
    ring is junction area and lane changes happen there. Their lane index follows the ring
    lanes (0 = outer). Internal edges of other junctions are ignored.
    """
    ring_edges, ring_junctions = set(ring_edges), set(ring_junctions)

    def on_ring(edge: str) -> bool:
        return edge in ring_edges or junction_of(edge) in ring_junctions

    samples = _dedupe(s for s in samples if not s[0].startswith(":") or on_ring(s[0]))
    if not any(edge == exit_edge for edge, _ in samples):
        return UNDETERMINED
    ring = [lane for edge, lane in samples if on_ring(edge)]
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
