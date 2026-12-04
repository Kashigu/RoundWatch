# Benchmark 1 — s101__roundabout_2lane__ClearNoon

Scenario `s101` on `roundabout_2lane`, weather `ClearNoon`. Perception: `yolo11s_1280x720_auto`.

Vehicles scored: **63** (realized labels from the recorded SUMO lanes; 0 excluded because their trip did not finish in the recording). Recorded labels match the SUMO dry run for 100% of vehicles.

## Summary

| Setup | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | False accusations | Exit count correct |
|---|---|---|---|---|---|---|---|
| A (true positions) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 (0 ghost) | 1.000 |
| B (perceived tracks) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 (0 ghost) | 1.000 |

## A (true positions)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 1.0 | 1.0 |
| COMPLIANT_EXIT2PLUS | 21 | 1.0 | 1.0 |
| INF_OUTER_MISUSE | 21 | 1.0 | 1.0 |
| INF_DIRECT_CUTOFF | 0 | — | — |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | INF_DIRECT_CUTOFF | UNDETERMINED | MISSED |
|---|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 0 | 0 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 21 | 0 | 0 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 21 | 0 | 0 | 0 |
| INF_DIRECT_CUTOFF | 0 | 0 | 0 | 0 | 0 | 0 |

## B (perceived tracks)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 1.0 | 1.0 |
| COMPLIANT_EXIT2PLUS | 21 | 1.0 | 1.0 |
| INF_OUTER_MISUSE | 21 | 1.0 | 1.0 |
| INF_DIRECT_CUTOFF | 0 | — | — |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | INF_DIRECT_CUTOFF | UNDETERMINED | MISSED |
|---|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 0 | 0 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 21 | 0 | 0 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 21 | 0 | 0 | 0 |
| INF_DIRECT_CUTOFF | 0 | 0 | 0 | 0 | 0 | 0 |

Tracking: 86 tracks; 63 vehicles followed by a track; 3 split over 2+ tracks; 11 ghost tracks (0 flagged as a violation).
