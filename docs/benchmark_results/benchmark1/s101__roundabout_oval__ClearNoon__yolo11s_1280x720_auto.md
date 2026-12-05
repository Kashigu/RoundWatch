# Benchmark 1 — s101__roundabout_oval__ClearNoon

Scenario `s101` on `roundabout_oval`, weather `ClearNoon`. Perception: `yolo11s_1280x720_auto`.

Vehicles scored: **63** (realized labels from the recorded SUMO lanes; 0 excluded because their trip did not finish in the recording). Recorded labels match the SUMO dry run for 100% of vehicles.

## Summary

| Setup | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | False accusations | Exit count correct |
|---|---|---|---|---|---|---|---|
| A (true positions) | 1.000 | 0.968 | 0.968 | 0.913 | 1.000 | 2 (0 ghost) | 1.000 |
| B (perceived tracks) | 0.984 | 0.937 | 0.952 | 0.909 | 0.952 | 2 (0 ghost) | 0.984 |

## A (true positions)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 1.0 | 1.0 |
| COMPLIANT_EXIT2PLUS | 21 | 1.0 | 0.905 |
| INF_OUTER_MISUSE | 21 | 0.913 | 1.0 |
| INF_DIRECT_CUTOFF | 0 | — | — |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | INF_DIRECT_CUTOFF | UNDETERMINED | MISSED |
|---|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 0 | 0 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 19 | 2 | 0 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 21 | 0 | 0 | 0 |
| INF_DIRECT_CUTOFF | 0 | 0 | 0 | 0 | 0 | 0 |

## B (perceived tracks)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 0.955 | 1.0 |
| COMPLIANT_EXIT2PLUS | 21 | 1.0 | 0.857 |
| INF_OUTER_MISUSE | 21 | 0.952 | 0.952 |
| INF_DIRECT_CUTOFF | 0 | 0.0 | — |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | INF_DIRECT_CUTOFF | UNDETERMINED | MISSED |
|---|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 0 | 0 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 1 | 18 | 1 | 1 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 20 | 0 | 0 | 1 |
| INF_DIRECT_CUTOFF | 0 | 0 | 0 | 0 | 0 | 0 |

Tracking: 75 tracks; 62 vehicles followed by a track; 3 split over 2+ tracks; 1 ghost tracks (0 flagged as a violation).
