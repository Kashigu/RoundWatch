# Benchmark 1 — s102__roundabout_oval__ClearNoon

Scenario `s102` on `roundabout_oval`, weather `ClearNoon`. Perception: `yolo11s_1280x720_auto`. Rule engine: `lane_map`. Classes scored: 3 (direct cutoffs out of scope: a true cutoff counts as the compliant label for its exit).

Vehicles scored: **57** (realized labels from the recorded SUMO lanes; 0 excluded because their trip did not finish in the recording). Recorded labels match the SUMO dry run for 100% of vehicles.

## Summary

| Setup | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | False accusations | Exit count correct |
|---|---|---|---|---|---|---|---|
| A (true positions) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 (0 ghost) | 1.000 |
| B (perceived tracks) | 0.930 | 0.930 | 1.000 | 1.000 | 0.947 | 0 (0 ghost) | 1.000 |

## A (true positions)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 19 | 1.0 | 1.0 |
| COMPLIANT_EXIT2PLUS | 19 | 1.0 | 1.0 |
| INF_OUTER_MISUSE | 19 | 1.0 | 1.0 |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | UNDETERMINED | MISSED |
|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 19 | 0 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 19 | 0 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 19 | 0 | 0 |

## B (perceived tracks)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 19 | 1.0 | 0.895 |
| COMPLIANT_EXIT2PLUS | 19 | 1.0 | 0.947 |
| INF_OUTER_MISUSE | 19 | 1.0 | 0.947 |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | UNDETERMINED | MISSED |
|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 17 | 0 | 0 | 2 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 18 | 0 | 1 | 0 |
| INF_OUTER_MISUSE | 0 | 0 | 18 | 1 | 0 |

Tracking: 66 tracks; 57 vehicles followed by a track; 0 split over 2+ tracks; 1 ghost tracks (0 flagged as a violation).
