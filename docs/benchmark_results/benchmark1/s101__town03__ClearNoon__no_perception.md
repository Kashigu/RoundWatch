# Benchmark 1 — s101__town03__ClearNoon

Scenario `s101` on `town03`, weather `ClearNoon`. Perception: `—`.

Vehicles scored: **63** (realized labels from the recorded SUMO lanes; 0 excluded because their trip did not finish in the recording). Recorded labels match the SUMO dry run for 94% of vehicles.

## Summary

| Setup | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | False accusations | Exit count correct |
|---|---|---|---|---|---|---|---|
| A (true positions) | 1.000 | 0.635 | 0.635 | 0.652 | 0.556 | 8 (0 ghost) | 0.397 |

## A (true positions)

| Class | Support | Precision | Recall |
|---|---|---|---|
| COMPLIANT_EXIT1 | 21 | 1.0 | 0.619 |
| COMPLIANT_EXIT2PLUS | 15 | 0.556 | 1.0 |
| INF_OUTER_MISUSE | 22 | 0.522 | 0.545 |
| INF_DIRECT_CUTOFF | 5 | — | 0.0 |

Confusion (rows: true, columns: predicted)

| true \ pred | COMPLIANT_EXIT1 | COMPLIANT_EXIT2PLUS | INF_OUTER_MISUSE | INF_DIRECT_CUTOFF | UNDETERMINED | MISSED |
|---|---|---|---|---|---|---|
| COMPLIANT_EXIT1 | 13 | 0 | 8 | 0 | 0 | 0 |
| COMPLIANT_EXIT2PLUS | 0 | 15 | 0 | 0 | 0 | 0 |
| INF_OUTER_MISUSE | 0 | 10 | 12 | 0 | 0 | 0 |
| INF_DIRECT_CUTOFF | 0 | 2 | 3 | 0 | 0 | 0 |
