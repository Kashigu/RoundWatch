# Benchmark 1, Phase 1 results: lane rules on the lane map

2026-12-05, branch `Pedro`. The per-run reports are the `s101__…__lane_map` and `s102__…__lane_map` files in this folder.

## Summary

- **The lane rules are right whenever the car's path is right.** On the simulator's true positions (setup A) they classify every vehicle correctly and count every exit right, on all three maps and both seeds: 189 vehicles on s101 and 171 on **s102, a seed the thresholds were not tuned on**.
- **No false accusations anywhere.** No compliant driver was flagged for a violation in any run, with true positions or with the camera system's tracks.
- **With the full camera system (setup B) the accuracy is 0.81 to 0.98.** Every loss comes from detection and tracking, not from the rules.
  - Town03 is the weak map (0.81 on both seeds), because tracks split when a car passes from one camera to the other or behind the central island.
- **Next step:** fix cross-camera tracking on Town03. The rules don't need more work for now.

## What was measured

| | |
|---|---|
| Question | Is each vehicle's use of the roundabout lanes classified correctly (Art. 14.º-A)? |
| Classes | 3: `COMPLIANT_EXIT1`, `COMPLIANT_EXIT2PLUS`, `INF_OUTER_MISUSE` (direct cutoffs are out of scope, see the notes) |
| Rule engine | `roundwatch/compliance/lane_rules.py` on the lane map built from the SUMO network (`--engine lane_map`) |
| Setup A | rules on the simulator's true vehicle positions: is the rule itself right? |
| Setup B | rules on the deployed system's tracks: YOLO11s (imgsz 1280) + BoT-SORT per camera + cross-camera fusion |
| Ground truth | the *realized* label: what each car actually did, read from the SUMO lanes logged during the recording |
| Maps | `town03` (CARLA Town03: irregular ring, 3 exits plus an entry-only road), `roundabout_2lane` (generated circle), `roundabout_oval` (generated ellipse, off-origin, narrower lanes, uneven legs) |
| Scenarios | **s101**: 63 cars, 21 per class (the thresholds were chosen looking at it). **s102**: 57 cars, 19 per class, **held out** |
| Conditions | ClearNoon, 20 FPS, two 1920×1080 pole cameras (south, north) |

## Results

### Accuracy (all vehicles; a missed or unjudged vehicle counts as wrong)

| Map | A, s101 | A, s102 | B, s101 | B, s102 |
|---|---|---|---|---|
| Town03 | 1.000 | **1.000** | 0.810 | **0.807** |
| roundabout_2lane | 1.000 | **1.000** | 0.952 | **0.982** |
| roundabout_oval | 1.000 | **1.000** | 0.905 | **0.930** |

In setup A every other metric is 1.000 as well (coverage, violation precision and recall, exit count) on every map and seed, with 0 false accusations.

### Setup B in detail

| Map | Seed | Coverage | Accuracy | Accuracy when judged | Violation precision | Violation recall | False accusations | Exit count correct |
|---|---|---|---|---|---|---|---|---|
| Town03 | s101 | 0.921 | 0.810 | 0.879 | 1.000 | 0.727 | 0 | 0.879 |
| Town03 | s102 | 0.877 | 0.807 | 0.920 | 1.000 | 0.684 | 0 | 0.920 |
| roundabout_2lane | s101 | 0.952 | 0.952 | 1.000 | 1.000 | 1.000 | 0 | 1.000 |
| roundabout_2lane | s102 | 0.982 | 0.982 | 1.000 | 1.000 | 0.947 | 0 | 1.000 |
| roundabout_oval | s101 | 0.921 | 0.905 | 0.983 | 1.000 | 0.952 | 0 | 0.983 |
| roundabout_oval | s102 | 0.930 | 0.930 | 1.000 | 1.000 | 0.947 | 0 | 1.000 |

*Coverage*: share of vehicles that got a verdict. A car whose entry or exit was never seen is "not judged" instead of guessed.

### Tracking behind setup B

| Map | Seed | Vehicles | Never tracked | Split over 2+ tracks | Tracks | Ghost tracks (none flagged) |
|---|---|---|---|---|---|---|
| Town03 | s101 | 63 | 1 | 6 | 71 | 1 |
| Town03 | s102 | 57 | 3 | 6 | 62 | 2 |
| roundabout_2lane | s101 | 63 | 0 | 3 | 86 | 11 |
| roundabout_2lane | s102 | 57 | 0 | 4 | 78 | 8 |
| roundabout_oval | s101 | 63 | 1 | 3 | 75 | 1 |
| roundabout_oval | s102 | 57 | 0 | 0 | 66 | 1 |

### Where setup B loses vehicles (s102)

| Map | Not judged | Never tracked | Wrong class |
|---|---|---|---|
| Town03 | 4 | 3 | 4: three misusers seen as 1st-exit cars, one 2nd-exit car seen as 1st exit |
| roundabout_2lane | 1 | 0 | 0 |
| roundabout_oval | 4 | 0 | 0 |

The wrong classes on Town03 all come from wrong exit counts. A track that splits loses part of the trip, so the part judged appears to leave at an earlier exit. Every flagged violation was a real one.

## Compared with the old engine

The radius-threshold engine (`RoundaboutGeometry`, `--engine radius`) scored, on s101 with true positions and 4 classes: Town03 **0.413**, roundabout_oval 0.968, roundabout_2lane 1.000. Those numbers are not directly comparable with the 3-class scores above. The large gap on Town03 is the reason the lane map was built: a fixed circle doesn't fit Town03's ring, and the old engine counted 4 exits where Town03 has 3.

## Notes and limits

- **Direct cutoffs are out of scope (3 classes).** Physically, a late lane change and a cutoff look the same: SUMO labels the move compliant on the generated maps and a cutoff on Town03. On Town03 many cars meant as compliant 2nd+ exits are realized as cutoffs: 19 of 20 in s101 and 17 of 19 in s102. They are scored as `COMPLIANT_EXIT2PLUS` here. The 4-class labels are kept in every report (`true_4class`, `pred_4class`).
- **Thresholds were tuned on s101.** The s102 numbers are the independent ones. They match s101, so the rules have not been overfitted to s101.
- **One run per map and seed, clear weather only.** Other weather and lighting conditions are not measured yet.
- **Simulation only.** True positions and labels come from CARLA and SUMO.
- **Lane map check.** At the recorded true positions, `LaneMap.locate` agrees with the lane SUMO reported for 98.3% (2lane), 98.9% (oval) and 99.8% (Town03) of ring positions. The rest happen during lane changes: SUMO reports the lane of the front bumper, while the recording gives the car's centre.

## Next steps

1. **Cross-camera tracking on Town03:** keep one ID through the camera hand-over and the central-island occlusion. This limits Town03 recall (0.68–0.73) and exit counting.
2. Measure other weather conditions with the same seeds. The scenarios can be re-recorded with `--weather`.
3. Phase 3 route model, to replace the MLP and the remaining `RoundaboutGeometry` code.

## Reproduce

```powershell
python -m roundwatch.bench.lane_compliance.scenario --name s102 --seed 102
python -m roundwatch.bench.lane_compliance.record --scenario s102 --map town03        # needs a CARLA server
python -m roundwatch.bench.lane_compliance.evaluate --recording work/eval/s102__town03__ClearNoon --setups A B
python -m roundwatch.visualization.lane_map_view                                        # lane map check images
```
