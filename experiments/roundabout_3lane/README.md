# Experiment: 3-lane roundabout

A standalone test of how RoundWatch's lane map, lane rules and perception stack handle a 3-lane
ring. Nothing in `roundwatch/`, `tools/`, `assets/` or CARLA is changed. Outputs go to
`work/experiments/roundabout_3lane/`.

| File | What it does |
|---|---|
| `build_3lane.py` | SUMO network + OpenDRIVE + labelled demand (`s<seed>.rou.xml`, `.sumocfg`, `.plan.json`) |
| `rules_3lane.py` | `LaneRuleEngine3` (the current engine + `INF_MIDDLE_MISUSE`) and the SUMO ground-truth labeller |
| `steering.py` | TraCI lane steering and SUMO options, shared by the SUMO-only run and the CARLA recording |
| `run_benchmark.py` | SUMO only: benchmark 1 setup A + a position-noise sweep, seeds 101 and 102 |
| `scenery_3lane.py` | CARLA scenery for an N-lane ring (copy of `roundwatch/simulation/scenery.py`'s layout) |
| `spec_3lane.py` | The map as a `MapSpec` (camera poses included), registered in memory only |
| `record_3lane.py` | CARLA + SUMO recording with roundwatch's `record_dataset`, patched in memory |
| `run_setup_b.py` | Setups A and B on a recording (YOLO11s + BoT-SORT + fusion), verdict video |
| `make_video.py` | Side-by-side video with each car boxed, coloured by label, current lane (and verdict) |

```powershell
python experiments/roundabout_3lane/build_3lane.py                         # network + seed 101 demand
python experiments/roundabout_3lane/build_3lane.py --seed 102 --demand-only
python experiments/roundabout_3lane/run_benchmark.py                       # SUMO only -> results.md
python experiments/roundabout_3lane/record_3lane.py                        # ~25 min, starts CARLA if needed
python experiments/roundabout_3lane/run_setup_b.py work/experiments/roundabout_3lane/rec_s101_ClearNoon   # ~20 min
```

## Map

Circle at (0, 0): island < 20 m, inner 20–24, middle 24–28, outer 28–32 m. Legs E and W have 3-lane
entries (lane k feeds ring lane k). Legs N and S have 2-lane entries: the right lane feeds the outer
ring lane, the left lane the middle or inner lane. Exits are 1 lane, from the outer ring lane only.
Lane connections are explicit (`.con.xml`). The cameras are at the usual height, pitch and FOV
(12.0 m, −29°, 90°) on the N and S splitter islands, 40 m from the centre.

## Lane rules tested

- exit 1: outer lane.
- exit 2: middle lane, outer after passing exit 1.
- exit 3+: inner lane, then middle after passing exit n−2, then outer after passing exit n−1.

Classes: `COMPLIANT_EXIT1`, `COMPLIANT_EXIT2PLUS`, `INF_OUTER_MISUSE` (outer lane for most of the way
to exit n−1, the current rule) and `INF_MIDDLE_MISUSE` (exit 3+, less than 8 m in the inner lane
before passing exit n−2). The middle rule asks for "reached the inner lane" rather than a share of
the stretch. A car from a 2-lane entry arrives in the middle lane and needs about 20 m to reach the
inner lane, which is more than half of the stretch to exit 1. Judged by a 50% share, 9–11 legal cars
per run were flagged.

## Traffic

102 cars per seed: 30 exit 1, 32 compliant exit 2/3, 20 outer misuse (exit 2/3), 20 middle misuse
(exit 3). TraCI steers the ring lanes to each car's plan. Two SUMO settings matter:

- SUMO changes lanes inside junctions, which take up most of this ring, and its cooperative model
  moved ring cars inwards. Only strategic changes and TraCI requests are allowed (`steering.py`).
- CARLA's bridge starts SUMO with the sublane model (`--lateral-resolution 0.25`). The sublane
  model itself handles this map: with SUMO driving on its own, all 102 cars reach their exits.
  The gridlock comes from the TraCI lane steering combined with the sublane model: only 7 of 102
  cars reach their exits, with SUMO's default lane-change mode or the restricted one. The cause is
  not confirmed (probably `changeLane` requests, which are made for the standard lane model). The
  recording therefore uses the standard model with `--lanechange.duration 2.5` (smooth, no
  one-frame jumps), and the SUMO-only run uses the same options. The recording's steering count
  matches the SUMO-only run exactly, so both runs had the same traffic.

## Results

SUMO only (`results.md`), true positions:

| | seed 101 | seed 102 |
|---|---|---|
| `locate` agrees with SUMO's ring lane | 100% | 100% |
| Current `LaneRuleEngine` (unchanged) | 78.4% (all 20 middle misuses → compliant) | 80.4% |
| `LaneRuleEngine3` | 98.0%, 2 false accusations | 100% |

CARLA recording `rec_s101_ClearNoon` (486 s, 102 cars), `setup_b.md`:

| | Setup A (true positions) | Setup B (YOLO11s + BoT-SORT + fusion) |
|---|---|---|
| Current engine | 78.4% | 73.5% |
| `LaneRuleEngine3` | 98.0%, recall 100%, 2 false accusations | **93.1%**, violation recall 97.5%, precision 95.1%, 2 false accusations |

In setup B, 101 of 102 cars were tracked, 1 car was split over two tracks, there were no ghost
tracks, and the exit number was right for 99%. All 20 middle-lane misuses were caught from camera
tracks. Setup B's losses compared with A: 3 cars left unjudged (track too short or not seen
entering or leaving), 1 missed and 1 judged with the wrong exit. The 2 false accusations are the same
2 exit-2 cars in both setups. Each drove briefly in the middle lane, then mostly in the outer lane
before exit 1. The ground truth counts "used the middle lane at all" as compliant, while the rule
needs the middle lane for half the stretch. Which one is right is a rule question, not a perception
error.

Videos: `rec_s101_ClearNoon/video_gt.mp4` (labels and current lane) and `video_verdicts.mp4` (adds
the `LaneRuleEngine3` setup B verdict, `label lane > verdict`).

## Frame rate (`fps_sweep.py`)

The same recording at 20, 10, 5 and 2 FPS, made by keeping every k-th frame. BoT-SORT's
`track_buffer` is scaled to stay 2 s. Full table: `rec_s101_ClearNoon/fps_sweep/fps_sweep.md`.

| `LaneRuleEngine3`, setup B | 20 FPS | 10 FPS | 5 FPS | 2 FPS |
|---|---|---|---|---|
| accuracy | 93.1% | 90.2% | 83.3% | 1.0% |
| violation recall / precision | 97.5% / 95.1% | 92.5% / 92.5% | 82.5% / 91.7% | 0 / 0 |
| vehicles never tracked / not judged | 1 / 3 | 2 / 4 | 2 / 9 | 61 / 31 |
| perception time | ~13 min* | 6.7 min | 3.5 min | 1.4 min |

\* 18.7 min measured, but CARLA was still running for part of it. At the 82 ms/frame of the other
runs it would take about 13 min.

The rule engine itself does not depend on the frame rate: setup A is 98.0% at every rate. The loss
comes from tracking. At lower rates cars move further between frames, so BoT-SORT's
overlap-based matching breaks more tracks: 185/170 track ids per camera at 20 FPS, 229/206 at
5 FPS. Shorter or broken tracks are judged less often or wrongly. At 2 FPS (about 4 m between
frames) most cars never get a confirmed track at all.

The same sweep on the s101 recordings of the registered maps (`fps_sweep_maps.py`, scored exactly
like `evaluate.py`: lane-map engine, 3 classes; full table in
`work/experiments/roundabout_3lane/fps_sweep_maps.md`). The recomputed 20 FPS numbers match the
published benchmark-1 reports exactly.

| Setup B accuracy (violation recall, false accusations) | 20 FPS | 10 FPS | 5 FPS | 2 FPS |
|---|---|---|---|---|
| roundabout_2lane (63 cars) | 95.2% (100%, 0) | 90.5% (95.2%, 0) | 87.3% (90.5%, 0) | 0% |
| roundabout_oval (63 cars) | 90.5% (95.2%, 0) | 88.9% (100%, 0) | 87.3% (95.2%, 1) | 0% |
| town03 (63 cars) | 81.0% (72.7%, 0) | 81.0% (81.8%, 2) | 31.7% (4.5%, 4) | 0% |
| roundabout_3lane (102 cars) | 93.1% (97.5%, 2) | 90.2% (92.5%, 3) | 83.3% (82.5%, 3) | 1% |

Caveats: the lane changes are scripted (TraCI), so they are cleaner than real driving. One seed was
recorded, in clear weather. The `realized_label` in `roundwatch/bench/lane_compliance/labels.py` has
no minimum-duration filter. On this map that let one-step lane blips flip labels, so it is worth
checking on the 2-lane maps before integrating.
