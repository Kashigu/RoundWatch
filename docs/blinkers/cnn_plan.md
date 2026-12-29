# Blinker CNN: plan

Goal: tell whether a car signalled before changing lanes. A small CNN says, for one crop of a car, whether its
blinker lamp is lit. The 20-frame rule (`roundwatch/blinkers/rule.py`) then judges the lane change: any lit frame,
in either camera, means the car signalled. No lit frame is an infraction, but only if a camera saw the car large
enough for long enough; otherwise the answer is "can't tell".

The plan has three main steps:

1. Train on the crops we have now, cut with the simulator's exact boxes.
2. Test on crops cut with YOLO and BoT-SORT boxes, as in the real pipeline.
3. Rebuild the dataset with YOLO crops and train again.

## Where we are (21 Dec 2026)

| Done | Where |
|---|---|
| Blinkers in the recordings, cars that never blink (`uses_blinker`) | `roundwatch/simulation/`, `roundwatch/bench/lane_compliance/` |
| Recording the same traffic with and without blinkers | `roundwatch/blinkers/record_pair.py` |
| Dataset: lit/unlit crops, labels from comparing the two runs | `roundwatch/blinkers/dataset.py` |
| CNN, training, evaluation, 20-frame rule | `roundwatch/blinkers/model.py`, `train.py`, `evaluate.py`, `rule.py` |
| Default car models: the four with clearly visible lamps | Ford Crown, Chevrolet Impala, Lincoln MKZ 2020, Nissan Patrol 2021 |

First result: trained on `roundabout_2lane__ClearNoon__seed201`, checked on `roundabout_2lane__CloudyNoon__seed202`.

| | Result |
|---|---|
| Lit crops found | 539 / 575 (94 %) |
| Unlit crops called lit | 5 / 1034 (0.5 %) |
| 20-frame rule, cars that signalled | 10 / 14 right (the true lamp labels: 9 / 14) |
| 20-frame rule, cars that did not | 13 / 13 right |
| "Can't tell" | 3 of 30 |

These numbers are a little optimistic: the same recording chose the best epoch and the threshold. The CNN already
does as well as the true lamp labels; the misses are cars whose lamp the cameras never see (two Lincolns, two
Mercedes Coupes).

## Step 0: recordings

Record one recording at a time (they share one CARLA). Each takes about 20 minutes and 6 GB. Use a new seed for
every recording and never use one seed in two splits. Commands: see "Commands" below.

| Seed | Split | Weather | Map | Keep the full frames? |
|---|---|---|---|---|
| 203 | val | ClearSunset | roundabout_2lane | until step 3 |
| 204 | test | CloudyNoon | roundabout_2lane | **yes, until step 3** (step 2 needs them) |
| 205 | train | ClearSunset | roundabout_2lane | until step 3 |
| 206 | train | ClearNoon | roundabout_oval | until step 3 |

Step 3 needs the full frames of every recording it uses, so keep them for as long as the disk allows. When space
runs out, delete train recordings first and keep 203 and 204.

## Step 1: train on the crops we have now

```powershell
& $py -m roundwatch.blinkers.train
& $py -m roundwatch.blinkers.evaluate --split test
```

Trains on the train split, keeps the epoch that does best on the val split, and reports on the test split.

- Output: `models/blinker_cnn.pt` and `models/training_reports/blinker_cnn.json` (settings and history).
- Done when: the test recording (204) has been judged, both on single crops and with the 20-frame rule.

## Step 2: test on YOLO crops

To build: a step that runs YOLO and BoT-SORT (the same model and settings as `roundwatch/pipeline.py`) on a
recording, cuts the crops with their boxes and runs the CNN and the rule on them. Labels still come from the
simulator: each YOLO box is matched to the simulator's car it overlaps most, and the lamp state comes from
comparing the two runs inside that box.

It reports:

1. Lit crops found and false alarms, on YOLO crops next to exact crops: how much the crop shape costs.
2. The 20-frame rule on YOLO crops: right, wrong, "can't tell".
3. How often YOLO's box cuts off a lit lamp (lit in the exact crop, not in the YOLO crop).
4. The size limit in YOLO box area that matches 8000 visible pixels. The production rule needs this number,
   because YOLO's box is always larger than the car's visible pixels.
5. How many cars and frames YOLO misses or the tracker breaks: gaps in the 20 frames.

Done when: we know how much worse the CNN does on YOLO crops, and the size limit is set in box area.

## Step 3: rebuild with YOLO crops and train again

- `dataset add` gets a `--boxes` option (`exact`, `yolo` or `both`). It runs the YOLO pass and saves YOLO crops,
  with their twins and labels, next to the exact ones. Each crop records which kind it is.
- Re-add the recordings we still have with `--boxes both`, and use it for every new recording.
- Train on exact and YOLO crops together. Test on YOLO crops only, because that is what the CNN sees in practice.
- Recordings already deleted keep their exact crops only.
- Compare with step 2 on the same test recording.
- After this step a recording can be deleted as soon as it is added.

## Step 4: more variety

Once step 3 works, add recordings that change one thing at a time, and check the crops of each before training on
it (`dataset add` warns when the labels look unreliable).

| Change | Try |
|---|---|
| Weather | WetNoon, SoftRainNoon, Dusk, Fog, ClearNight, HardRainNoon |
| Map | roundabout_oval, town03 (few lane changes, but the only map with left blinkers from SUMO) |
| Cars | `--models blinker_all` adds the e-tron, Coupe 2020 and Sprinter, whose lamps show less often |

Every weather that goes into training also needs val and test recordings. Rain, fog and night are untested: raindrops
differ between the two runs and may look like lamps, and the night scenes on this map are very dark.

## Step 5: train on the remote machine

- One command, the same as here: `python -m roundwatch.blinkers.train --epochs 60 --batch 128 --workers 8`.
- To copy: the repository and `data/blinkers/dataset/` (about 150 MB per recording). The full recordings are not
  needed.
- Packages: torch, opencv-python, numpy. CARLA and SUMO are not needed for training.
- To write: a short setup guide and a requirements list for the training machine.

## Step 6: the real pipeline

Without the simulator, each frame:

1. YOLO and BoT-SORT find the cars and keep their IDs; `DynamicMultiCameraTracker` joins both cameras.
2. The CNN judges the crop of each tracked car.
3. Each car keeps a short history per camera: box area and lit / not lit.
4. A lane change is found on the lane map (`LaneMap.locate` on the car's road position).
5. The rule judges the frames before it.

To decide:

- **Window length.** Lane changes found on the lane map come a little early or late, so the 20 frames shift. Measure
  the delay against SUMO and try 30 frames.
- **Size limit.** In YOLO box area, from step 2.
- **Gaps.** Frames where YOLO misses the car or the tracker switches its ID; they lead to more "can't tell".

To measure it, an end-to-end test runs the whole pipeline on a test recording and compares each answer with what the
car really did (known only in the simulator). This is the number to trust.

## Open questions

- **Lincoln MKZ.** Two of the four misses on CloudyNoon were Lincolns, which are in the default set. Check whether
  their lamps hide at some angles; drop the model if they do.
- **Left blinkers.** On our roundabouts SUMO only signals right. Training mirrors the crops at random, which turns
  right blinkers into left ones; nothing has been tested on a real left blinker yet.
- **Real footage.** A CNN trained only on CARLA images may not work on real cameras without real examples.
- **Faint lamps.** Lamps of 5-9 pixels are found 84 % of the time; the cameras' resolution and position set the limit.

## Commands

Once per terminal, from the repository:

```powershell
cd <the repository folder>
$py = "<the Python 3.10 interpreter, PYTHON_EXE in .env>"

function Add-Blinkers($Seed, $Split, $Weather = "ClearNoon", $Map = "roundabout_2lane", $Models = "blinker") {
    & $py -m roundwatch.blinkers.record_pair --seed $Seed --weather $Weather --map $Map --models $Models
    if ($LASTEXITCODE -ne 0) { Write-Host "Recording $Seed FAILED, not added" -ForegroundColor Red; return }
    & $py -m roundwatch.blinkers.dataset add "data/blinkers/recordings/${Map}__${Weather}__seed${Seed}" --split $Split
}
```

Start CARLA (`.\tools\start_carla.bat`), wait until it shows a city, then for example:

```powershell
Add-Blinkers 203 val  ClearSunset
Add-Blinkers 204 test CloudyNoon
Add-Blinkers 205 train ClearSunset
Add-Blinkers 206 train ClearNoon roundabout_oval
& $py -m roundwatch.blinkers.dataset list
```
