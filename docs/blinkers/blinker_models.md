# Which CARLA vehicle models show blinkers

CARLA 0.9.15, roundabout_2lane, both blinkers switched on with `set_light_state`, car parked on the ring 13 m from the
south camera pole (11.5 m high, pitch −28°, 1920×1080), 100 frames at 20 FPS. Seen from the side and rear.

- **Image**: left = a frame where the lamp should be lit, right = a dark frame (label: frame number, `a` = amber pixels in the car's box).
- **Lit / dark px**: most and fewest amber pixels over the 100 frames. A blinker shows as a big gap that repeats every second.
- **Period**: time between flashes, only meaningful when the pattern is regular (CARLA's blinker is 1.0 s, about 7 frames lit, 13 dark).
- **Pattern**: first 40 frames (2 s), `#` = lit.

| Model | Image | Blinkers visible | Lit / dark px | Period | Pattern (2 s) | Notes |
|---|---|---|---|---|---|---|
| `ford.crown` | ![vehicle.ford.crown](table_img/vehicle.ford.crown.png) | ✅ Yes | 90 / 13 | 1.00 s | `##...........#########.............#####` | Largest lamp; front and rear corners. |
| `mercedes.sprinter` | ![vehicle.mercedes.sprinter](table_img/vehicle.mercedes.sprinter.png) | ✅ Yes | 42 / 14 | 1.00 s | `#####............##########..........###` | Van. Front corner and side lamps. |
| `nissan.patrol_2021` | ![vehicle.nissan.patrol_2021](table_img/vehicle.nissan.patrol_2021.png) | ✅ Yes | 35 / 0 | 1.00 s | `..######.............#######............` |  |
| `lincoln.mkz_2020` | ![vehicle.lincoln.mkz_2020](table_img/vehicle.lincoln.mkz_2020.png) | ✅ Yes | 26 / 0 | 1.00 s | `.....#######..............######........` |  |
| `chevrolet.impala` | ![vehicle.chevrolet.impala](table_img/vehicle.chevrolet.impala.png) | ✅ Yes | 26 / 0 | 1.00 s | `..#####................####.............` | Small lamp at the rear corner. |
| `mercedes.coupe_2020` | ![vehicle.mercedes.coupe_2020](table_img/vehicle.mercedes.coupe_2020.png) | ✅ Yes | 23 / 0 | 1.01 s | `.........######...............#####.....` | Blinks at the rear; the front-view survey showed nothing there (may be rear-only). |
| `audi.etron` | ![vehicle.audi.etron](table_img/vehicle.audi.etron.png) | ✅ Yes | 21 / 0 | 1.00 s | `.......######..............#####........` | Blinks at the rear; the front-view survey showed nothing there (may be rear-only). |
| `dodge.charger_police_2020` | ![vehicle.dodge.charger_police_2020](table_img/vehicle.dodge.charger_police_2020.png) | ⚠️ Weak | 15 / 0 | 1.00 s | `.............####................####...` | Small lamp; police livery. |
| `audi.tt` | ![vehicle.audi.tt](table_img/vehicle.audi.tt.png) | ⚠️ Weak | 9 / 0 | 1.00 s | `.#####................####..............` | Faint, a few pixels. |
| `dodge.charger_2020` | ![vehicle.dodge.charger_2020](table_img/vehicle.dodge.charger_2020.png) | ⚠️ Weak | 6 / 0 | 1.00 s | `..........###..................###......` | Small lamp: ~6 px even at 13 m. |
| `carlamotors.carlacola` | ![vehicle.carlamotors.carlacola](table_img/vehicle.carlamotors.carlacola.png) | ❌ No | 27231 / 27082 | – | `########################################` | Constant: orange paint. |
| `carlamotors.firetruck` | ![vehicle.carlamotors.firetruck](table_img/vehicle.carlamotors.firetruck.png) | ❌ No | 3254 / 3182 | – | `########################################` | Constant: yellow livery. |
| `mitsubishi.fusorosa` | ![vehicle.mitsubishi.fusorosa](table_img/vehicle.mitsubishi.fusorosa.png) | ❌ No | 634 / 520 | – | `########################################` | Bus; constant amber from livery. |
| `ford.ambulance` | ![vehicle.ford.ambulance](table_img/vehicle.ford.ambulance.png) | ❌ No | 511 / 470 | – | `########################################` | Constant amber from livery and roof lights. |
| `volkswagen.t2` | ![vehicle.volkswagen.t2](table_img/vehicle.volkswagen.t2.png) | ❌ No | 48 / 41 | – | `########################################` | Amber lenses are always amber (static), they don't flash. |
| `dodge.charger_police` | ![vehicle.dodge.charger_police](table_img/vehicle.dodge.charger_police.png) | ❌ No | 40 / 29 | – | `########################################` | Constant amber dot (static lens). |
| `toyota.prius` | ![vehicle.toyota.prius](table_img/vehicle.toyota.prius.png) | ❌ No | 24 / 20 | – | `########################################` |  |
| `tesla.model3` | ![vehicle.tesla.model3](table_img/vehicle.tesla.model3.png) | ❌ No | 16 / 5 | – | `#######################....#..##.#.#####` | Counts drift 5–15 with no lamp visible. |
| `mini.cooper_s_2021` | ![vehicle.mini.cooper_s_2021](table_img/vehicle.mini.cooper_s_2021.png) | ❌ No | 12 / 3 | – | `...#....#..#....#.##....#..#....#..#....` | Noise only (3–12 px, no rhythm). |
| `audi.a2` | ![vehicle.audi.a2](table_img/vehicle.audi.a2.png) | ❌ No | 12 / 7 | – | `########################################` |  |
| `ford.mustang` | ![vehicle.ford.mustang](table_img/vehicle.ford.mustang.png) | ❌ No | 12 / 4 | – | `..#####.########################.#######` | Irregular flicker, no 1 s rhythm. |
| `nissan.patrol` | ![vehicle.nissan.patrol](table_img/vehicle.nissan.patrol.png) | ❌ No | 9 / 6 | – | `########################################` |  |
| `seat.leon` | ![vehicle.seat.leon](table_img/vehicle.seat.leon.png) | ❌ No | 5 / 3 | – | `########################################` |  |
| `mini.cooper_s` | ![vehicle.mini.cooper_s](table_img/vehicle.mini.cooper_s.png) | ❌ No | 4 / 0 | – | `#.#........................#....#.......` |  |
| `nissan.micra` | ![vehicle.nissan.micra](table_img/vehicle.nissan.micra.png) | ❌ No | 4 / 1 | – | `##.#.###...#..##..#...#...##.##...#..##.` |  |
| `lincoln.mkz_2017` | ![vehicle.lincoln.mkz_2017](table_img/vehicle.lincoln.mkz_2017.png) | ❌ No | 3 / 0 | – | `.........#..............................` |  |
| `jeep.wrangler_rubicon` | ![vehicle.jeep.wrangler_rubicon](table_img/vehicle.jeep.wrangler_rubicon.png) | ❌ No | 1 / 0 | – | `........................................` |  |
| `volkswagen.t2_2021` | ![vehicle.volkswagen.t2_2021](table_img/vehicle.volkswagen.t2_2021.png) | ❌ No | 0 / 0 | – | `........................................` |  |
| `tesla.cybertruck` | ![vehicle.tesla.cybertruck](table_img/vehicle.tesla.cybertruck.png) | ❌ No | 0 / 0 | – | `........................................` |  |
| `micro.microlino` | ![vehicle.micro.microlino](table_img/vehicle.micro.microlino.png) | ❌ No | 0 / 0 | – | `........................................` |  |
| `mercedes.coupe` | – | ❌ No | – | – | – | **Default model of the s101 scenarios.** Not spawnable at the test spot; the trial recording `probe_s101_2lane/inspect/` shows no lamp. |
| `bmw.grandtourer` | – | ? Untested | – | – | – | Not tested: failed to spawn at the test spot. |
| `citroen.c3` | – | ? Untested | – | – | – | Not tested: failed to spawn at the test spot. |

## Notes

- Usable for the dataset: the ✅ models. ⚠️ models do blink but the lamp is only a few pixels, even close up.
- coupe_2020 and etron may blink only at the rear: then the same car would look signalled from behind and unsignalled from the front.
  The earlier front-view survey (`bp_grid.png`, `blueprints/`) missed them, and its "lit" frames were often taken while textures were
  still loading (blurry), so trust this table over that survey.
- Constant amber (paint, liveries, static lenses) gives high pixel counts but no on/off: the CNN has to learn the flash, not the colour.
- Distance: see `timing/<model>_{13,26,42}m_strip.png` for ford.crown, lincoln.mkz_2020, dodge.charger_2020, nissan.patrol_2021;
  around 42 m the lamp is lost in noise.
- Reproduce: `python tools/blinkers/blink_timing.py <bp,bp,...> 13` with CARLA running and roundabout_2lane loaded.
