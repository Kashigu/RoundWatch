"""Record the 3-lane experiment in CARLA + SUMO with roundwatch's own dataset recorder.

Runs roundwatch/simulation/record_dataset.py in this process with four in-memory changes (no
file in roundwatch/ or CARLA is edited):
    1. ``roundabout_3lane`` is added to the map registry (spec_3lane.register)
    2. its scenery is the 3-lane variant (scenery_3lane.py) instead of ``dress_world``
    3. the bridge's SUMO options are replaced by steering.SUMO_ARGS (no sublane model)
    4. after every SUMO step, TraCI steers ring lanes to the lane plan (steering.LaneSteering)
Starts CARLA with tools\\start_carla.bat if it is not running. Then writes a video (make_video.py).

Output: work/experiments/roundabout_3lane/rec_s<seed>_<weather>/  (frames, gt.jsonl, meta.json,
plan.json, recording.json, video_gt.mp4)

Usage:
    python experiments/roundabout_3lane/record_3lane.py                    # seed 101, whole demand
    python experiments/roundabout_3lane/record_3lane.py --seconds 60 --sumo-warmup 30   # short clip
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_3lane import OUT_DIR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--seconds", type=float, default=None, help="default: the whole demand (the sumocfg's end)")
    ap.add_argument("--sumo-warmup", type=float, default=0.0)
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-start-carla", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = OUT_DIR / f"s{args.seed}.sumocfg"
    plan_json = OUT_DIR / f"s{args.seed}.plan.json"
    out = args.out or OUT_DIR / f"rec_s{args.seed}_{args.weather}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty")
    if args.seconds is None:
        import re
        end = float(re.search(r'<end value="([\d.]+)"', cfg.read_text(encoding="utf-8")).group(1))
        args.seconds = end - args.sumo_warmup - 3.0  # recorder adds 3 s of skipped warm-up

    from roundwatch.bench.lane_compliance.record import ensure_carla
    ensure_carla(start=not args.no_start_carla)

    import roundwatch.simulation.record_dataset as rd  # sets up CARLA / SUMO paths, chdir to the repo
    from spec_3lane import RING_EDGES, dress_world_3lane, register
    from steering import LaneSteering, bridge_args_to_experiment

    spec = register(args.seed)
    rd.dress_world = dress_world_3lane

    traci = rd.traci
    real_start = traci.start

    def start(cmd, *a, **kw):
        cmd = bridge_args_to_experiment(cmd)
        print("[record3] SUMO:", " ".join(cmd))
        return real_start(cmd, *a, **kw)

    traci.start = start

    steering = LaneSteering.from_file(plan_json, RING_EDGES)
    real_tick = rd.SumoSimulation.tick

    def tick(self):
        real_tick(self)
        steering.step(traci)

    rd.SumoSimulation.tick = tick

    sys.argv = ["record_dataset", "--map", spec.name, "--sumo-cfg", str(cfg), "--seconds", f"{args.seconds:.1f}",
                "--weather", args.weather, "--res", args.res, "--out", str(out),
                "--sumo-warmup", str(args.sumo_warmup)]
    print("[record3] " + " ".join(sys.argv))
    started = datetime.now()
    t0 = time.time()
    code = rd.main() or 0

    shutil.copy2(plan_json, out / "plan.json")
    (out / "recording.json").write_text(json.dumps({
        "map": spec.name, "seed": args.seed, "weather": args.weather, "seconds": args.seconds,
        "sumo_warmup": args.sumo_warmup, "sumo_cfg": str(cfg), "steering": dict(steering.stats),
        "started": started.isoformat(timespec="seconds"), "finished": datetime.now().isoformat(timespec="seconds"),
        "wall_s": round(time.time() - t0, 1),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[record3] done in {time.time() - t0:.0f} s -> {out} | steering {dict(steering.stats)}")

    if not args.no_video:
        from make_video import make_video
        make_video(out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
