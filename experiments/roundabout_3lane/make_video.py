"""Side-by-side video of a 3-lane recording (south | north), every car boxed and coloured by its label.

Box colour = the car's label in plan.json; the tag shows its ring lane right now (O / M / I where
the lane map puts its true position, '-' off the ring: most of this ring is junction area, where
SUMO reports internal edges, not ring lanes) and, if ``verdicts`` is given (sumo id -> predicted label, e.g.
from setup B), what RoundWatch decided.

    green  COMPLIANT_EXIT1   blue  COMPLIANT_EXIT2PLUS   red  INF_OUTER_MISUSE   orange  INF_MIDDLE_MISUSE

Usage:
    python experiments/roundabout_3lane/make_video.py work/experiments/roundabout_3lane/rec_s101_ClearNoon
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2

COLOURS = {  # BGR
    "COMPLIANT_EXIT1": (80, 200, 60),
    "COMPLIANT_EXIT2PLUS": (230, 150, 30),
    "INF_OUTER_MISUSE": (40, 40, 230),
    "INF_MIDDLE_MISUSE": (20, 140, 255),
}
SHORT = {"COMPLIANT_EXIT1": "C1", "COMPLIANT_EXIT2PLUS": "C2+", "INF_OUTER_MISUSE": "OUTER", "INF_MIDDLE_MISUSE": "MIDDLE"}


def make_video(recording: Path, out: Optional[Path] = None, pane_w: int = 960,
               verdicts: Optional[Dict[str, str]] = None, max_frames: Optional[int] = None) -> Path:
    recording = Path(recording)
    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    plan = json.loads((recording / "plan.json").read_text(encoding="utf-8"))
    cams = [c for c in ("south", "north") if c in meta["cameras"]]
    W, H = meta["width"], meta["height"]
    s = pane_w / W
    pane_h = int(round(H * s))
    out = out or recording / ("video_verdicts.mp4" if verdicts else "video_gt.mp4")
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), meta["fps"], (pane_w * len(cams), pane_h))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from spec_3lane import register
    from roundwatch.compliance.lane_map import load_lane_map

    lane_map = load_lane_map(register(json.loads((recording / "recording.json").read_text(encoding="utf-8"))["seed"]).name)
    n = 0
    with (recording / "gt.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            frame = json.loads(line)
            panes = []
            for cam in cams:
                img = cv2.imread(str(recording / cam / f"{frame['frame']:06d}.jpg"))
                img = cv2.resize(img, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
                for v in frame["vehicles"]:
                    box = (v.get(cam) or {}).get("vis_box")
                    if not box:
                        continue
                    label = plan.get(v["sumo_id"], {}).get("label", "")
                    colour = COLOURS.get(label, (200, 200, 200))
                    x1, y1, x2, y2 = (int(round(c * s)) for c in box)
                    cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
                    pos = lane_map.locate(v["x"], v["y"])
                    lane = "IMO"[pos.lane_from_inside] if pos.zone == "ring" else "-"
                    tag = f"{SHORT.get(label, '?')} {lane}"
                    if verdicts and v["sumo_id"] in verdicts:
                        tag += f" > {SHORT.get(verdicts[v['sumo_id']], verdicts[v['sumo_id']])}"
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
                    cv2.putText(img, tag, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f"{cam}  t={frame['t']:.1f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                            cv2.LINE_AA)
                panes.append(img)
            writer.write(cv2.hconcat(panes))
            n += 1
            if max_frames and n >= max_frames:
                break
    writer.release()
    print(f"[video] {n} frames -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    make_video(args.recording, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
