"""Draw the lane map: top-down over recorded true positions, and over the camera images.

The visual check of the lane map (work plan Phase 1.4). For each recording it writes, under
``work/debug/lane_map/<recording>/``:

    top_down.png     lane polygons (one colour per lane), lane lines, legs and cameras, with
                     every recorded true vehicle position on top; red crosses where
                     ``LaneMap.locate`` disagrees with the lane SUMO had the car in
    south.jpg        a recorded camera frame with the lane map projected through the camera
    north.jpg        pose (exact pinhole model), and the true vehicle positions as dots

and prints how often ``locate`` agrees with SUMO's lane. SUMO reports the lane of the front
bumper while the recorded position is the car's centre, so a few percent disagree around lane
changes and where junction connections overlap; whole regions of red crosses mean a wrong map.

Usage:
    python -m roundwatch.visualization.lane_map_view                       # every recording in work/eval
    python -m roundwatch.visualization.lane_map_view work/eval/s101__town03__ClearNoon --frame 600
    python -m roundwatch.visualization.lane_map_view --map roundabout_oval  # top-down only, no recording
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

from roundwatch.compliance.lane_map import LaneArea, LaneMap, load_lane_map
from roundwatch.paths import DEBUG_DIR, EVAL_DIR, project_file
from roundwatch.perception.camera import PinholeCamera
from roundwatch.simulation.maps import CameraPose, get_map

BGR = Tuple[int, int, int]

# One colour per lane kind and position (BGR). Ring: blue inner -> cyan outer; entries green;
# exits orange.
RING_COLOURS: Sequence[BGR] = ((200, 90, 20), (230, 190, 40), (160, 160, 160))
ENTRY_COLOURS: Sequence[BGR] = ((60, 150, 30), (110, 210, 90), (160, 230, 150))
EXIT_COLOURS: Sequence[BGR] = ((20, 110, 220), (60, 170, 250), (130, 200, 250))
DRAW_ORDER = {"entry": 0, "exit": 1, "ring": 2}  # ring last: it wins where lanes overlap, as in locate()


def lane_colour(lane: LaneArea) -> BGR:
    table = {"ring": RING_COLOURS, "entry": ENTRY_COLOURS, "exit": EXIT_COLOURS}[lane.zone]
    return table[min(lane.lane_from_inside, len(table) - 1)]


def _parts(geom) -> Iterable:
    if geom.is_empty:
        return []
    return getattr(geom, "geoms", [geom])


def _dashes(line: LineString, on: float = 3.0, off: float = 3.0) -> List[LineString]:
    out, s = [], 0.0
    while s < line.length:
        seg = [line.interpolate(t) for t in np.arange(s, min(s + on, line.length), 0.5)] + [line.interpolate(min(s + on, line.length))]
        if len(seg) >= 2:
            out.append(LineString(seg))
        s += on + off
    return out


# --- over a camera image ---------------------------------------------------------------------

def draw_lane_map(frame: np.ndarray, lane_map: LaneMap, camera: PinholeCamera, alpha: float = 0.35,
                  lines: bool = True, labels: bool = True) -> np.ndarray:
    """``frame`` with the lane map projected through ``camera``: filled lanes, lane outlines, lane
    lines (solid / dashed) and leg names."""
    out = frame.copy()
    overlay = frame.copy()
    view = camera.in_front(min_depth=1.0)
    scale = max(1, round(camera.width / 1280))

    def pix(coords) -> np.ndarray:
        uv, _ = camera.project(np.asarray(coords)[:, :2])
        return np.round(uv).astype(np.int32)

    lanes = sorted(lane_map.lanes, key=lambda ln: (DRAW_ORDER[ln.zone], ln.is_connection))
    for lane in lanes:
        for part in _parts(lane.polygon.intersection(view)):
            if isinstance(part, Polygon) and len(part.exterior.coords) >= 3:
                cv2.fillPoly(overlay, [pix(part.exterior.coords)], lane_colour(lane))
    cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0, out)

    for lane in lanes:  # outlines on top of the blend, so lane edges stay readable
        if lane.is_connection:
            continue
        for part in _parts(lane.polygon.intersection(view)):
            if isinstance(part, Polygon):
                cv2.polylines(out, [pix(part.exterior.coords)], True, lane_colour(lane), scale, cv2.LINE_AA)

    if lines:
        for ll in lane_map.lines:
            pieces = [ll.line] if ll.solid else _dashes(ll.line)
            for piece in pieces:
                for part in _parts(piece.intersection(view)):
                    if isinstance(part, LineString) and len(part.coords) >= 2:
                        cv2.polylines(out, [pix(part.coords)], False, (255, 255, 255), 2 * scale, cv2.LINE_AA)

    if labels:
        for leg in lane_map.legs:
            r = lane_map.ring_lane_radius(lane_map.ring_lane_count - 1, leg.angle_deg) + 12.0
            a = math.radians(leg.angle_deg)
            p = camera.project_point(lane_map.centre[0] + r * math.cos(a), lane_map.centre[1] + r * math.sin(a))
            if p is None:
                continue
            kind = "in+out" if leg.is_entry and leg.is_exit else ("in only" if leg.is_entry else "out only")
            text = f"{leg.name} ({kind})"
            org = (int(p[0]), int(p[1]))
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0), 4 * scale, cv2.LINE_AA)
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), 1 * scale, cv2.LINE_AA)
    return out


def draw_points(frame: np.ndarray, camera: PinholeCamera, points: Sequence[Tuple[float, float]],
                colours: Sequence[BGR], radius: int = 6) -> np.ndarray:
    """Road points as dots (projected at road level)."""
    out = frame
    for (x, y), colour in zip(points, colours):
        p = camera.project_point(x, y)
        if p is not None:
            c = (int(p[0]), int(p[1]))
            cv2.circle(out, c, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(out, c, radius, colour, -1, cv2.LINE_AA)
    return out


# --- agreement with SUMO's lanes -------------------------------------------------------------

def lane_agreement(lane_map: LaneMap, frames: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare ``locate()`` at each recorded true position with the lane SUMO had the car in.

    Only positions on a lane of the lane map count. Ring lane: same zone and same ring lane.
    Entry/exit lane: same zone and leg, or on the ring (entry and exit connections overlap the
    ring's tarmac, where the ring wins by design).
    """
    by_id = {ln.lane_id: ln for ln in lane_map.lanes}
    counts: Counter = Counter()
    points: List[Tuple[float, float]] = []
    wrong: List[Tuple[float, float]] = []
    for frame in frames:
        for v in frame.get("vehicles", []):
            x, y = v["x"], v["y"]
            points.append((x, y))
            lane = by_id.get(f"{v.get('sumo_edge')}_{v.get('sumo_lane')}")
            if lane is None:
                continue
            pos = lane_map.locate(x, y)
            if lane.zone == "ring":
                counts["ring"] += 1
                ok = pos.zone == "ring" and pos.lane_from_inside == lane.lane_from_inside
                counts["ring_ok"] += ok
            else:
                counts["leg"] += 1
                ok = (pos.zone == lane.zone and pos.leg == lane.leg) or pos.zone == "ring"
                counts["leg_ok"] += ok
            if not ok:
                wrong.append((x, y))
    stats = {
        "positions": len(points),
        "ring_positions": counts["ring"],
        "ring_lane_agreement": round(counts["ring_ok"] / counts["ring"], 4) if counts["ring"] else None,
        "leg_positions": counts["leg"],
        "leg_agreement": round(counts["leg_ok"] / counts["leg"], 4) if counts["leg"] else None,
    }
    return {"stats": stats, "points": points, "wrong": wrong}


# --- top-down plot ---------------------------------------------------------------------------

def plot_top_down(lane_map: LaneMap, out_png: Path, points: Sequence[Tuple[float, float]] = (),
                  wrong: Sequence[Tuple[float, float]] = (), cameras: Dict[str, CameraPose] | None = None,
                  title: str = "", half_size_m: float = 55.0) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    def rgb(bgr: BGR) -> Tuple[float, float, float]:
        return bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0

    fig, ax = plt.subplots(figsize=(11, 11), dpi=110)
    for lane in sorted(lane_map.lanes, key=lambda ln: (DRAW_ORDER[ln.zone], ln.is_connection)):
        for part in _parts(lane.polygon):
            if isinstance(part, Polygon):
                ax.add_patch(MplPolygon(np.asarray(part.exterior.coords)[:, :2], closed=True,
                                        facecolor=rgb(lane_colour(lane)), alpha=0.45 if lane.is_connection else 0.6,
                                        edgecolor=rgb(lane_colour(lane)) if not lane.is_connection else "none", lw=0.6))
    for ll in lane_map.lines:
        xs, ys = ll.line.xy
        ax.plot(xs, ys, color="white" if ll.solid else "0.25", lw=2.2 if ll.solid else 1.0,
                ls="-" if ll.solid else (0, (4, 4)), zorder=3)
    island = lane_map._island  # noqa: SLF001 (debug drawing)
    xs, ys = island.exterior.xy
    ax.fill(xs, ys, color="#8fbf7f", alpha=0.6, zorder=1)

    if points:
        p = np.asarray(points)
        ax.scatter(p[:, 0], p[:, 1], s=0.6, c="black", alpha=0.25, linewidths=0, zorder=4, label="recorded positions")
    if wrong:
        w = np.asarray(wrong)
        ax.scatter(w[:, 0], w[:, 1], s=14, c="red", marker="x", linewidths=0.8, zorder=5,
                   label="locate() disagrees with SUMO's lane")

    cx, cy = lane_map.centre
    outer = lane_map.ring_lane_count - 1
    for leg in lane_map.legs:
        r = lane_map.ring_lane_radius(outer, leg.angle_deg) + 16.0
        a = math.radians(leg.angle_deg)
        kind = "in+out" if leg.is_entry and leg.is_exit else ("in only" if leg.is_entry else "out only")
        ax.text(cx + r * math.cos(a), cy + r * math.sin(a), f"{leg.name}\n{kind}", ha="center", va="center",
                fontsize=10, weight="bold", bbox=dict(boxstyle="round", fc="white", ec="0.5", alpha=0.85), zorder=6)
    # direction of travel
    a0 = 30.0
    r = lane_map.ring_lane_radius(0, a0) - 5.0
    sign = -1.0 if lane_map.angle_decreases else 1.0
    a1 = a0 + sign * 25.0
    ax.annotate("", xy=(cx + r * math.cos(math.radians(a1)), cy + r * math.sin(math.radians(a1))),
                xytext=(cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))),
                arrowprops=dict(arrowstyle="->", lw=2, color="0.15", connectionstyle=f"arc3,rad={-0.3 * sign}"), zorder=6)

    for name, pose in (cameras or {}).items():
        x, y = pose.position[:2]
        yaw = math.radians(pose.rotation[1])
        ax.plot(x, y, marker="^", ms=11, color="magenta", mec="black", zorder=7)
        ax.annotate("", xy=(x + 8 * math.cos(yaw), y + 8 * math.sin(yaw)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", lw=2, color="magenta"), zorder=7)
        ax.text(x + 2, y + 2, f"cam {name}", color="magenta", fontsize=9, weight="bold", zorder=7)

    ax.set_xlim(cx - half_size_m, cx + half_size_m)
    # CARLA's y axis is mirrored w.r.t. a map: put +y down so the picture matches the CARLA/UE view
    ax.set_ylim(cy + half_size_m, cy - half_size_m)
    ax.set_aspect("equal")
    ax.set_xlabel("CARLA x (m)")
    ax.set_ylabel("CARLA y (m, axis flipped)")
    ax.set_title(title or lane_map.name)
    ax.grid(True, lw=0.3, alpha=0.5)
    if points or wrong:
        ax.legend(loc="lower right", markerscale=6)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# --- recordings ------------------------------------------------------------------------------

def _read_gt(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _busiest_frame(frames: List[Dict[str, Any]], cam: str) -> int:
    def seen(fr):
        return sum(1 for v in fr.get("vehicles", []) if v.get(cam))
    return max(range(len(frames)), key=lambda i: (seen(frames[i]), -i))


def check_recording(folder: Path, out_root: Path = DEBUG_DIR / "lane_map", frame: Optional[int] = None) -> Dict[str, Any]:
    """Write the top-down plot and the camera overlays of one recording; return the agreement stats."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    lane_map = load_lane_map(meta["map"])
    frames = _read_gt(folder / "gt.jsonl")
    out = out_root / folder.name
    agreement = lane_agreement(lane_map, frames)
    poses = {name: CameraPose(tuple(c["position"]), tuple(c["rotation"])) for name, c in meta.get("cameras", {}).items()}
    plot_top_down(lane_map, out / "top_down.png", agreement["points"], agreement["wrong"], poses,
                  title=f"{folder.name}: lane map and {len(agreement['points'])} recorded positions")

    fov = float(meta.get("fov", 90.0))
    written = ["top_down.png"]
    for name, pose in poses.items():
        idx = frame if frame is not None else _busiest_frame(frames, name)
        img_path = folder / name / f"{idx:06d}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cam = PinholeCamera.from_pose(pose, img.shape[1], img.shape[0], fov)
        view = draw_lane_map(img, lane_map, cam)
        vehicles = frames[idx].get("vehicles", []) if idx < len(frames) else []
        pts = [(v["x"], v["y"]) for v in vehicles]
        cols = [lane_colour_at(lane_map, x, y) for x, y in pts]
        draw_points(view, cam, pts, cols, radius=max(4, cam.width // 300))
        cv2.putText(view, f"{folder.name} | cam {name} | frame {idx} | dots: true vehicle centres, coloured by locate()",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, f"{folder.name} | cam {name} | frame {idx} | dots: true vehicle centres, coloured by locate()",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{name}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 90])
        written.append(f"{name}.jpg")
    stats = {"recording": folder.name, "map": meta["map"], "output": str(out), "files": written, **agreement["stats"]}
    (out / "agreement.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def lane_colour_at(lane_map: LaneMap, x: float, y: float) -> BGR:
    """Colour of the lane ``locate`` puts (x, y) in (red: island, magenta: outside every lane)."""
    pos = lane_map.locate(x, y)
    if pos.zone == "island":
        return (0, 0, 255)
    if pos.zone == "outside":
        return (255, 0, 255)
    lane = next(ln for ln in lane_map.lanes if ln.lane_id == pos.lane_id)
    return lane_colour(lane)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="*", help="recording folders with meta.json + gt.jsonl (default: all in work/eval)")
    ap.add_argument("--map", help="only draw this map's lane map top-down (no recording needed)")
    ap.add_argument("--frame", type=int, help="camera frame to draw (default: the one with the most vehicles in view)")
    ap.add_argument("--out", default=str(DEBUG_DIR / "lane_map"), help="output folder (default: %(default)s)")
    args = ap.parse_args(argv)
    out_root = project_file(args.out)

    if args.map:
        spec = get_map(args.map)
        png = plot_top_down(load_lane_map(args.map), out_root / args.map / "top_down.png",
                            cameras={"south": spec.cam_south, "north": spec.cam_north})
        print(f"[lane map] {png}")
        return

    folders = [project_file(r) for r in args.recordings] or sorted(
        p for p in EVAL_DIR.iterdir() if (p / "meta.json").exists() and (p / "gt.jsonl").exists())
    if not folders:
        raise SystemExit(f"No recordings found in {EVAL_DIR}; pass one, or use --map")
    for folder in folders:
        s = check_recording(folder, out_root, args.frame)
        ring = f"{s['ring_lane_agreement']:.1%}" if s["ring_lane_agreement"] is not None else "-"
        leg = f"{s['leg_agreement']:.1%}" if s["leg_agreement"] is not None else "-"
        print(f"[lane map] {s['recording']}: ring lane agrees with SUMO {ring} of {s['ring_positions']} positions, "
              f"entry/exit {leg} of {s['leg_positions']} -> {s['output']}")


if __name__ == "__main__":
    main()
