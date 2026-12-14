"""Run the perception stack over a recording and cache the fused vehicle tracks.

YOLO (per camera) -> BoT-SORT (per camera) -> DynamicMultiCameraTracker (fuses both cameras
into one global id per vehicle, positioned on the road plane). This is the same stack as the
live pipeline and roundwatch/bench/tracking.py; here only the fused tracks are kept.

Output: <recording>/perception/<tag>/
    tracks.jsonl          {"frame": i, "tracks": [{"id": global id, "x": m, "y": m}, ...]} per frame
    camera_tracks.jsonl   per-camera BoT-SORT tracks; --fusion-only re-runs the fusion from these
    config.json           detector / tracker settings and speed
<tag> encodes the settings (e.g. yolo11s_1280x720_auto) so several configurations can coexist.

Usage (run after the recording has finished; CARLA does not need to be running):
    python -m roundwatch.bench.lane_compliance.perceive --recording work/eval/s101__roundabout_2lane__ClearNoon
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2

from roundwatch.paths import PROJECT_ROOT

CAMS = ("south", "north")
CAMERA_TRACKS = "camera_tracks.jsonl"   # per-camera BoT-SORT output, for re-running the fusion alone


@dataclass
class PerceptionConfig:
    model: str = "yolo11s.pt"
    res: Optional[Tuple[int, int]] = (1280, 720)   # resize frames before inference; None = as recorded
    imgsz: Optional[int] = None                     # YOLO inference size; None = detector default
    conf: float = 0.25
    tracker_cfg: str = "assets/configs/botsort.yaml"
    fusion: Dict[str, Any] = field(default_factory=lambda: {"max_age_frames": 40, "min_hits": 2})

    @property
    def tag(self) -> str:
        res = f"{self.res[0]}x{self.res[1]}" if self.res else "native"
        return f"{Path(self.model).stem}_{res}_{self.imgsz or 'auto'}"


def perception_dir(recording: Path, cfg: PerceptionConfig) -> Path:
    return recording / "perception" / cfg.tag


def run_perception(recording: Path, cfg: PerceptionConfig, force: bool = False,
                   max_frames: Optional[int] = None) -> Path:
    """Write tracks.jsonl for the recording (skipped if it already exists, unless force)."""
    out = perception_dir(recording, cfg)
    tracks_path = out / "tracks.jsonl"
    if tracks_path.exists() and (out / CAMERA_TRACKS).exists() and not force:
        print(f"[perceive] using cached {tracks_path}")
        return tracks_path

    from roundwatch.perception.detector import VehicleDetector

    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    W0, H0 = meta["width"], meta["height"]
    W, H = cfg.res or (W0, H0)
    dt = 1.0 / meta["fps"]
    # A camera that was not recorded still gets a pose (from the map) and is fed no detections.
    recorded = [c for c in CAMS if c in meta["cameras"]]

    def project_path(path: str) -> str:
        candidate = PROJECT_ROOT / path
        return str(candidate) if not Path(path).is_absolute() and candidate.exists() else path

    tracker_cfg = project_path(cfg.tracker_cfg)
    detectors = {c: VehicleDetector(model_name=project_path(cfg.model), confidence_thresh=cfg.conf,
                                    device="cuda:0", imgsz=cfg.imgsz) for c in recorded}
    fusion = make_fusion(recording, cfg)

    frames = [json.loads(line)["frame"] for line in
              (recording / "gt.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_frames:
        frames = frames[:max_frames]
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with tracks_path.open("w", encoding="utf-8") as handle, \
            (out / CAMERA_TRACKS).open("w", encoding="utf-8") as cam_handle:
        for i, frame in enumerate(frames):
            per_cam = {c: [] for c in CAMS}
            for c in recorded:
                image = cv2.imread(str(recording / c / f"{frame:06d}.jpg"))
                if image is None:
                    raise FileNotFoundError(recording / c / f"{frame:06d}.jpg")
                if (W, H) != (W0, H0):
                    image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
                per_cam[c] = detectors[c].track(image, tracker_cfg=tracker_cfg)
            cam_handle.write(json.dumps({"frame": frame, **{c: [_camera_track(t) for t in per_cam[c]]
                                                            for c in CAMS}}) + "\n")
            active = fusion.update(per_cam["south"], per_cam["north"], frame_idx=frame, dt=dt, pane_w=W, height=H)
            handle.write(json.dumps({"frame": frame, "tracks": _fused(active)}) + "\n")
            if (i + 1) % 500 == 0:
                print(f"[perceive] {i + 1}/{len(frames)} frames ({(i + 1) / (time.time() - started):.1f} fps)")
    elapsed = time.time() - started
    config = {**asdict(cfg), "tag": cfg.tag, "cameras": recorded, "frames": len(frames),
              "seconds": round(elapsed, 1), "fps": round(len(frames) / elapsed, 1) if elapsed else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[perceive] {len(frames)} frames in {elapsed:.0f} s -> {tracks_path}")
    return tracks_path


def _camera_track(t: Dict[str, Any]) -> Dict[str, Any]:
    return {"track_id": int(t["track_id"]), "bbox": [round(float(v), 1) for v in t["bbox"]],
            "conf": round(float(t.get("conf", 0.0)), 3), "class_name": t.get("class_name", "car")}


def _fused(active) -> list:
    return [{"id": int(t["id"]), "x": round(float(t["road"][0]), 3), "y": round(float(t["road"][1]), 3)}
            for t in active]


def make_fusion(recording: Path, cfg: PerceptionConfig, **overrides: Any):
    """A DynamicMultiCameraTracker set up for this recording (camera poses, map ROI)."""
    from roundwatch.perception.tracker import DynamicMultiCameraTracker
    from roundwatch.simulation.maps import get_map

    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    spec = get_map(meta["map"])
    default_pose = {"south": spec.cam_south, "north": spec.cam_north}
    poses = {c: (meta["cameras"][c]["position"], meta["cameras"][c]["rotation"]) if c in meta["cameras"]
             else (default_pose[c].position, default_pose[c].rotation) for c in CAMS}
    roi_center, roi_radius = spec.tracking_roi
    return DynamicMultiCameraTracker(poses["south"][0], poses["south"][1], poses["north"][0], poses["north"][1],
                                     roi_center=roi_center, roi_radius=roi_radius, **{**cfg.fusion, **overrides})


def refuse(recording: Path, cfg: PerceptionConfig, out_name: str = "tracks.jsonl", **fusion_overrides: Any) -> Path:
    """Re-run only the camera fusion from cached per-camera BoT-SORT tracks (seconds, no GPU).

    Needs <recording>/perception/<tag>/camera_tracks.jsonl from run_perception.
    """
    out = perception_dir(recording, cfg)
    cached = out / CAMERA_TRACKS
    if not cached.exists():
        raise FileNotFoundError(f"{cached} missing: run perceive with --force once to create it")
    meta = json.loads((recording / "meta.json").read_text(encoding="utf-8"))
    W, H = cfg.res or (meta["width"], meta["height"])
    dt = 1.0 / meta["fps"]
    fusion = make_fusion(recording, cfg, **fusion_overrides)
    target = out / out_name
    with cached.open(encoding="utf-8") as src, target.open("w", encoding="utf-8") as handle:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            active = fusion.update(row["south"], row["north"], frame_idx=row["frame"], dt=dt, pane_w=W, height=H)
            handle.write(json.dumps({"frame": row["frame"], "tracks": _fused(active)}) + "\n")
    return target


def parse_res(text: str) -> Optional[Tuple[int, int]]:
    if text.lower() in ("native", "none", ""):
        return None
    w, h = (int(v) for v in text.lower().split("x"))
    return w, h


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--res", default="1280x720", help="Frame size for inference, or 'native'")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Recompute even if cached")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fusion-only", action="store_true",
                        help="Re-run only the camera fusion from cached camera_tracks.jsonl (after a tracker change)")
    args = parser.parse_args(argv)
    recording = args.recording if args.recording.is_absolute() else PROJECT_ROOT / args.recording
    cfg = PerceptionConfig(model=args.model, res=parse_res(args.res), imgsz=args.imgsz)
    if args.fusion_only:
        print(f"[perceive] fusion re-run -> {refuse(recording, cfg)}")
    else:
        run_perception(recording, cfg, force=args.force, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
