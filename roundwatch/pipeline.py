"""Offline end-to-end RoundWatch pipeline on a recorded dual-camera video.

Reads a recording with the south and north panes side by side, runs YOLO + BoT-SORT per camera
and the cross-camera fusion, draws the vehicle IDs, and writes to the output folder:
``roundwatch_ar_annotated.mp4``, ``tracks.json`` (with each vehicle's road-plane trajectory),
``compliance_results.json`` (lane-rule verdict per vehicle: roundwatch/compliance/lane_rules.py,
3 classes, direct cutoffs out of scope), ``blinker_results.json`` (every lane change and ring exit, and whether the car
signalled: roundwatch/blinkers/checker.py) and ``benchmark_report.json`` (verdict counts, and tracking
scored in road coordinates when the video has ground truth: roundwatch/bench/pipeline_report.py).

Usage:
    python -m roundwatch.pipeline                                  # default Town03 recording
    python -m roundwatch.pipeline --video work/recordings/x.mp4 --map roundabout_2lane
    python -m roundwatch.pipeline --max-frames 200 --output-dir work/output/quick
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np


from roundwatch.paths import OUTPUT_DIR, PROJECT_ROOT, RECORDINGS_DIR, project_file
from roundwatch.blinkers.checker import load_checker
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.bench.pipeline_report import run_benchmark_report
from roundwatch.perception.detector import VehicleDetector
from roundwatch.perception.tracker import DynamicMultiCameraTracker
from roundwatch.simulation.maps import MAPS, get_map
from roundwatch.visualization.blinker_overlay import BlinkerOverlay

DEFAULT_VIDEO = RECORDINGS_DIR / "carla_sumo_roundabout.mp4"
DEFAULT_GT = RECORDINGS_DIR / "carla_sumo_gt.json"  # ground truth recorded with DEFAULT_VIDEO
DUAL_MIN_WIDTH = 1920  # frames wider than this hold two panes (south | north)


def run_full_pipeline(
    video_path: str | Path = DEFAULT_VIDEO,
    map_name: str = "town03",
    output_dir: str | Path = OUTPUT_DIR,
    yolo_model: str = "yolo11s.pt",
    device: str = "cuda:0",
    confidence: float = 0.25,
    imgsz: Optional[int] = None,
    max_frames: Optional[int] = None,
    gt_path: Optional[str | Path] = None,
    blinker_weights: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run detection, tracking and fusion on a dual video and write the outputs to ``output_dir``.

    ``map_name`` selects the camera poses, tracking region and roundabout geometry
    (``roundwatch/simulation/maps.py``); it must match the map the video was recorded on.
    ``gt_path``: ground truth recorded with the video, to score tracking in the run report;
    by default the default video's own ground truth, and none for any other video.
    ``blinker_weights``: the blinker CNN (default models/blinker_cnn_faint_seed2.pt; without it blinkers are not checked).
    """
    video_file = project_file(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video not found: {video_file}")
    spec = get_map(map_name)

    # Check the video before loading any model, so a wrong file fails fast.
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_file}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= DUAL_MIN_WIDTH:
        cap.release()
        raise ValueError(
            f"{video_file.name} is {width}x{height}; the pipeline needs a dual video "
            f"(south | north side by side, wider than {DUAL_MIN_WIDTH} px)."
        )
    pane_w = width // 2
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    print("=" * 65)
    print("ROUNDWATCH: END-TO-END PIPELINE")
    print("=" * 65)
    print(f"[Pipeline] Video: {video_file} ({width}x{height}, {fps:.1f} FPS)")
    print(f"[Pipeline] Map:   {spec.name}")

    out_path = project_file(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rules = LaneRuleEngine.for_map(spec.name)  # lane-rule verdicts (3 classes; cutoffs out of scope)

    # Cross-camera ID fusion on top of per-camera BoT-SORT tracks (no GT, IDs assigned on the fly)
    tracker = DynamicMultiCameraTracker(
        cam_pos_s=list(spec.cam_south.position),
        cam_rot_s=list(spec.cam_south.rotation),
        cam_pos_n=list(spec.cam_north.position),
        cam_rot_n=list(spec.cam_north.rotation),
        max_age_frames=int(round(2.25 * fps)),
        min_hits=3,
        roi_center=spec.tracking_roi[0],
        roi_radius=spec.tracking_roi[1],
        min_confirm_disp_m=1.8,
    )

    # YOLO + BoT-SORT per camera (one instance each: BoT-SORT state is per stream)
    print(f"[Pipeline] Loading {yolo_model} + BoT-SORT (south & north) on {device}...")
    detector_s = VehicleDetector(model_name=yolo_model, confidence_thresh=confidence, device=device, imgsz=imgsz)
    detector_n = VehicleDetector(model_name=yolo_model, confidence_thresh=confidence, device=device, imgsz=imgsz)

    blinker_checker = load_checker(spec.name, project_file(blinker_weights) if blinker_weights else None)
    blinker_overlay = BlinkerOverlay()
    blinker_verdicts = []

    output_video_path = out_path / "roundwatch_ar_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    print(f"[Pipeline] Processing {total_frames} frames @ {fps:.1f} FPS...")
    t0 = time.time()

    processed = 0
    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        processed += 1

        timestamp = frame_idx / fps

        frame_s = frame[:, :pane_w].copy()
        frame_n = frame[:, pane_w:].copy()

        tracks_s = detector_s.track(frame_s)
        tracks_n = detector_n.track(frame_n)

        active_tracks = tracker.update(
            tracks_s=tracks_s,
            tracks_n=tracks_n,
            frame_idx=frame_idx,
            dt=1.0 / fps,
            pane_w=pane_w,
            height=height,
        )

        # Blinkers: before anything is drawn on the frames, the CNN needs them clean
        if blinker_checker is not None:
            new_verdicts = blinker_checker.update(frame_idx, {"south": frame_s, "north": frame_n}, active_tracks)
            blinker_verdicts += new_verdicts
            blinker_overlay.add(new_verdicts)

        # Render persistent dynamic vehicle IDs on South Pane
        for trk in active_tracks:
            if trk["active_s"] is not None:
                bx = trk["active_s"]
                cls_name = trk["class_name"]
                tid = trk["id"]
                cv2.rectangle(frame_s, (bx[0], bx[1]), (bx[2], bx[3]), (0, 230, 70), 2)
                tag = f"{cls_name} #{tid}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                cv2.rectangle(frame_s, (bx[0], max(0, bx[1] - th - 8)), (bx[0] + tw + 8, max(th + 8, bx[1])), (0, 230, 70), -1)
                cv2.putText(frame_s, tag, (bx[0] + 4, max(th + 3, bx[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 10, 10), 1, cv2.LINE_AA)

        # Render persistent dynamic vehicle IDs on North Pane
        for trk in active_tracks:
            if trk["active_n"] is not None:
                bx = trk["active_n"]
                cls_name = trk["class_name"]
                tid = trk["id"]
                cv2.rectangle(frame_n, (bx[0], bx[1]), (bx[2], bx[3]), (0, 230, 70), 2)
                tag = f"{cls_name} #{tid}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                cv2.rectangle(frame_n, (bx[0], max(0, bx[1] - th - 8)), (bx[0] + tw + 8, max(th + 8, bx[1])), (0, 230, 70), -1)
                cv2.putText(frame_n, tag, (bx[0] + 4, max(th + 3, bx[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 10, 10), 1, cv2.LINE_AA)

        blinker_overlay.draw(frame_s, frame_idx, active_tracks, "active_s")
        blinker_overlay.draw(frame_n, frame_idx, active_tracks, "active_n")
        ar_frame = np.hstack([frame_s, frame_n])

        # Header Status Banner
        cv2.rectangle(ar_frame, (20, 20), (640, 80), (20, 20, 20), -1)
        cv2.rectangle(ar_frame, (20, 20), (640, 80), (70, 70, 70), 1)
        cv2.putText(ar_frame, f"RoundWatch Supervision | Frame: {frame_idx:04d} ({timestamp:.2f}s)", (35, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)
        cv2.putText(ar_frame, f"Active: {len(active_tracks)} | Dynamic IDs Assigned On-The-Fly: {tracker.next_id - 1}", (35, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        writer.write(ar_frame)

        if frame_idx % 90 == 0:
            rate = (frame_idx + 1) / (time.time() - t0)
            print(f"  Frame {frame_idx:3d}/{total_frames} ({rate:.1f} FPS) | Active: {len(active_tracks)} (Total Dynamic IDs: {tracker.next_id - 1})")

    cap.release()
    writer.release()
    total_time = time.time() - t0
    overall_fps = processed / total_time if total_time > 0 else 0

    print("\n[Pipeline] Video processing complete!")
    print(f"  Processed {processed} frames in {total_time:.2f}s ({overall_fps:.1f} FPS)")
    print(f"  AR Video Saved: {output_video_path}")

    # Export Clean Track Records from Pure Dynamic Tracker
    all_tracks = {**tracker.completed_tracks, **{str(t["id"]): t for t in tracker.confirmed_tracks}}
    clean_tracks: Dict[str, Any] = {}
    for tid_str, rec in sorted(all_tracks.items(), key=lambda x: int(x[0])):
        tid = rec["id"]
        ff = rec["first_seen"]
        lf = rec["last_seen"]

        bboxes_list = []
        pixels_list = []
        last_b = [0, 0, 0, 0]
        last_p = (0, 0)
        for f in range(ff, lf + 1):
            if f in rec["history_bboxes_composite"]:
                last_b = list(rec["history_bboxes_composite"][f])
                last_p = (int((last_b[0] + last_b[2]) / 2), int(last_b[3]))
            bboxes_list.append(last_b)
            pixels_list.append(last_p)

        clean_tracks[str(tid)] = {
            "track_id": tid,
            "class_name": rec["class_name"],
            "conf": float(rec["conf"]),
            "first_frame": ff,
            "last_frame": lf,
            "hits": rec["hits"],
            "history_bboxes": bboxes_list,
            "history_pixels": pixels_list,
            "trajectory_road": [[round(x, 3), round(y, 3), round(t, 3)] for x, y, t in rec["trajectory_road"]],
        }

    tracks_json_path = out_path / "tracks.json"
    with open(tracks_json_path, "w", encoding="utf-8") as f:
        json.dump(clean_tracks, f, indent=2)

    compliance_json_path = out_path / "compliance_results.json"
    # Lane-rule verdict per vehicle from its fused road-plane trajectory
    clean_compliance = {}
    for tid_str, tinfo in clean_tracks.items():
        res = rules.verdict([(x, y) for x, y, _t in tinfo["trajectory_road"]])
        clean_compliance[tid_str] = {key: res[key] for key in
                                     ("is_compliant", "label", "citation", "confidence", "reason", "features")}
    with open(compliance_json_path, "w", encoding="utf-8") as f:
        json.dump(clean_compliance, f, indent=2, ensure_ascii=False)

    verdicts = Counter(r["label"] for r in clean_compliance.values())
    print(f"  Tracks Exported:     {tracks_json_path} (Total Vehicles: {len(clean_tracks)})")
    print(f"  Compliance Exported: {compliance_json_path} ({', '.join(f'{k} {n}' for k, n in sorted(verdicts.items()))})")

    blinker_json_path = None
    if blinker_checker is not None:
        blinker_json_path = out_path / "blinker_results.json"
        blinker_json_path.write_text(json.dumps([verdict.as_dict(fps) for verdict in blinker_verdicts], indent=2) + "\n",
                                     encoding="utf-8")
        answers = Counter(verdict.answer for verdict in blinker_verdicts)
        print(f"  Blinkers Exported:   {blinker_json_path} ({len(blinker_verdicts)} lane changes and ring exits: "
              f"{', '.join(f'{answer} {count}' for answer, count in sorted(answers.items())) or 'none'})")

    # Run report: verdict counts, and tracking scored against ground truth when the video has it
    if gt_path is None and video_file == DEFAULT_VIDEO.resolve():
        gt_path = DEFAULT_GT
    benchmark_report = run_benchmark_report(
        tracks_path=tracks_json_path,
        compliance_path=compliance_json_path,
        output_report_path=out_path / "benchmark_report.json",
        map_name=spec.name,
        tracking_roi=spec.tracking_roi,
        video=video_file,
        fps=fps,
        frames_processed=processed,
        processing_fps=round(overall_fps, 1),
        gt_path=project_file(gt_path) if gt_path else None,
    )

    return {
        "total_frames": processed,
        "processing_fps": round(overall_fps, 1),
        "video_path": str(output_video_path),
        "tracks_path": str(tracks_json_path),
        "compliance_path": str(compliance_json_path),
        "blinker_path": str(blinker_json_path) if blinker_json_path else None,
        "benchmark": benchmark_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the offline RoundWatch pipeline (YOLO + BoT-SORT + cross-camera fusion) "
                    "on a recorded dual-camera video.",
    )
    def rel(path: Path) -> str:  # repo-relative defaults keep --help readable; project_file() resolves them
        return path.relative_to(PROJECT_ROOT).as_posix()

    parser.add_argument("--video", default=rel(DEFAULT_VIDEO),
                        help="dual video, south | north side by side (default: %(default)s)")
    parser.add_argument("--map", dest="map_name", default="town03", choices=sorted(MAPS),
                        help="map the video was recorded on; sets camera poses and tracking region (default: %(default)s)")
    parser.add_argument("--output-dir", default=rel(OUTPUT_DIR), help="where results are written (default: %(default)s)")
    parser.add_argument("--yolo-model", default="yolo11s.pt",
                        help="YOLO weights; a bare name is looked up in models/ (default: %(default)s)")
    parser.add_argument("--device", default="cuda:0", help="inference device, e.g. cuda:0 or cpu (default: %(default)s)")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold (default: %(default)s)")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="YOLO inference size in px (default: frame width, at least 1280)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames (quick tests)")
    parser.add_argument("--gt", default=None,
                        help="ground truth recorded with the video (carla_sumo_gt.json list or gt.jsonl), to score "
                             "tracking in benchmark_report.json (default: the default video's own; none otherwise)")
    parser.add_argument("--blinker-weights", default=None,
                        help="blinker CNN (default: models/blinker_cnn_faint_seed2.pt; blinkers are not checked if it is missing)")
    args = parser.parse_args()

    run_full_pipeline(
        video_path=args.video,
        map_name=args.map_name,
        output_dir=args.output_dir,
        yolo_model=args.yolo_model,
        device=args.device,
        confidence=args.conf,
        imgsz=args.imgsz,
        max_frames=args.max_frames,
        gt_path=args.gt,
        blinker_weights=args.blinker_weights,
    )


if __name__ == "__main__":
    main()
