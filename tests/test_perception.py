"""Unit Tests for Perception & Multi-Object Tracking Pipeline."""

import math

import numpy as np
import pytest
from types import SimpleNamespace

import roundwatch.perception.detector as detector_module
from roundwatch.perception.detector import VehicleDetector
from roundwatch.perception.homography import RoadwayHomography
from roundwatch.perception.tracker import BoTSORTTracker, DynamicMultiCameraTracker, pixel_to_road_ray


def test_vehicle_detector_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(
        detector_module,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(detector_module, "YOLO", None)

    with pytest.warns(RuntimeWarning, match="using CPU"):
        detector = VehicleDetector(device="cuda:0")

    assert detector.device == "cpu"


def test_roadway_homography_roundtrip():
    """Verify pixel-to-road and road-to-pixel inverse consistency."""
    src_pixels = [(100.0, 100.0), (1800.0, 100.0), (1800.0, 1000.0), (100.0, 1000.0)]
    dst_road = [(-20.0, 40.0), (20.0, 40.0), (20.0, 80.0), (-20.0, 80.0)]

    homography = RoadwayHomography(src_pixels, dst_road)

    # Test center point
    test_u, test_v = 950.0, 550.0
    rx, ry = homography.pixel_to_road(test_u, test_v)
    assert -25.0 <= rx <= 25.0
    assert 35.0 <= ry <= 85.0

    # Test reverse mapping
    u_rec, v_rec = homography.road_to_pixel(rx, ry)
    assert abs(u_rec - test_u) <= 2
    assert abs(v_rec - test_v) <= 2


def test_botsort_tracker_association():
    """Official BoT-SORT (via adapter) keeps distinct, persistent IDs across frames."""
    tracker = BoTSORTTracker()

    def dets(offset):
        return [
            {"bbox": (100 + offset, 100 + offset, 160 + offset, 160 + offset), "class_id": 2, "conf": 0.9},
            {"bbox": (400 + offset, 400 + offset, 470 + offset, 470 + offset), "class_id": 7, "conf": 0.88},
        ]

    ids_per_frame = []
    for f in range(5):
        tracks = tracker.update(dets(2 * f))
        ids_per_frame.append({t["track_id"]: t["class_name"] for t in tracks})

    assert len(ids_per_frame[-1]) == 2
    assert ids_per_frame[-1] == ids_per_frame[-2]  # IDs stable frame to frame
    assert sorted(ids_per_frame[-1].values()) == ["car", "truck"]


def test_botsort_tracker_survives_short_occlusion():
    """A track missing for a few frames is recovered with the same ID (track_buffer)."""
    tracker = BoTSORTTracker()
    det = lambda x: [{"bbox": (x, 200, x + 60, 260), "class_id": 2, "conf": 0.9}]
    for f in range(5):
        tracks = tracker.update(det(100 + 3 * f))
    tid = tracks[0]["track_id"]
    for _ in range(4):
        assert tracker.update([]) == []
    tracks = tracker.update(det(100 + 3 * 9))
    assert len(tracks) == 1 and tracks[0]["track_id"] == tid


def test_pixel_to_road_ray_projection():
    """Verify camera viewport ray-plane intersection with ground Z=0."""
    cam_pos_s = [0.71, -26.2, 12.0]
    cam_rot_s = [-29.0, 88.0, 0.0]

    # Center-bottom of camera viewport (looking forward into roundabout)
    pt = pixel_to_road_ray(640, 500, cam_pos_s, cam_rot_s, fov=90.0, w=1280, h=720)
    assert pt is not None
    rx, ry = pt
    # Should project within physical roundabout radius (Y > -25)
    assert -30.0 <= rx <= 30.0
    assert -25.0 <= ry <= 40.0


CAM_S = ([0.71, -26.2, 12.0], [-29.0, 88.0, 0.0])
CAM_N = ([-2.31, 27.2, 12.0], [-29.0, -80.0, 0.0])


def _bbox_for_road_point(cam, x, y, w=1280, h=720, half=30):
    """Find a bbox whose bottom-centre projects onto road point (x, y) for the given camera."""
    best = None
    for u in range(0, w, 4):
        for v in range(0, h, 4):
            pt = pixel_to_road_ray(u, v, cam[0], cam[1], w=w, h=h)
            if pt is None:
                continue
            d = (pt[0] - x) ** 2 + (pt[1] - y) ** 2
            if best is None or d < best[0]:
                best = (d, u, v)
    _, u, v = best
    return (u - half, v - 2 * half, u + half, v)


def test_dynamic_multi_camera_tracker_persistent_id():
    """Global IDs are confirmed after min_hits and assigned sequentially."""
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, max_age_frames=10, min_hits=2)

    t1 = [{"track_id": 7, "bbox": (600, 480, 680, 560), "class_name": "car", "conf": 0.88}]
    assert tracker.update(t1, [], frame_idx=0) == []  # not yet confirmed

    t2 = [{"track_id": 7, "bbox": (602, 482, 682, 562), "class_name": "car", "conf": 0.90}]
    active = tracker.update(t2, [], frame_idx=1)
    assert len(active) == 1
    assert active[0]["id"] == 1
    assert active[0]["local_ids"]["south"] == [7]
    assert tracker.next_id == 2


def test_multi_camera_fusion_same_vehicle_both_cameras():
    """The same car seen by South and North (different BoT-SORT IDs) gets one global ID."""
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, max_age_frames=10, min_hits=1)
    bs = _bbox_for_road_point(CAM_S, 0.0, 18.0)
    bn = _bbox_for_road_point(CAM_N, 0.0, 18.0)
    active = tracker.update(
        [{"track_id": 3, "bbox": bs, "class_name": "car", "conf": 0.9}],
        [{"track_id": 11, "bbox": bn, "class_name": "car", "conf": 0.8}],
        frame_idx=0,
    )
    assert len(active) == 1
    assert active[0]["active_s"] is not None and active[0]["active_n"] is not None
    assert active[0]["local_ids"] == {"south": [3], "north": [11]}


def test_leaving_car_does_not_pass_its_id_to_an_entering_car():
    """A car driving out along an exit road can only be continued on its own line of travel.

    Recorded failure: a car left on the north exit lane (x = -3.2) and a car appearing 6 frames
    later on the entry lane of the same leg (x = 3.2, 6.4 m away) inherited its ID.
    """
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, roi_center=(0.0, 0.0))
    leaving = {"road": (-3.2, 59.0),
               "trajectory_road": [(-3.2, 50.0 + 0.9 * i, 0.05 * i) for i in range(11)]}
    assert not tracker._continues_leg_motion(leaving, (3.2, 61.4))   # entry lane of the same leg
    assert not tracker._continues_leg_motion(leaving, (-3.2, 52.0))  # behind it
    assert tracker._continues_leg_motion(leaving, (-3.0, 62.0))      # further along its lane
    # Circulating on the ring: not constrained (re-linking around the island needs the wide gates).
    circulating = {"road": (20.0, 0.0),
                   "trajectory_road": [(20.0 * math.cos(-0.03 * i), 20.0 * math.sin(-0.03 * i), 0.0)
                                       for i in range(11)]}
    assert tracker._continues_leg_motion(circulating, (14.0, -14.0))


def test_multi_camera_handover_keeps_global_id():
    """When a car leaves the South view and appears in the North one, its global ID is kept."""
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, max_age_frames=40, min_hits=1)
    bs = _bbox_for_road_point(CAM_S, 10.0, 15.0)
    active = tracker.update([{"track_id": 1, "bbox": bs, "class_name": "car", "conf": 0.9}], [], frame_idx=0)
    gid = active[0]["id"]

    # Occluded for 10 frames, then the North camera picks it up close to where it was lost
    for f in range(1, 11):
        tracker.update([], [], frame_idx=f)
    bn = _bbox_for_road_point(CAM_N, 8.0, 17.0)
    active = tracker.update([], [{"track_id": 5, "bbox": bn, "class_name": "car", "conf": 0.9}], frame_idx=11)
    assert len(active) == 1
    assert active[0]["id"] == gid
    assert tracker.next_id == 2


def _fast_bbox_for_road_point(cam, x, y, w=1280, h=720, half=30):
    """Analytic O(1) bbox whose box75 (z=0.35) projects to road point (x, y)."""
    from roundwatch.perception.camera import PinholeCamera

    pc = PinholeCamera(tuple(cam[0]), tuple(cam[1]), width=w, height=h, fov=90.0)
    uv, _ = pc.project((x, y, 0.35))
    u, v = float(uv[0, 0]), float(uv[0, 1])
    return (int(round(u - half)), int(round(v - 1.5 * half)), int(round(u + half)), int(round(v + 0.5 * half)))


def test_entering_vehicle_curving_onto_ring_keeps_id():
    """An entering vehicle occluded behind the central island keeps its ID when curving onto the ring."""
    cam_s = ([0.0, -30.0, 12.0], [-29.0, 90.0, 0.0])
    cam_n = ([0.0, 30.0, 12.0], [-29.0, -90.0, 0.0])
    tracker = DynamicMultiCameraTracker(*cam_s, *cam_n, max_age_frames=60, min_hits=2,
                                        roi_center=(0.0, 0.0), roi_radius=60.0)
    dt = 1.0 / 30.0
    # Truck enters along +Y -> 0 leg (radial inward) for 15 frames
    gid = None
    for f in range(15):
        y = 26.0 - 0.35 * f
        bs = _fast_bbox_for_road_point(cam_s, 3.5, y)
        active = tracker.update([{"track_id": 10, "bbox": bs, "class_name": "truck", "conf": 0.9}],
                                [], frame_idx=f, dt=dt)
        if active:
            gid = active[0]["id"]
    assert gid == 1

    # Occluded behind fountain for 20 frames (0.67 s @ 30 FPS)
    for f in range(15, 35):
        tracker.update([], [], frame_idx=f, dt=dt)

    # Reappears on the ring ~4.5m sideways from entry line as a new local track
    bs2 = _fast_bbox_for_road_point(cam_s, 8.0, 15.0)
    active = tracker.update([{"track_id": 22, "bbox": bs2, "class_name": "truck", "conf": 0.9}],
                            [], frame_idx=35, dt=dt)
    assert len(active) == 1
    assert active[0]["id"] == gid
    assert tracker.next_id == 2


def test_leaving_car_slowed_at_border_does_not_pass_id_to_entering_car():
    """A leaving car that clips/slows at the FOV edge at 30 FPS does not pass its ID to an entering car."""
    cam_s = ([0.0, -30.0, 12.0], [-29.0, 90.0, 0.0])
    cam_n = ([0.0, 30.0, 12.0], [-29.0, -90.0, 0.0])
    tracker = DynamicMultiCameraTracker(*cam_s, *cam_n, max_age_frames=60, min_hits=2,
                                        roi_center=(0.0, 0.0), roi_radius=60.0)
    dt = 1.0 / 30.0
    # Car leaves along out_W (-X, y=-3.2) for 20 frames, then stalls near border for 15 frames
    for f in range(20):
        x = -22.0 - 0.5 * f
        bn = _fast_bbox_for_road_point(cam_n, x, -3.2)
        tracker.update([], [{"track_id": 1, "bbox": bn, "class_name": "car", "conf": 0.9}],
                       frame_idx=f, dt=dt)
    for f in range(20, 35):
        bn = _fast_bbox_for_road_point(cam_n, -32.0 - 0.02 * (f - 20), -3.2)
        active = tracker.update([], [{"track_id": 1, "bbox": bn, "class_name": "car", "conf": 0.9}],
                                frame_idx=f, dt=dt)
    leaving_gid = active[0]["id"]

    # Brief gap, then a truck enters on in_W (y=+3.2) moving inward (+X)
    for f in range(35, 45):
        tracker.update([], [], frame_idx=f, dt=dt)
    for f in range(45, 55):
        x = -33.0 + 0.4 * (f - 45)
        bs = _fast_bbox_for_road_point(cam_s, x, 3.2)
        active = tracker.update([{"track_id": 9, "bbox": bs, "class_name": "truck", "conf": 0.85}],
                                [], frame_idx=f, dt=dt)
    assert len(active) == 1
    assert active[0]["id"] != leaving_gid


def test_opposite_direction_bind_is_split_by_reversal_guard():
    """If a new local track links across a gap and drives opposite to the old track, it is split."""
    cam_s = ([0.0, -30.0, 12.0], [-29.0, 90.0, 0.0])
    cam_n = ([0.0, 30.0, 12.0], [-29.0, -90.0, 0.0])
    tracker = DynamicMultiCameraTracker(*cam_s, *cam_n, max_age_frames=60, min_hits=2,
                                        roi_center=(0.0, 0.0), roi_radius=60.0)
    dt = 1.0 / 30.0
    # Vehicle 1 moves along +X (tangential at y=-18, so not leg-gated)
    for f in range(15):
        bs = _fast_bbox_for_road_point(cam_s, -4.0 + 0.4 * f, -18.0)
        active = tracker.update([{"track_id": 1, "bbox": bs, "class_name": "car", "conf": 0.9}],
                                [], frame_idx=f, dt=dt)
    orig_gid = active[0]["id"]

    for f in range(15, 20):
        tracker.update([], [], frame_idx=f, dt=dt)

    # New local track starts nearby and drives strongly in -X (opposite direction)
    gids_seen = []
    for f in range(20, 32):
        bs = _fast_bbox_for_road_point(cam_s, 1.5 - 0.5 * (f - 20), -18.0)
        active = tracker.update([{"track_id": 2, "bbox": bs, "class_name": "truck", "conf": 0.9}],
                                [], frame_idx=f, dt=dt)
        if active:
            gids_seen.append(active[0]["id"])
    assert gids_seen[-1] != orig_gid


def test_class_label_smoothing_suppresses_flicker():
    """Confidence-weighted class smoothing stabilizes truck labels across noisy frames."""
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, max_age_frames=30, min_hits=2)
    dt = 1.0 / 30.0
    labels = ["car"] * 2 + ["truck"] * 25 + ["car", "bus", "car"] + ["truck"] * 5
    seen_after_warmup = []
    for f, cname in enumerate(labels):
        bs = _fast_bbox_for_road_point(CAM_S, 0.0 + 0.3 * f, 10.0)
        active = tracker.update([{"track_id": 1, "bbox": bs, "class_name": cname,
                                  "conf": 0.45 if f < 2 else 0.85}],
                                [], frame_idx=f, dt=dt)
        if f >= 10 and active:
            seen_after_warmup.append(active[0]["class_name"])
    assert set(seen_after_warmup) == {"truck"}


def test_static_prop_never_confirms_global_id():
    """Stationary scenery props (0 m or sub-threshold jitter) never confirm a global ID."""
    tracker = DynamicMultiCameraTracker(*CAM_S, *CAM_N, max_age_frames=30, min_hits=2,
                                        min_confirm_disp_m=1.0)
    dt = 1.0 / 30.0
    # Stationary bench box (0 m motion) + tiny 1-2px curb jitter (< 1.0 m)
    for f in range(20):
        jitter = 1 if f % 2 else 0
        active = tracker.update(
            [
                {"track_id": 1, "bbox": (200, 300, 250, 340), "class_name": "car", "conf": 0.5},
                {"track_id": 2, "bbox": (300 + jitter, 500, 360 + jitter, 560), "class_name": "car", "conf": 0.6},
            ],
            [],
            frame_idx=f,
            dt=dt,
        )
        assert active == []
    assert tracker.next_id == 1
