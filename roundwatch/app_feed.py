"""Live feed for the Android app (android/): the verdicts of roundwatch/live.py, served over HTTP as they happen.

A vehicle is sent once its verdict is final, i.e. as soon as it reaches an exit lane (lane_rules: no exit
seen means TRANSIT_INCOMPLETE). Vehicles never judged (lost tracks, cars that did not go round) are not
sent. Each infraction comes with one still image: the camera frame in which the car looked biggest while it
was on the ring, with its driven path in red and the legal path in green (roundwatch/visualization/snapshot.py).

The data have the same shape as the app's bundled sample (tools/make_app_sample.py):
    GET /api/state                 {"session", "version", "map", "roundabout", "compliance_results",
                                    "tracks", "infractions"}
    GET /api/snapshot/<id>.jpg     the infraction's image
    GET /api/frame/<n>.jpg         the latest frame of camera n (1 or 2): the live view's AR overlay, plus
                                   the paths of the infractors still in sight and of the vehicle the app
                                   selected. Header X-Boxes: [[id, x1, y1, x2, y2], ...] in that image's
                                   pixels, so the app can tell which car was tapped; X-Selected: its id
    GET /api/select?id=<id>        draw that vehicle's paths on the video (no id: none). One selection
                                   for everyone watching

Each vehicle that changed lanes also gets ``"blinker": {"result", "lane_changes", "changes"}`` in its
compliance result, from the blinker check (roundwatch/blinkers/checker.py, via ``add_blinker``): "not
signalled" if any lane change was not signalled, else "can't tell" if any could not be told, else
"signalled". A lane change confirmed after the vehicle was sent updates it.

The phone reaches the PC over USB with ``adb reverse tcp:8765 tcp:8765`` (the app's default address is
http://127.0.0.1:8765). By default the server only answers this PC (127.0.0.1), which is all USB needs; for
Wi-Fi it must listen on the network (``host="0.0.0.0"``), and then anyone on that network can read it:
there is no password and it is plain HTTP. It only serves the verdicts and images it holds in memory.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import box as rectangle

from roundwatch.blinkers.rule import CANNOT_TELL, NOT_SIGNALLED, SIGNALLED
from roundwatch.compliance.lane_map import LaneMap
from roundwatch.compliance.lane_rules import LaneRuleEngine
from roundwatch.perception.camera import PinholeCamera
from roundwatch.visualization.snapshot import GREEN, RED, draw_path, encode_jpeg, fully_visible, render_snapshot

BLUE = (255, 140, 0)  # BGR: path of a selected vehicle that has not broken the rule (as the live view's trail)

DEFAULT_PORT = 8765
MAP_HALF_SIZE = 90.0       # m of road kept around the centre for the app's top-down map
PATH_STEP = 5              # trajectory points kept: one in PATH_STEP
STREAM_SIZE = (640, 360)   # live video sent to the app, per camera
STREAM_EVERY = 2           # frames between video frames (10 per second at 20 FPS)
VERDICT_KEYS = ("is_compliant", "label", "citation", "confidence", "reason", "features")
SAMPLE_EVERY = 4           # frames between buffered camera frames
BUFFER_SECONDS = 30.0      # how far back the infraction image can be taken from


def is_final(label: str) -> bool:
    return label.startswith(("COMPLIANT", "INFRACTION"))


def blinker_summary(changes: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """One answer per vehicle from its lane changes (BlinkerVerdict.as_dict); None if it changed none."""
    answers = [change["blinker"] for change in changes]
    result = next((a for a in (NOT_SIGNALLED, CANNOT_TELL, SIGNALLED) if a in answers), None)
    if result is None:
        return None
    return {"result": result, "lane_changes": len(changes),
            "changes": [{"time_s": c["time_s"], "direction": c["direction"], "zone": c["zone"],
                         "blinker": c["blinker"]} for c in changes]}


def _polylines(shape) -> List[List[List[float]]]:
    parts = [p for p in getattr(shape, "geoms", [shape]) if not p.is_empty]
    parts = [p.exterior if p.geom_type == "Polygon" else p for p in parts if p.geom_type in ("Polygon", "LineString")]
    return [[[round(x, 2), round(y, 2)] for x, y in p.coords] for p in parts]


def describe_roundabout(lane_map: LaneMap, map_name: str, cameras: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """Lanes, lane lines, roads and camera positions (CAM 1 first) for the app's top-down map."""
    cx, cy = lane_map.centre
    area = rectangle(cx - MAP_HALF_SIZE, cy - MAP_HALF_SIZE, cx + MAP_HALF_SIZE, cy + MAP_HALF_SIZE)
    return {
        "map": map_name,
        "centre": [round(cx, 2), round(cy, 2)],
        "legs": [{"name": leg.name, "angle_deg": round(leg.angle_deg, 1)} for leg in lane_map.legs],
        "cameras": [[round(float(c[0]), 2), round(float(c[1]), 2)] for c in cameras],
        "lanes": [line for lane in lane_map.lanes for line in _polylines(lane.polygon.intersection(area))],
        "lines": [line for mark in lane_map.lines for line in _polylines(mark.line.intersection(area))],
    }


def vehicle_entry(track_id: int, verdict: Dict[str, Any], class_name: str,
                  trajectory: Sequence[Sequence[float]], fps: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(compliance_results entry, tracks entry), as the pipeline writes them. ``trajectory`` is [(x, y, t)]."""
    result = {key: verdict[key] for key in VERDICT_KEYS if key in verdict}
    points = list(trajectory[::PATH_STEP])
    if trajectory and (len(trajectory) - 1) % PATH_STEP:
        points.append(trajectory[-1])  # keep where the vehicle was last seen
    track = {
        "track_id": track_id,
        "class_name": class_name,
        "first_frame": int(round(trajectory[0][2] * fps)) if trajectory else 0,
        "last_frame": int(round(trajectory[-1][2] * fps)) if trajectory else 0,
        "trajectory_road": [[round(float(x), 2), round(float(y), 2), round(float(t), 2)] for x, y, t in points],
    }
    return result, track


class AppState:
    """What the app can fetch. Thread-safe: the live loop writes, the HTTP server reads."""

    def __init__(self, roundabout: Dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self.roundabout = roundabout
        self.version = 0
        self.results: Dict[str, Any] = {}
        self.tracks: Dict[str, Any] = {}
        self.infractions: Dict[str, Any] = {}
        self.snapshots: Dict[str, bytes] = {}
        self.frames: Dict[str, Tuple[bytes, str]] = {}
        self.selected: Optional[int] = None

    def add(self, track_id: int, result: Dict[str, Any], track: Dict[str, Any],
            legal_path: Optional[Sequence[Tuple[float, float]]] = None, snapshot: Optional[bytes] = None) -> None:
        key = str(track_id)
        with self._lock:
            self.results[key] = result
            self.tracks[key] = track
            if legal_path is not None:
                self.infractions[key] = {
                    "legal_path": [[round(float(x), 2), round(float(y), 2)] for x, y in legal_path],
                    "snapshot": snapshot is not None,
                }
            if snapshot is not None:
                self.snapshots[key] = snapshot
            self.version += 1

    def set_blinker(self, track_id: int, blinker: Dict[str, Any]) -> bool:
        """Update a vehicle already sent; False if it has not been."""
        key = str(track_id)
        with self._lock:
            if key not in self.results:
                return False
            self.results[key] = {**self.results[key], "blinker": blinker}
            self.version += 1
            return True

    def to_json(self) -> bytes:
        with self._lock:
            state = {"session": self.session, "version": self.version, "map": self.roundabout["map"],
                     "roundabout": self.roundabout, "compliance_results": self.results, "tracks": self.tracks,
                     "infractions": self.infractions}
            return json.dumps(state, ensure_ascii=False).encode("utf-8")

    def snapshot(self, key: str) -> Optional[bytes]:
        with self._lock:
            return self.snapshots.get(key)

    def set_frame(self, camera: int, jpeg: bytes, boxes: Sequence[Sequence[int]]) -> None:
        with self._lock:
            self.frames[str(camera)] = (jpeg, json.dumps(boxes))

    def frame(self, camera: str) -> Optional[Tuple[bytes, str]]:
        """(JPEG, its boxes as JSON)."""
        with self._lock:
            return self.frames.get(camera)


def serve(state: AppState, port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Serve ``state`` in a background thread; ``shutdown()`` the returned server to stop."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            if self.path.split("?")[0] == "/api/state":
                self._send(state.to_json(), "application/json; charset=utf-8")
            elif self.path.startswith("/api/snapshot/") and self.path.endswith(".jpg"):
                data = state.snapshot(self.path[len("/api/snapshot/"):-len(".jpg")])
                self._send(data, "image/jpeg") if data else self.send_error(404)
            elif self.path.startswith("/api/frame/") and self.path.endswith(".jpg"):
                frame = state.frame(self.path[len("/api/frame/"):-len(".jpg")])
                if frame is None:
                    self.send_error(404)
                else:
                    selected = state.selected
                    self._send(frame[0], "image/jpeg", {"X-Boxes": frame[1],
                                                        "X-Selected": "" if selected is None else str(selected)})
            elif self.path.startswith("/api/select"):
                value = parse_qs(urlparse(self.path).query).get("id", [""])[0]
                state.selected = int(value) if value.isdigit() else None
                self._send(b"{}", "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, content_type: str, headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(200)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:  # the live loop prints enough already
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="app-feed", daemon=True).start()
    return server


class LiveAppFeed:
    """Watches the live loop's tracks and verdicts and publishes each vehicle once its verdict is final.

    Keeps the last BUFFER_SECONDS of both cameras (JPEG, one frame in SAMPLE_EVERY) and, per track, where
    its box was while it was on the ring, to make the infraction image after the car has left.
    """

    def __init__(self, rules: LaneRuleEngine, map_name: str, cameras: Dict[int, PinholeCamera],
                 camera_positions: Sequence[Sequence[float]], fps: float, port: int = DEFAULT_PORT,
                 host: str = "127.0.0.1") -> None:
        self.rules = rules
        self.cameras = cameras  # camera number (1 = south, 2 = north) -> camera at the frame size
        self.fps = fps
        self.state = AppState(describe_roundabout(rules.lane_map, map_name, camera_positions))
        self.server = serve(self.state, port, host) if port else None
        self._frames: Deque[Tuple[int, Dict[int, bytes]]] = deque(maxlen=int(BUFFER_SECONDS * fps / SAMPLE_EVERY))
        self._on_ring: Dict[int, List[Tuple[int, int, Tuple[float, ...]]]] = {}
        self._class: Dict[int, str] = {}
        self._published: set = set()
        self._frame_size = (720, 1280)
        self._legal: Dict[int, List[Tuple[float, float]]] = {}
        self._lane_changes: Dict[int, List[Dict[str, Any]]] = {}

    def add_blinker(self, change: Dict[str, Any]) -> None:
        """One lane change and its blinker answer (``BlinkerVerdict.as_dict``), whenever it is known."""
        tid = change["vehicle_id"]
        self._lane_changes.setdefault(tid, []).append(change)
        if tid in self._published:
            self.state.set_blinker(tid, blinker_summary(self._lane_changes[tid]))

    def update(self, step: int, frames: Dict[int, np.ndarray], active_tracks: Sequence[Dict[str, Any]],
               compliance_results: Dict[int, Dict[str, Any]], trajectories: Dict[int, Sequence[Sequence[float]]],
               ) -> None:
        """Call once per frame, after the verdicts. ``frames`` are the raw camera images, by camera number;
        ``active_tracks`` the fused tracks (``road``, ``active_s``/``active_n`` boxes, ``class_name``)."""
        if step % SAMPLE_EVERY == 0:
            self._frames.append((step, {cam: encode_jpeg(image, 80) for cam, image in frames.items()}))
            self._frame_size = next(iter(frames.values())).shape[:2]
            for trk in active_tracks:
                if self.rules.lane_map.locate(*trk["road"][:2]).zone != "ring":
                    continue
                for cam, key in ((1, "active_s"), (2, "active_n")):
                    if trk.get(key) is not None:
                        self._on_ring.setdefault(trk["id"], []).append((step, cam, tuple(trk[key])))
        for trk in active_tracks:
            self._class[trk["id"]] = trk.get("class_name", "car")

        for tid, verdict in compliance_results.items():
            if tid in self._published or not is_final(verdict["label"]):
                continue
            self._published.add(tid)
            self.publish(tid, verdict, trajectories.get(tid, []))

    def publish(self, tid: int, verdict: Dict[str, Any], trajectory: Sequence[Sequence[float]]) -> None:
        result, track = vehicle_entry(tid, verdict, self._class.get(tid, "car"), trajectory, self.fps)
        blinker = blinker_summary(self._lane_changes.get(tid, []))
        if blinker is not None:
            result["blinker"] = blinker
        if not verdict["label"].startswith("INFRACTION"):
            self.state.add(tid, result, track)
            return
        features = verdict["features"]
        legal = self.rules.legal_path(features["entry_leg"], features["exit_leg"])
        snapshot = self._snapshot(tid, [(p[0], p[1]) for p in trajectory], legal)
        self.state.add(tid, result, track, legal, snapshot)
        print(f"[app feed] vehicle {tid}: {verdict['label']} (entry {features['entry_leg']}, "
              f"exit {features['exit_number']})")

    def _snapshot(self, tid: int, driven: Sequence[Tuple[float, float]],
                  legal: Sequence[Tuple[float, float]]) -> Optional[bytes]:
        frames = dict(self._frames)
        seen = [obs for obs in self._on_ring.pop(tid, []) if obs[0] in frames]
        if not seen:
            return None
        height, width = self._frame_size
        # The whole car first, then the biggest one
        step, cam, box = max(seen, key=lambda o: (fully_visible(o[2], width, height),
                                                  (o[2][2] - o[2][0]) * (o[2][3] - o[2][1])))
        image = cv2.imdecode(np.frombuffer(frames[step][cam], np.uint8), cv2.IMREAD_COLOR)
        return encode_jpeg(render_snapshot(image, self.cameras[cam], driven, legal, box, cam))

    def stream(self, step: int, annotated: Dict[int, np.ndarray], active_tracks: Sequence[Dict[str, Any]],
               compliance_results: Dict[int, Dict[str, Any]], trajectories: Dict[int, Sequence[Sequence[float]]],
               ) -> None:
        """Call once per frame with the live view's annotated panes, by camera number: keeps the latest
        frame of each camera for the app's live video, with the paths of the infractors still in sight and
        of the vehicle the app selected, and where each vehicle is in it."""
        if self.server is None or step % STREAM_EVERY:
            return
        selected = self.state.selected
        drawn = [trk["id"] for trk in active_tracks if trk["id"] == selected
                 or compliance_results.get(trk["id"], {}).get("label", "").startswith("INFRACTION")]
        for cam, image in annotated.items():
            frame = image.copy()
            for tid in drawn:
                verdict = compliance_results.get(tid, {})
                legal = self._legal_path(tid, verdict)
                if legal:
                    draw_path(frame, self.cameras[cam], legal, GREEN, 6)
                colour = RED if verdict.get("label", "").startswith("INFRACTION") else BLUE
                draw_path(frame, self.cameras[cam], [(p[0], p[1]) for p in trajectories.get(tid, [])], colour, 4)
            scale = STREAM_SIZE[0] / frame.shape[1]
            key = "active_s" if cam == 1 else "active_n"
            boxes = [[trk["id"], *(int(round(v * scale)) for v in trk[key][:4])]
                     for trk in active_tracks if trk.get(key) is not None]
            small = cv2.resize(frame, STREAM_SIZE, interpolation=cv2.INTER_AREA)
            self.state.set_frame(cam, encode_jpeg(small, 70), boxes)

    def _legal_path(self, tid: int, verdict: Dict[str, Any]) -> List[Tuple[float, float]]:
        """The legal path once entry and exit are known (an exit is only known once the car takes it)."""
        features = verdict.get("features", {})
        if not features.get("entry_leg") or not features.get("exit_leg"):
            return []
        if tid not in self._legal:
            self._legal[tid] = self.rules.legal_path(features["entry_leg"], features["exit_leg"])
        return self._legal[tid]

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
