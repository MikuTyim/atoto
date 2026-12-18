"""Hybrid vision pipeline: async YOLO keyframes + per-frame CV bridging.

Design constraints (SKILL.md Phase 4):
  * YOLO never runs on the calling thread — a single worker thread owns it and
    only the newest keyframe is kept (latest wins, no queue growth);
  * every ``step`` is cheap (phase correlation + template re-anchoring) so the
    caller can sustain >= 30 FPS;
  * minimap and HUD rectangles are excluded from monster inference;
  * dying mobs / drops / player pose classes stay separate so single-target
    casts never chase a death animation.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

from .cv_interframe_tracker import CameraShift, InterframeTracker, estimate_camera_shift
from .yolo_detector import Detection, YoloDetector

# This deployment's YOLO model emits the green slimes as player_* classes, so
# those are attack mobs here (not the local player). The local player anchor is
# instead derived from the minimap yellow dot, so PLAYER_CLASSES stays empty.
MOB_CLASSES = ("mob", "player_left", "player_center", "player_right")
DYING_CLASSES = ("mob_dying",)
DROP_CLASSES = ("drop",)
PLAYER_CLASSES = ()

_COLORS = {
    "mob": (60, 200, 255),
    "mob_dying": (120, 120, 120),
    "drop": (90, 230, 120),
    "player_left": (255, 120, 200),
    "player_center": (255, 120, 200),
    "player_right": (255, 120, 200),
}


@dataclass(frozen=True)
class VisionSnapshot:
    detections: tuple[Detection, ...] = ()
    mobs: tuple[Detection, ...] = ()
    player_box: Optional[tuple[float, float, float, float]] = None
    camera: CameraShift = field(default_factory=CameraShift)
    fps: float = 0.0
    keyframes: int = 0
    yolo_age_ms: float = 0.0
    timestamp: float = 0.0

    def as_dict(self) -> dict:
        return {
            "count": len(self.detections),
            "mobs": len(self.mobs),
            "fps": round(self.fps, 1),
            "keyframes": self.keyframes,
            "yolo_age_ms": round(self.yolo_age_ms, 1),
            "camera": [round(self.camera.dx, 1), round(self.camera.dy, 1)],
            "boxes": [d.as_dict() for d in self.detections[:24]],
        }


class HybridPipeline:
    """Async keyframe YOLO plus synchronous inter-frame tracking."""

    def __init__(
        self,
        detector: YoloDetector,
        *,
        target_fps: float = 30.0,
        keyframe_stride: int = 3,
        exclude_rects: Iterable[tuple[float, float, float, float]] = (),
        show_box_labels: bool = True,
        tracker: Optional[InterframeTracker] = None,
    ) -> None:
        self.detector = detector
        self.target_fps = float(target_fps)
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.show_box_labels = bool(show_box_labels)
        self.tracker = tracker or InterframeTracker()
        self.detector.set_exclude_rects(exclude_rects)

        self._prev_gray = None
        self._frame_count = 0
        self._keyframes = 0
        self._result_seq = 0
        self._applied_seq = 0
        self._result: list[Detection] = []
        self._result_at = 0.0
        self._snapshot = VisionSnapshot()
        self._lock = threading.Lock()
        self._pending_frame = None
        self._pending_at = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._last_submit_at = 0.0
        self._step_times: list[float] = []
        self._paused = threading.Event()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._worker is not None:
            return
        self._worker = threading.Thread(target=self._worker_loop, name="vision-yolo", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout=1.0)

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def set_target_fps(self, fps: float) -> None:
        self.target_fps = max(1.0, float(fps))

    def set_keyframe_stride(self, stride: int) -> None:
        self.keyframe_stride = max(1, int(stride))

    def set_show_box_labels(self, show: bool) -> None:
        self.show_box_labels = bool(show)

    # -- yolo worker -------------------------------------------------------
    def _worker_loop(self) -> None:
        self.detector.load()
        try:
            self.detector.warmup(1)
        except Exception:
            pass
        while not self._stop.is_set():
            if not self._wake.wait(0.2):
                continue
            self._wake.clear()
            with self._lock:
                frame, self._pending_frame = self._pending_frame, None
                submitted_at = self._pending_at
            if frame is None:
                continue
            detections = self.detector.detect(frame)
            with self._lock:
                self._result = list(detections)
                self._result_at = submitted_at
                self._result_seq += 1
                self._keyframes += 1

    def submit_keyframe(self, frame, now: float) -> None:
        if self._paused.is_set() or frame is None:
            return
        with self._lock:
            self._pending_frame = frame.copy()
            self._pending_at = now
        self._wake.set()

    # -- per-frame step ----------------------------------------------------
    def step(self, frame, now: Optional[float] = None) -> VisionSnapshot:
        if frame is None:
            return self._snapshot
        now = time.monotonic() if now is None else float(now)
        if self._paused.is_set():
            return self._snapshot
        self._frame_count += 1
        gray = self._prepare_gray(frame)
        camera = estimate_camera_shift(self._prev_gray, gray) if self._prev_gray is not None else CameraShift()
        self._prev_gray = gray

        if self._should_submit(now):
            self.submit_keyframe(frame, now)

        new_detections: Optional[list[Detection]] = None
        with self._lock:
            if self._result_seq != self._applied_seq:
                new_detections = list(self._result)
                self._applied_seq = self._result_seq
        if new_detections is not None:
            self.tracker.reset(new_detections, frame)

        detections = self.tracker.update(frame, camera)
        mobs = tuple(d for d in detections if d.cls_name in MOB_CLASSES)
        player = next((d for d in detections if d.cls_name in PLAYER_CLASSES), None)
        self._note_frame_time(now)
        snapshot = VisionSnapshot(
            detections=tuple(detections),
            mobs=mobs,
            player_box=(player.x1, player.y1, player.x2, player.y2) if player else None,
            camera=camera,
            fps=self._fps(now),
            keyframes=self._keyframes,
            yolo_age_ms=max(0.0, (now - self._result_at) * 1000.0) if self._result_at else 0.0,
            timestamp=now,
        )
        self._snapshot = snapshot
        return snapshot

    def _prepare_gray(self, frame):
        if cv2 is None:
            return None
        height, width = frame.shape[:2]
        scale = 320.0 / max(height, width, 1)
        small = cv2.resize(frame, (max(8, int(width * scale)), max(8, int(height * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        return gray

    def _should_submit(self, now: float) -> bool:
        if self._frame_count % self.keyframe_stride != 0:
            return False
        min_interval = 1.0 / max(self.target_fps, 1.0)
        if now - self._last_submit_at < min_interval:
            return False
        self._last_submit_at = now
        return True

    def _note_frame_time(self, now: float) -> None:
        times = self._step_times
        times.append(now)
        horizon = now - 1.0
        while times and times[0] < horizon:
            times.pop(0)

    def _fps(self, now: float) -> float:
        times = self._step_times
        if len(times) < 2:
            return 0.0
        span = max(times[-1] - times[0], 1e-6)
        return (len(times) - 1) / span

    @property
    def latest(self) -> VisionSnapshot:
        return self._snapshot

    # -- overlay -----------------------------------------------------------
    def draw(self, frame, snapshot: Optional[VisionSnapshot] = None):
        return draw_overlay(frame, snapshot or self._snapshot, show_labels=self.show_box_labels)

    def stats_dict(self) -> dict:
        payload = self.detector.stats_dict()
        payload.update(
            {
                "target_fps": self.target_fps,
                "keyframe_stride": self.keyframe_stride,
                "frames": self._frame_count,
                "keyframes": self._keyframes,
                "show_box_labels": self.show_box_labels,
                "tracker": self.tracker.stats_dict(),
                "paused": self._paused.is_set(),
                "snapshot_detections": len(self._snapshot.detections),
                "snapshot_mobs": len(self._snapshot.mobs),
            }
        )
        return payload


def draw_overlay(frame, snapshot: VisionSnapshot, *, show_labels: bool = True):
    """Draw detection boxes + a one-line HUD onto a BGR frame (in place)."""
    if frame is None or cv2 is None:
        return frame
    for detection in snapshot.detections:
        color = _COLORS.get(detection.cls_name, (200, 200, 200))
        p1 = (int(detection.x1), int(detection.y1))
        p2 = (int(detection.x2), int(detection.y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        if show_labels:
            label = f"{detection.cls_name} {detection.conf:.2f}"
            cv2.putText(frame, label, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    hud = f"mobs {len(snapshot.mobs)}  fps {snapshot.fps:.0f}  kf {snapshot.keyframes}  cam {snapshot.camera.dx:+.0f},{snapshot.camera.dy:+.0f}"
    cv2.putText(frame, hud, (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 180), 1, cv2.LINE_AA)
    return frame
