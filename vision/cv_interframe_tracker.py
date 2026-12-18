"""Inter-frame CV bridge: camera shift estimation + tight-ROI box tracking.

YOLO runs on sparse keyframes; between keyframes the world still moves because
the camera follows the character. This module estimates the global camera delta
and re-anchors tracked boxes with small template matches, so combat keeps a
smooth >=30 FPS view of targets without extra GPU work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

from .yolo_detector import Detection


@dataclass(frozen=True)
class CameraShift:
    dx: float = 0.0
    dy: float = 0.0
    response: float = 0.0

    @property
    def magnitude(self) -> float:
        return math.hypot(self.dx, self.dy)


def estimate_camera_shift(prev_gray, curr_gray, *, max_size: int = 320) -> CameraShift:
    """Phase-correlation estimate of the global camera delta (pixels)."""
    if cv2 is None or prev_gray is None or curr_gray is None:
        return CameraShift()
    if prev_gray.shape != curr_gray.shape or prev_gray.size == 0:
        return CameraShift()
    try:
        prev = prev_gray
        curr = curr_gray
        scale = 1.0
        height, width = prev.shape[:2]
        longest = max(height, width)
        if longest > max_size:
            scale = max_size / float(longest)
            size = (max(8, int(width * scale)), max(8, int(height * scale)))
            prev = cv2.resize(prev, size, interpolation=cv2.INTER_AREA)
            curr = cv2.resize(curr, size, interpolation=cv2.INTER_AREA)
        shift, response = cv2.phaseCorrelate(np.float32(prev), np.float32(curr))
        if not np.isfinite(shift[0]) or not np.isfinite(shift[1]):
            return CameraShift()
        return CameraShift(dx=shift[0] / max(scale, 1e-3), dy=shift[1] / max(scale, 1e-3), response=float(response))
    except cv2.error:
        return CameraShift()


@dataclass
class Track:
    cls_id: int
    cls_name: str
    conf: float
    box: tuple[float, float, float, float]
    template: Optional[np.ndarray] = None
    misses: int = 0
    age: int = 0
    score: float = 1.0

    def prediction(self) -> Detection:
        x1, y1, x2, y2 = self.box
        return Detection(self.cls_id, self.cls_name, self.conf, x1, y1, x2, y2)

    def shift(self, dx: float, dy: float, bounds: tuple[int, int]) -> None:
        x1, y1, x2, y2 = self.box
        width, height = bounds
        x1 = min(max(x1 + dx, 0.0), max(0.0, width - 1.0))
        x2 = min(max(x2 + dx, 1.0), float(width))
        y1 = min(max(y1 + dy, 0.0), max(0.0, height - 1.0))
        y2 = min(max(y2 + dy, 1.0), float(height))
        if x2 <= x1 or y2 <= y1:
            self.misses += 1
            return
        self.box = (x1, y1, x2, y2)


class InterframeTracker:
    """Keeps YOLO boxes alive between keyframes using local template matching."""

    def __init__(
        self,
        *,
        match_threshold: float = 0.55,
        search_pad: int = 10,
        max_misses: int = 8,
        min_box_px: float = 6.0,
    ) -> None:
        self.match_threshold = float(match_threshold)
        self.search_pad = int(search_pad)
        self.max_misses = int(max_misses)
        self.min_box_px = float(min_box_px)
        self.tracks: list[Track] = []
        self.updates = 0
        self.matches = 0

    # -- ingest ------------------------------------------------------------
    def reset(self, detections: Sequence[Detection], frame=None) -> None:
        self.tracks = [self._make_track(det, frame) for det in detections]

    def _make_track(self, detection: Detection, frame) -> Track:
        track = Track(
            cls_id=detection.cls_id,
            cls_name=detection.cls_name,
            conf=detection.conf,
            box=(detection.x1, detection.y1, detection.x2, detection.y2),
        )
        track.template = self._extract(frame, track.box)
        return track

    def _extract(self, frame, box) -> Optional[np.ndarray]:
        if frame is None or cv2 is None:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, min(x1, width - 2)), max(0, min(y1, height - 2))
        x2, y2 = max(x1 + 1, min(x2, width)), max(y1 + 1, min(y2, height))
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        return gray.copy()

    # -- per-frame update ---------------------------------------------------
    def update(self, frame, camera: CameraShift, detections: Optional[Sequence[Detection]] = None) -> list[Detection]:
        if frame is None:
            return []
        height, width = frame.shape[:2]
        self.updates += 1
        for track in self.tracks:
            track.age += 1
            track.shift(camera.dx, camera.dy, (width, height))
            self._reanchor(frame, track)
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        if detections is not None:
            self._merge(detections, frame)
        return self.current()

    def _reanchor(self, frame, track: Track) -> None:
        template = track.template
        if template is None or cv2 is None or template.size == 0:
            return
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = track.box
        pad = self.search_pad
        sx1 = max(0, int(x1) - pad)
        sy1 = max(0, int(y1) - pad)
        sx2 = min(width, int(x2) + pad)
        sy2 = min(height, int(y2) + pad)
        if sx2 - sx1 < 3 or sy2 - sy1 < 3:
            return
        search = frame[sy1:sy2, sx1:sx2]
        search_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY) if search.ndim == 3 else search
        th, tw = template.shape[:2]
        if template.shape[0] > search_gray.shape[0] or template.shape[1] > search_gray.shape[1]:
            return
        try:
            result = cv2.matchTemplate(search_gray, template, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            return
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        track.score = float(max_val)
        if max_val >= self.match_threshold:
            self.matches += 1
            track.misses = 0
            track.box = (float(sx1 + max_loc[0]), float(sy1 + max_loc[1]),
                         float(sx1 + max_loc[0] + tw), float(sy1 + max_loc[1] + th))
            extracted = self._extract(frame, track.box)
            track.template = extracted if extracted is not None else track.template
        else:
            track.misses += 1

    def _merge(self, detections: Sequence[Detection], frame) -> None:
        used: set[int] = set()
        new_tracks: list[Track] = []
        for detection in detections:
            best_index = -1
            best_score = 0.0
            for index, track in enumerate(self.tracks):
                if index in used or track.cls_id != detection.cls_id:
                    continue
                score = self._box_overlap(track.box, detection)
                if score > best_score:
                    best_score, best_index = score, index
            if best_index >= 0 and best_score >= 0.15:
                used.add(best_index)
                track = self.tracks[best_index]
                track.box = (detection.x1, detection.y1, detection.x2, detection.y2)
                track.conf = detection.conf
                track.misses = 0
                extracted = self._extract(frame, track.box)
                track.template = extracted if extracted is not None else track.template
                new_tracks.append(track)
            else:
                new_tracks.append(self._make_track(detection, frame))
        # Keep unmatched-but-fresh tracks alive briefly (occlusion / motion blur).
        for index, track in enumerate(self.tracks):
            if index not in used and track.misses <= self.max_misses and track.template is not None:
                new_tracks.append(track)
        self.tracks = new_tracks

    @staticmethod
    def _box_overlap(box, detection: Detection) -> float:
        x1, y1, x2, y2 = box
        ix1, iy1 = max(x1, detection.x1), max(y1, detection.y1)
        ix2, iy2 = min(x2, detection.x2), min(y2, detection.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        return inter / area

    def current(self) -> list[Detection]:
        out: list[Detection] = []
        for track in self.tracks:
            # Emit a box even when the last reanchor missed by a little; the
            # track is still alive (misses <= max_misses). Dropping it the
            # moment it hiccuped made combat see 0 mobs despite 7+ live
            # tracks, which starved the whole fight loop.
            if track.misses > self.max_misses:
                continue
            detection = track.prediction()
            if detection.width < self.min_box_px or detection.height < self.min_box_px:
                continue
            out.append(detection)
        return out

    def stats_dict(self) -> dict:
        detail = []
        for t in self.tracks[:6]:
            detail.append(
                {
                    "cls": t.cls_name,
                    "misses": t.misses,
                    "w": round(t.box[2] - t.box[0], 1),
                    "h": round(t.box[3] - t.box[1], 1),
                    "score": round(t.score, 2),
                }
            )
        return {
            "tracks": len(self.tracks),
            "updates": self.updates,
            "matches": self.matches,
            "min_box_px": self.min_box_px,
            "max_misses": self.max_misses,
            "detail": detail,
        }
