"""Visual facing estimator independent of the locator source.

Three weak signals are fused with hysteresis so a wrong-facing single-target
attack stays rare even right after turns or knockbacks:

  * YOLO directional pose classes (``player_left`` / ``player_center`` /
    ``player_right``);
  * mirrored HOG template comparison of the player patch;
  * recent horizontal motion sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

from .yolo_detector import Detection

FACING_LEFT = "left"
FACING_RIGHT = "right"
FACING_CENTER = "center"

_POSE_VOTES = {"player_left": -1.0, "player_right": 1.0, "player_center": 0.0}


@dataclass(frozen=True)
class FacingResult:
    facing: str = FACING_RIGHT
    direction: int = 1
    confidence: float = 0.0
    signals: tuple[tuple[str, float], ...] = ()
    switched: bool = False

    def as_dict(self) -> dict:
        return {
            "facing": self.facing,
            "confidence": round(self.confidence, 3),
            "signals": {name: round(value, 3) for name, value in self.signals},
        }


class FacingDetector:
    """Multi-signal facing with a frame-count hysteresis."""

    def __init__(
        self,
        *,
        mode: str = "hybrid",
        hysteresis_frames: int = 3,
        min_conf: float = 0.55,
        patch_size: tuple[int, int] = (48, 64),
    ) -> None:
        self.mode = mode
        self.hysteresis_frames = max(1, int(hysteresis_frames))
        self.min_conf = float(min_conf)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self._facing = FACING_RIGHT
        self._candidate = FACING_RIGHT
        self._streak = 0
        self._hog = cv2.HOGDescriptor() if cv2 is not None else None
        self._templates: dict[str, np.ndarray] = {}
        self.result = FacingResult()

    # -- templates ---------------------------------------------------------
    def set_templates(self, left, right) -> None:
        """Install mirrored reference descriptors (optional, from calibration)."""
        if left is not None:
            self._templates[FACING_LEFT] = np.asarray(left, dtype=np.float32).ravel()
        if right is not None:
            self._templates[FACING_RIGHT] = np.asarray(right, dtype=np.float32).ravel()

    # -- ingest ------------------------------------------------------------
    def update(
        self,
        *,
        now: float = 0.0,
        frame=None,
        player_box: Optional[Sequence[float]] = None,
        motion_dx: float = 0.0,
        detections: Iterable[Detection] = (),
    ) -> FacingResult:
        signals: list[tuple[str, float]] = []

        pose_vote, pose_weight = self._pose_signal(detections)
        if pose_weight > 0:
            signals.append(("pose", pose_vote * pose_weight))

        hog_vote, hog_weight = self._hog_signal(frame, player_box)
        if hog_weight > 0:
            signals.append(("hog", hog_vote * hog_weight))

        if abs(motion_dx) >= 0.75:
            signals.append(("motion", 1.0 if motion_dx > 0 else -1.0))

        total = sum(value for _, value in signals)
        weight = sum(abs(value) for _, value in signals)
        score = 0.0 if weight <= 0 else total / weight
        confidence = min(1.0, abs(score) * (0.5 + 0.5 * min(1.0, weight / 2.0)))

        candidate = self._facing
        if abs(score) >= self.min_conf * 0.5:
            candidate = FACING_RIGHT if score > 0 else FACING_LEFT

        switched = False
        if candidate != self._candidate:
            self._candidate = candidate
            self._streak = 1
        else:
            self._streak += 1
        if candidate != self._facing and self._streak >= self.hysteresis_frames:
            self._facing = candidate
            switched = True
        if candidate == FACING_CENTER:
            self._candidate = self._facing

        self.result = FacingResult(
            facing=self._facing,
            direction=1 if self._facing == FACING_RIGHT else -1,
            confidence=confidence,
            signals=tuple(signals),
            switched=switched,
        )
        return self.result

    # -- signals -----------------------------------------------------------
    def _pose_signal(self, detections: Iterable[Detection]) -> tuple[float, float]:
        votes: list[float] = []
        for detection in detections or ():
            vote = _POSE_VOTES.get(detection.cls_name)
            if vote is not None:
                votes.append(vote * max(0.2, detection.conf))
        if not votes:
            return 0.0, 0.0
        mean = sum(votes) / len(votes)
        return (1.0 if mean > 0 else -1.0 if mean < 0 else 0.0), min(1.0, abs(mean))

    def _hog_signal(self, frame, player_box: Optional[Sequence[float]]) -> tuple[float, float]:
        if self._hog is None or frame is None or player_box is None or not self._templates:
            return 0.0, 0.0
        patch = self._crop(frame, player_box)
        if patch is None:
            return 0.0, 0.0
        descriptor = self._describe(patch)
        if descriptor is None:
            return 0.0, 0.0
        best_name, best_score = "", -1.0
        for name, template in self._templates.items():
            if template.shape != descriptor.shape:
                continue
            score = float(np.dot(template, descriptor) / (np.linalg.norm(template) * np.linalg.norm(descriptor) + 1e-6))
            if score > best_score:
                best_name, best_score = name, score
        if not best_name:
            return 0.0, 0.0
        weight = max(0.0, min(1.0, (best_score + 0.2)) * 0.8)
        return (1.0 if best_name == FACING_RIGHT else -1.0), weight

    def _crop(self, frame, box: Sequence[float]):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        return frame[y1:y2, x1:x2]

    def _describe(self, patch) -> Optional[np.ndarray]:
        if cv2 is None:
            return None
        try:
            resized = cv2.resize(patch, self.patch_size, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
            descriptor = self._hog.compute(gray).astype(np.float32)
            norm = np.linalg.norm(descriptor)
            return descriptor / norm if norm > 1e-6 else descriptor
        except cv2.error:
            return None

    def stats_dict(self) -> dict:
        return {
            "facing": self._facing,
            "confidence": round(self.result.confidence, 3),
            "mode": self.mode,
            "hysteresis_frames": self.hysteresis_frames,
            "templates": sorted(self._templates),
        }
