"""10 Hz status bar reader with decoupled OCR fallback and EXP/h tracking.

The fast path is a pure HSV measurement of the HP/MP/EXP bar fill widths, which
costs microseconds and cannot lag the combat loop. Exact denominators and EXP
integers arrive from the isolated OCR worker at a much lower rate (0.5-1 Hz),
with outlier rejection for digit-insertion glitches.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

_HP_RANGES = (((0, 110, 80), (12, 255, 255)), ((168, 110, 80), (180, 255, 255)))
_MP_RANGES = (((100, 90, 70), (130, 255, 255)),)
_EXP_RANGES = (((18, 80, 90), (45, 255, 255)),)

_HP_RE = re.compile(r"(?:HP|Hp|hp)\D{0,4}(\d{1,7})\s*/\s*(\d{1,7})")
_MP_RE = re.compile(r"(?:MP|Mp|mp)\D{0,4}(\d{1,7})\s*/\s*(\d{1,7})")
_EXP_RE = re.compile(r"(?:EXP|Exp|exp)\D{0,4}(\d{1,10})\s*/\s*(\d{1,10})")


@dataclass(frozen=True)
class StatusBarConfig:
    roi: tuple[float, float, float, float] = (0.0, 0.93, 1.0, 0.07)
    auto_detect: bool = True
    hp_max_px: float = 0.0
    mp_max_px: float = 0.0
    exp_max_px: float = 0.0
    read_hz: float = 10.0
    ocr_interval_sec: float = 10.0
    exp_window_sec: float = 600.0
    # Hunt acceptance baseline (EXP/h target). Zero disables the verdict.
    target_exp_h: float = 0.0
    theoretical_exp_h: float = 0.0
    session_minutes: float = 15.0
    bars: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "StatusBarConfig":
        payload = payload or {}
        roi_raw = payload.get("roi") or {}
        if isinstance(roi_raw, dict):
            roi = (
                float(roi_raw.get("nx", 0.0) or 0.0),
                float(roi_raw.get("ny", 0.93) or 0.0),
                float(roi_raw.get("nw", 1.0) or 0.0),
                float(roi_raw.get("nh", 0.07) or 0.0),
            )
        else:
            roi = tuple(float(v or 0.0) for v in list(roi_raw)[:4])  # type: ignore[assignment]
        maxes = payload.get("bar_max_px") or {}
        return cls(
            roi=roi,  # type: ignore[arg-type]
            auto_detect=bool(payload.get("auto_detect", True)),
            hp_max_px=float(maxes.get("hp", 0) or 0),
            mp_max_px=float(maxes.get("mp", 0) or 0),
            exp_max_px=float(maxes.get("exp", 0) or 0),
            read_hz=float(payload.get("read_hz", 10) or 10),
            ocr_interval_sec=float(payload.get("ocr_interval_sec", 10) or 10),
            exp_window_sec=float(payload.get("exp_window_sec", 600) or 600),
            target_exp_h=float(payload.get("target_exp_h", 0) or 0),
            theoretical_exp_h=float(payload.get("theoretical_exp_h", 0) or 0),
            session_minutes=float(payload.get("session_minutes", 15) or 15),
            bars=payload.get("bars") or {},
        )


@dataclass(frozen=True)
class StatusSnapshot:
    hp_pct: float = 0.0
    mp_pct: float = 0.0
    exp_pct: float = 0.0
    hp: int = 0
    hp_max: int = 0
    mp: int = 0
    mp_max: int = 0
    exp_total: int = 0
    exp_per_hour: float = 0.0
    exp_per_min: float = 0.0
    valid: bool = False
    timestamp: float = 0.0

    def as_dict(self) -> dict:
        return {
            "hp_pct": round(self.hp_pct, 3),
            "mp_pct": round(self.mp_pct, 3),
            "exp_pct": round(self.exp_pct, 3),
            "hp": self.hp,
            "hp_max": self.hp_max,
            "mp": self.mp,
            "mp_max": self.mp_max,
            "exp_total": self.exp_total,
            "exp_per_hour": round(self.exp_per_hour, 1),
            "exp_per_min": round(self.exp_per_min, 1),
            "valid": self.valid,
        }


def _measure_ratio(region, ranges, *, expected_px: float = 0.0) -> tuple[float, int]:
    """Fraction of bar columns painted with the bar colour."""
    if region is None or getattr(region, "size", 0) == 0 or cv2 is None:
        return 0.0, 0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV) if region.ndim == 3 else None
    if hsv is None:
        return 0.0, 0
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    if mask.size == 0:
        return 0.0, 0
    columns = mask.any(axis=0)
    filled = int(columns.sum())
    total = int(round(expected_px)) if expected_px > 0 else int(columns.size)
    total = max(1, total)
    return min(1.0, filled / float(total)), filled


def _pick_range(roi, key: str, default: tuple[float, float, float, float]):
    if isinstance(roi, dict):
        value = roi.get(key)
        if isinstance(value, dict):
            return (
                float(value.get("nx", default[0])),
                float(value.get("ny", default[1])),
                float(value.get("nw", default[2])),
                float(value.get("nh", default[3])),
            )
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            return tuple(float(v) for v in value[:4])  # type: ignore[return-value]
    return default


class StatusBarReader:
    """Fast HSV bars + slow OCR reconciliation + rolling EXP rates."""

    def __init__(self, config: StatusBarConfig, ocr=None) -> None:
        self.config = config
        self.ocr = ocr
        self._snapshot = StatusSnapshot()
        self._hp_history: deque[int] = deque(maxlen=8)
        self._mp_history: deque[int] = deque(maxlen=8)
        self._exp_history: deque[tuple[float, int]] = deque()
        self._last_ocr_at = 0.0
        self._last_max_calibration_at = 0.0
        self._hp_max_px = float(config.hp_max_px or 0.0)
        self._mp_max_px = float(config.mp_max_px or 0.0)
        self._exp_max_px = float(config.exp_max_px or 0.0)
        self._hp_max = 0
        self._mp_max = 0
        self._exp_total = 0
        self.reads = 0

    # -- regions -----------------------------------------------------------
    def _region(self, frame, box):
        height, width = frame.shape[:2]
        nx, ny, nw, nh = box
        x = int(min(max(nx * width, 0.0), max(0.0, width - 1)))
        y = int(min(max(ny * height, 0.0), max(0.0, height - 1)))
        w = max(1, int(min(nw * width, width - x)))
        h = max(1, int(min(nh * height, height - y)))
        return frame[y : y + h, x : x + w], (x, y, w, h)

    def _bar_boxes(self) -> dict[str, tuple[float, float, float, float]]:
        base_x, base_y, base_w, base_h = self.config.roi
        defaults = {
            "hp": (0.06, 0.05, 0.16, 0.28),
            "mp": (0.06, 0.34, 0.16, 0.28),
            "exp": (0.06, 0.72, 0.60, 0.22),
        }
        boxes = {}
        for key, default in defaults.items():
            rel = _pick_range(self.config.bars, key, default)
            boxes[key] = (
                base_x + rel[0] * base_w,
                base_y + rel[1] * base_h,
                max(1e-4, rel[2] * base_w),
                max(1e-4, rel[3] * base_h),
            )
        return boxes

    # -- update ------------------------------------------------------------
    def update(self, frame, now: Optional[float] = None) -> StatusSnapshot:
        now = time.monotonic() if now is None else float(now)
        if frame is None or cv2 is None:
            return self._snapshot
        boxes = self._bar_boxes()
        hp_region, _ = self._region(frame, boxes["hp"])
        mp_region, _ = self._region(frame, boxes["mp"])
        exp_region, _ = self._region(frame, boxes["exp"])

        hp_pct, hp_px = _measure_ratio(hp_region, _HP_RANGES, expected_px=self._hp_max_px)
        mp_pct, mp_px = _measure_ratio(mp_region, _MP_RANGES, expected_px=self._mp_max_px)
        exp_pct, exp_px = _measure_ratio(exp_region, _EXP_RANGES, expected_px=self._exp_max_px)
        self._calibrate(hp_px, mp_px, exp_px)

        self._maybe_ocr(frame, boxes, now)
        self._consume_ocr()

        hp = int(round(hp_pct * self._hp_max)) if self._hp_max else 0
        mp = int(round(mp_pct * self._mp_max)) if self._mp_max else 0
        per_hour, per_min = self._exp_rates(now)
        self.reads += 1
        self._snapshot = StatusSnapshot(
            hp_pct=hp_pct,
            mp_pct=mp_pct,
            exp_pct=exp_pct,
            hp=hp,
            hp_max=self._hp_max,
            mp=mp,
            mp_max=self._mp_max,
            exp_total=self._exp_total,
            exp_per_hour=per_hour,
            exp_per_min=per_min,
            valid=hp_px > 0 or mp_px > 0,
            timestamp=now,
        )
        return self._snapshot

    def _calibrate(self, hp_px: int, mp_px: int, exp_px: int) -> None:
        if self._hp_max_px <= 0 and hp_px > 0:
            self._hp_max_px = float(hp_px)
        if self._mp_max_px <= 0 and mp_px > 0:
            self._mp_max_px = float(mp_px)
        if self._exp_max_px <= 0 and exp_px > 0:
            self._exp_max_px = float(exp_px)

    # -- OCR fallback -------------------------------------------------------
    def _maybe_ocr(self, frame, boxes, now: float) -> None:
        if self.ocr is None or not getattr(self.ocr, "ready", False):
            return
        if now - self._last_ocr_at < self.config.ocr_interval_sec:
            return
        self._last_ocr_at = now
        region, _ = self._region(frame, self.config.roi)
        if region is not None and getattr(region, "size", 0) > 0:
            self.ocr.submit(region, now=now)

    def _consume_ocr(self) -> None:
        if self.ocr is None:
            return
        result = self.ocr.poll()
        if result is None or not result.text:
            return
        text = result.text.replace(",", "")
        hp_match = _HP_RE.search(text)
        if hp_match:
            self._hp_max = self._accept_denominator(self._hp_history, int(hp_match.group(1)), int(hp_match.group(2)))
        mp_match = _MP_RE.search(text)
        if mp_match:
            self._mp_max = self._accept_denominator(self._mp_history, int(mp_match.group(1)), int(mp_match.group(2)))
        exp_match = _EXP_RE.search(text)
        if exp_match:
            value = int(exp_match.group(1))
            total = int(exp_match.group(2))
            if self._plausible_exp(total, value):
                self._exp_total = value
                self._exp_history.append((time.monotonic(), value))

    @staticmethod
    def _accept_denominator(history: deque, value: int, maximum: int) -> int:
        if maximum <= 0 or value > maximum:
            return maximum if maximum > 0 else 0
        history.append(maximum)
        return maximum

    def _plausible_exp(self, total: int, value: int) -> bool:
        if total < 0 or value < 0:
            return False
        if value > 10**10:
            return False
        if self._exp_history:
            _, last = self._exp_history[-1]
            if last > 0 and value > last * 12 + 10**6:
                return False  # digit insertion / misread
        return True

    def _exp_rates(self, now: float) -> tuple[float, float]:
        window = self.config.exp_window_sec
        while self._exp_history and now - self._exp_history[0][0] > window:
            self._exp_history.popleft()
        if len(self._exp_history) < 2:
            return 0.0, 0.0
        first_ts, first_value = self._exp_history[0]
        last_ts, last_value = self._exp_history[-1]
        elapsed = max(last_ts - first_ts, 1e-3)
        gained = max(0, last_value - first_value)
        per_hour = gained / elapsed * 3600.0
        per_min = gained / elapsed * 60.0
        return per_hour, per_min

    # -- observability -----------------------------------------------------
    @property
    def snapshot(self) -> StatusSnapshot:
        return self._snapshot

    def stats_dict(self) -> dict:
        payload = self._snapshot.as_dict()
        exp_h, exp_min = self._exp_rates(time.monotonic())
        target = float(self.config.target_exp_h or 0.0)
        session_sec = max(self.config.session_minutes * 60.0, 1e-3)
        # Session start anchor: oldest EXP sample inside the hunt window.
        elapsed_window = 0.0
        if self._exp_history:
            elapsed_window = time.monotonic() - self._exp_history[0][0]
        acceptable = bool(target > 0 and exp_h >= target)
        payload.update(
            {
                "reads": self.reads,
                "hp_max_px": self._hp_max_px,
                "mp_max_px": self._mp_max_px,
                "exp_max_px": self._exp_max_px,
                "exp_samples": len(self._exp_history),
                "exp_per_hour": round(exp_h, 1),
                "exp_per_min": round(exp_min, 2),
                "acceptance": {
                    "target_exp_h": target,
                    "theoretical_exp_h": float(self.config.theoretical_exp_h or 0.0),
                    "session_minutes": float(self.config.session_minutes or 0.0),
                    "elapsed_session_sec": round(elapsed_window, 1),
                    "min_session_sec": round(session_sec, 1),
                    "min_session_met": elapsed_window >= session_sec,
                    "exp_h_target_met": acceptable,
                    "verdict": ("pass" if (acceptable and elapsed_window >= session_sec)
                                else ("running" if target > 0 else "disabled")),
                },
                "ocr": self.ocr.stats_dict() if self.ocr is not None else {"ready": False},
            }
        )
        return payload
