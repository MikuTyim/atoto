"""Local desktop capture backend (no shared memory).

This is the *single-machine* variant of ``KvmFrameGrabber``. Instead of
attaching to a producer-owned shared-memory segment it grabs the game window
(or a monitor region) directly from the local desktop with ``mss`` and returns
BGR frames through the **same public surface** (``start/close/read/set_paused/
capture_fps/stalled/last_frame``) so the rest of the pipeline is unchanged.

Safety note: this deliberately violates the dual-machine boundary from
SKILL.md. It is only used when ``backend = "local"`` is selected; the KVM
path remains the default and is untouched.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import mss
    import mss.tools
except Exception:  # pragma: no cover - mss optional until local backend chosen
    mss = None  # type: ignore[assignment]


@dataclass
class LocalCaptureStats:
    """Mirror of the SHM CaptureStats surface (as_dict)."""

    attached: bool = False
    stalled: bool = False
    fps: float = 0.0

    def as_dict(self) -> dict:
        return {
            "attached": self.attached,
            "stalled": self.stalled,
            "fps": round(self.fps, 2),
        }


class LocalFrameGrabber:
    """mss-based BGR frame source mirroring ``KvmFrameGrabber``'s surface."""

    def __init__(
        self,
        *,
        monitor: int = 1,
        region: Optional[tuple[int, int, int, int]] = None,
        target_fps: float = 60.0,
        stall_timeout_sec: float = 0.75,
    ) -> None:
        if cv2 is not None:
            cv2.setNumThreads(1)
        self._monitor = int(monitor)
        # region = (left, top, width, height); None => full monitor
        self._region = region
        self.target_fps = float(target_fps)
        self.stall_timeout_sec = float(stall_timeout_sec)
        self._paused = threading.Event()
        self._sct = None
        self._frame_times: list[float] = []
        self._capture_fps = 0.0
        self._last_frame_at = 0.0
        self._last_frame: Optional[np.ndarray] = None
        self._size = (0, 0)
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def start(self, timeout: Optional[float] = None) -> bool:
        if mss is None:
            return False
        try:
            with self._lock:
                if self._sct is None:
                    self._sct = mss.mss()
            return True
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            if self._sct is not None:
                try:
                    self._sct.close()
                except Exception:
                    pass
                self._sct = None

    @property
    def attached(self) -> bool:
        return self._sct is not None

    # -- pause / resume ----------------------------------------------------
    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
            self._capture_fps = 0.0
            self._frame_times.clear()
        else:
            self._paused.clear()
            self._last_frame_at = time.monotonic()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # -- observation --------------------------------------------------------
    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def stats(self) -> LocalCaptureStats:
        return LocalCaptureStats(
            attached=self._sct is not None,
            stalled=self.stalled,
            fps=self._capture_fps,
        )

    @property
    def stalled(self) -> bool:
        if self._paused.is_set() or self._last_frame_at <= 0.0:
            return False
        return (time.monotonic() - self._last_frame_at) > self.stall_timeout_sec

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def last_frame(self) -> Optional[np.ndarray]:
        return self._last_frame

    def _monitor_region(self) -> dict:
        if self._region is not None:
            left, top, width, height = self._region
            return {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}
        monitors = self._sct.monitors  # type: ignore[union-attr]
        idx = max(1, min(self._monitor, len(monitors) - 1))
        return monitors[idx]

    def read(self) -> Optional[np.ndarray]:
        """Return the newest BGR frame, or ``None`` when paused / unavailable."""
        if self._paused.is_set() or self._sct is None:
            return None
        try:
            region = self._monitor_region()
            raw = self._sct.grab(region)  # type: ignore[union-attr]
        except Exception:
            return None
        # mss gives BGRA; convert to BGR to match the SHM BGR contract.
        frame = np.asarray(raw)
        if frame.size == 0:
            return None
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]  # drop alpha -> BGR
        self._size = (frame.shape[1], frame.shape[0])
        self._last_frame = frame
        self._last_frame_at = time.monotonic()
        self._note_frame_time(self._last_frame_at)
        return frame

    def _note_frame_time(self, now: float) -> None:
        times = self._frame_times
        times.append(now)
        horizon = now - 1.0
        while times and times[0] < horizon:
            times.pop(0)
        if len(times) >= 2:
            span = max(times[-1] - times[0], 1e-6)
            self._capture_fps = (len(times) - 1) / span

    def wait_interval(self) -> float:
        interval = 1.0 / max(self.target_fps, 1.0)
        time.sleep(interval)
        return interval
