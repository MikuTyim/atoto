"""60 Hz minimap localization.

Pipeline per frame:
  1. crop the minimap viewport (strict normalized ROI);
  2. alpha-aware template match of the map canvas (opaque core mask, border
     chrome penalty) with 3-frame scroll consensus before accepting a jump;
  3. yellow-dot detection with static-canvas subtraction and area/shape scoring
     (rejects yellow sandstone tiles and NPC quest bulbs);
  4. native-cell -> world conversion using ``scale = 2 ** magnification`` with
     ``+0.5`` X centering and Y ``feet_offset`` calibration;
  5. 1D Kalman smoothing fed by ``dir_cmd`` and atomic tap impulses, with rope
     X anchoring while climbing/stationary.

All scaling uses half-up rounding (``floor(x + 0.5)``); Python's banker's
``round()`` produces a systematic 1 px template offset on ``n % 4 == 3``
canvases under 1.5x DPI scaling.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

import numpy as np

from .map_loader import MapData, MiniMapMeta, Rope


def half_up_scale(value: float) -> int:
    """Standard half-up scaling used everywhere in the minimap pipeline."""
    return int(math.floor(float(value) + 0.5))


def scaled_dims(width: int, height: int, factor: float = 1.0) -> tuple[int, int]:
    """Canvas dimensions scaled by ``factor`` with half-up rounding."""
    factor = max(1e-3, float(factor))
    return max(1, half_up_scale(width * factor)), max(1, half_up_scale(height * factor))


def magnification_scale(magnification: float) -> float:
    """World pixels per native minimap cell (``2 ** mag``)."""
    return float(2.0 ** float(magnification))


def native_to_world(
    dx_native: float,
    dy_native: float,
    *,
    magnification: float,
    center_x: float,
    center_y: float,
    feet_offset: float = 0.0,
) -> tuple[float, float]:
    """Convert canvas cell indices into world coordinates.

    ``dx_native``/``dy_native`` are canvas cell indices measured from the canvas
    origin, so ``+0.5`` selects the cell centre on X; Y is calibrated through
    ``feet_offset`` instead (the dot marks the body, not the feet).
    """
    scale = magnification_scale(magnification)
    wx = (float(dx_native) + 0.5) * scale - float(center_x)
    wy = float(dy_native) * scale - float(center_y) + float(feet_offset)
    return wx, wy


class Kalman1D:
    """Minimal constant-velocity 1D Kalman filter (positions in pixels)."""

    def __init__(self, x: float = 0.0, *, process_var: float = 6.0, measure_var: float = 40.0, p: float = 100.0) -> None:
        self.x = float(x)
        self.vx = 0.0
        self.q = float(process_var)
        self.r = float(measure_var)
        self.p = float(p)
        self.initialized = False

    def reset(self, x: float = 0.0, vx: float = 0.0) -> None:
        self.x = float(x)
        self.vx = float(vx)
        self.p = 100.0
        self.initialized = False

    def predict(self, dt: float, velocity: Optional[float] = None) -> float:
        dt = max(0.0, float(dt))
        if velocity is not None:
            self.vx = float(velocity)
        self.x += self.vx * dt
        self.p += self.q * max(dt, 1e-3) + abs(self.vx) * dt * 0.5
        return self.x

    def add_impulse(self, dx: float) -> None:
        self.x += float(dx)

    def update(self, z: float) -> float:
        if not self.initialized:
            self.x = float(z)
            self.initialized = True
            self.p = self.r
            return self.x
        gain = self.p / (self.p + self.r)
        self.x += gain * (float(z) - self.x)
        self.p *= (1.0 - gain)
        return self.x


@dataclass(frozen=True)
class MinimapConfig:
    roi: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    auto_detect: bool = True
    template_threshold: float = 0.72
    scroll_jump_px: int = 6
    scroll_consensus_frames: int = 3
    dot_min_area: int = 6
    dot_max_area: int = 120
    border_chrome_penalty: float = 0.35
    view_scale: float = 1.0

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "MinimapConfig":
        payload = payload or {}
        roi_raw = payload.get("roi") or {}
        if isinstance(roi_raw, dict):
            roi = (
                float(roi_raw.get("nx", 0.0) or 0.0),
                float(roi_raw.get("ny", 0.0) or 0.0),
                float(roi_raw.get("nw", 0.0) or 0.0),
                float(roi_raw.get("nh", 0.0) or 0.0),
            )
        else:
            roi = tuple(float(v or 0.0) for v in list(roi_raw)[:4])  # type: ignore[assignment]
        return cls(
            roi=roi,  # type: ignore[arg-type]
            auto_detect=bool(payload.get("auto_detect", True)),
            template_threshold=float(payload.get("template_threshold", 0.72) or 0.72),
            scroll_jump_px=int(payload.get("scroll_jump_px", 6) or 6),
            scroll_consensus_frames=max(1, int(payload.get("scroll_consensus_frames", 3) or 3)),
            dot_min_area=max(1, int(payload.get("dot_min_area", 6) or 6)),
            dot_max_area=max(2, int(payload.get("dot_max_area", 120) or 120)),
            border_chrome_penalty=float(payload.get("border_chrome_penalty", 0.35) or 0.0),
            view_scale=float(payload.get("view_scale", 1.0) or 1.0),
        )


@dataclass(frozen=True)
class MinimapSample:
    wx: float
    wy: float
    vx: float
    raw_wx: float
    raw_wy: float
    map_id: str
    dot_area: int
    match_score: float
    confidence: float
    anchored: bool = False
    scroll_dx: int = 0
    timestamp: float = 0.0

    def as_dict(self) -> dict:
        return {
            "wx": round(self.wx, 2),
            "wy": round(self.wy, 2),
            "vx": round(self.vx, 2),
            "raw_wx": round(self.raw_wx, 2),
            "raw_wy": round(self.raw_wy, 2),
            "dot_area": self.dot_area,
            "match_score": round(self.match_score, 3),
            "confidence": round(self.confidence, 3),
            "anchored": self.anchored,
            "scroll_dx": self.scroll_dx,
        }


@dataclass
class TrackerStats:
    frames: int = 0
    matched: int = 0
    dots: int = 0
    rejected_jumps: int = 0
    anchored: int = 0
    lost: int = 0

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "matched": self.matched,
            "dots": self.dots,
            "rejected_jumps": self.rejected_jumps,
            "anchored": self.anchored,
            "lost": self.lost,
        }


class MinimapTracker:
    """Canvas-matching minimap locator producing world-space samples."""

    def __init__(
        self,
        config: MinimapConfig,
        *,
        walk_speed_px: float = 125.0,
        feet_offset: float = 0.0,
    ) -> None:
        self.config = config
        self.walk_speed_px = float(walk_speed_px)
        self.feet_offset = float(feet_offset)
        self.stats = TrackerStats()
        self._map: Optional[MapData] = None
        self._template: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._template_dims: tuple[int, int] = (0, 0)
        self._offset: Optional[tuple[int, int]] = None
        self._pending_offsets: deque[tuple[int, int]] = deque(maxlen=max(1, config.scroll_consensus_frames))
        self._kalman_x = Kalman1D(0.0, process_var=8.0, measure_var=45.0)
        self._kalman_y = Kalman1D(0.0, process_var=4.0, measure_var=30.0)
        self._last_at = 0.0
        self._last_sample: Optional[MinimapSample] = None
        self._last_dot: Optional[tuple[float, float]] = None
        self._step_x = 12.0

    # -- map binding -------------------------------------------------------
    def set_map(self, map_data: Optional[MapData]) -> None:
        self._map = map_data
        self._offset = None
        self._pending_offsets.clear()
        self._last_dot = None
        self._last_sample = None
        self._template = None
        self._mask = None
        self._template_dims = (0, 0)
        self._kalman_x.reset(0.0)
        self._kalman_y.reset(0.0)
        if map_data is not None and map_data.minimap.has_canvas:
            self._build_template(map_data.minimap)

    @property
    def map_data(self) -> Optional[MapData]:
        return self._map

    @property
    def last_sample(self) -> Optional[MinimapSample]:
        return self._last_sample

    @property
    def ready(self) -> bool:
        return self._template is not None and self._map is not None

    def _build_template(self, minimap: MiniMapMeta) -> None:
        canvas = minimap.canvas
        if canvas is None or cv2 is None:
            return
        # Use the canvas pixel size (miniMap sprite), NOT the world width/height:
        # WZ exports store world coords in width/height and the actual minimap
        # sprite size in canvasWidth/canvasHeight. Falling back to the canvas
        # array shape keeps real exports (e.g. 121x111) matching the viewport.
        canvas_w = int(getattr(minimap, "canvas_width", 0) or 0)
        canvas_h = int(getattr(minimap, "canvas_height", 0) or 0)
        if canvas_w <= 0:
            canvas_w = int(canvas.shape[1])
        if canvas_h <= 0:
            canvas_h = int(canvas.shape[0])
        width, height = canvas_w, canvas_h
        if width <= 0 or height <= 0:
            return
        disp_w, disp_h = scaled_dims(width, height, self.config.view_scale)
        resized = cv2.resize(canvas, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        if resized.ndim == 3 and resized.shape[2] == 4:
            alpha = resized[:, :, 3]
            bgr = resized[:, :, :3]
        else:
            alpha = None
            bgr = resized if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        if alpha is None:
            mask = np.full((disp_h, disp_w), 255, dtype=np.uint8)
        else:
            mask = (alpha > 127).astype(np.uint8) * 255
        # Opaque core: erode one pixel so bright antialiased chrome never matches.
        if mask.any() and not mask.all():
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        self._template = np.ascontiguousarray(bgr)
        self._mask = mask
        self._template_dims = (disp_w, disp_h)
        scale = magnification_scale(minimap.magnification)
        self._step_x = max(4.0, min(24.0, scale * 1.5))

    # -- ingest ------------------------------------------------------------
    def update(
        self,
        frame,
        *,
        now: float,
        dir_cmd: int = 0,
        exec_state: str = "IDLE",
        ladder_id: Optional[int] = None,
        tap_px: float = 0.0,
        tap_dt: float = 0.0,
    ) -> Optional[MinimapSample]:
        if frame is None or self._map is None or self._template is None:
            return None
        viewport = self._crop_viewport(frame)
        if viewport is None:
            return None
        self.stats.frames += 1

        offset, score = self._match_template(viewport)
        if offset is None or score < self.config.template_threshold:
            self.stats.lost += 1
            return None
        self.stats.matched += 1
        accepted, scroll_dx = self._accept_offset(offset)
        if not accepted:
            self.stats.rejected_jumps += 1
            return None
        self._offset = offset

        dot = self._find_dot(viewport, offset)
        if dot is None:
            self.stats.lost += 1
            return None
        self.stats.dots += 1
        dot_x, dot_y, area, dot_score = dot
        self._last_dot = (dot_x, dot_y)

        native_x, native_y = self._to_native(dot_x, dot_y, offset)
        minimap = self._map.minimap
        raw_wx, raw_wy = native_to_world(
            native_x,
            native_y,
            magnification=minimap.magnification,
            center_x=minimap.center_x,
            center_y=minimap.center_y,
            feet_offset=self.feet_offset,
        )

        dt = max(0.0, now - self._last_at) if self._last_at else 1.0 / 60.0
        velocity = float(dir_cmd) * self.walk_speed_px
        self._kalman_x.predict(dt, velocity)
        if tap_dt > 0 and tap_px:
            self._kalman_x.add_impulse(tap_px)

        anchored_on = self._anchor_rope(exec_state, dir_cmd, ladder_id, raw_wx)
        if anchored_on is not None:
            self._kalman_x.reset(anchored_on.x, 0.0)
            self.stats.anchored += 1

        filtered_x = self._kalman_x.x if anchored_on is not None else self._kalman_x.update(raw_wx)
        self._kalman_y.predict(dt, 0.0)
        filtered_y = self._kalman_y.update(raw_wy)

        confidence = max(0.0, min(1.0, 0.55 * min(score, 1.0) + 0.45 * min(dot_score, 1.0)))
        sample = MinimapSample(
            wx=filtered_x,
            wy=filtered_y,
            vx=self._kalman_x.vx,
            raw_wx=raw_wx,
            raw_wy=raw_wy,
            map_id=self._map.map_id,
            dot_area=int(area),
            match_score=float(score),
            confidence=confidence,
            anchored=anchored_on is not None,
            scroll_dx=scroll_dx,
            timestamp=now,
        )
        self._last_sample = sample
        self._last_at = now
        return sample

    # -- viewport ----------------------------------------------------------
    def _crop_viewport(self, frame):
        nx, ny, nw, nh = self.config.roi
        height, width = frame.shape[:2]
        x = half_up_scale(nx * width)
        y = half_up_scale(ny * height)
        w = half_up_scale(nw * width)
        h = half_up_scale(nh * height)
        if w <= 8 or h <= 8:
            return None
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        w = max(1, min(w, width - x))
        h = max(1, min(h, height - y))
        return frame[y : y + h, x : x + w]

    # -- template matching -------------------------------------------------
    def _match_template(self, viewport) -> tuple[Optional[tuple[int, int]], float]:
        template = self._template
        mask = self._mask
        if template is None or cv2 is None:
            return None, 0.0
        th, tw = template.shape[:2]
        vh, vw = viewport.shape[:2]
        if tw > vw or th > vh:
            return None, 0.0
        try:
            if mask is not None:
                result = cv2.matchTemplate(viewport, template, cv2.TM_CCORR_NORMED, mask=mask)
            else:
                result = cv2.matchTemplate(viewport, template, cv2.TM_CCORR_NORMED)
        except cv2.error:
            try:
                result = cv2.matchTemplate(viewport, template, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                return None, 0.0
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        score = float(max_val)
        score *= self._chrome_penalty(viewport, max_loc)
        return (int(max_loc[0]), int(max_loc[1])), score

    def _chrome_penalty(self, viewport, loc: tuple[int, int]) -> float:
        """Down-weight matches whose ring is a bright antialiased UI frame."""
        th, tw = self._template_dims[1], self._template_dims[0]
        x, y = loc
        pad = 1
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(viewport.shape[1], x + tw + pad)
        y1 = min(viewport.shape[0], y + th + pad)
        if x1 <= x0 or y1 <= y0:
            return 1.0
        ring = viewport[y0:y1, x0:x1]
        if ring.size == 0:
            return 1.0
        gray = cv2.cvtColor(ring, cv2.COLOR_BGR2GRAY) if ring.ndim == 3 else ring
        if float((gray >= 245).mean()) > 0.55:
            return max(0.05, 1.0 - self.config.border_chrome_penalty)
        return 1.0

    def _accept_offset(self, offset: tuple[int, int]) -> tuple[bool, int]:
        previous = self._offset
        if previous is None:
            self._pending_offsets.clear()
            return True, 0
        dx = offset[0] - previous[0]
        dy = offset[1] - previous[1]
        if abs(dx) <= self.config.scroll_jump_px and abs(dy) <= self.config.scroll_jump_px:
            self._pending_offsets.clear()
            return True, dx
        self._pending_offsets.append(offset)
        if len(self._pending_offsets) < self.config.scroll_consensus_frames:
            return False, dx
        first = self._pending_offsets[0]
        spread = max(abs(item[0] - first[0]) for item in self._pending_offsets) + max(
            abs(item[1] - first[1]) for item in self._pending_offsets
        )
        self._pending_offsets.clear()
        if spread > self.config.scroll_jump_px:
            return False, dx
        return True, dx

    # -- dot detection -----------------------------------------------------
    def _find_dot(self, viewport, offset: tuple[int, int]) -> Optional[tuple[float, float, int, float]]:
        if cv2 is None:
            return None
        hsv = cv2.cvtColor(viewport, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (18, 110, 130), (38, 255, 255))
        if mask.size == 0:
            return None
        self._subtract_static_canvas(mask, viewport, offset)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best: Optional[tuple[float, float, int, float]] = None
        best_score = 0.0
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < self.config.dot_min_area or area > self.config.dot_max_area:
                continue
            w = int(stats[index, cv2.CC_STAT_WIDTH])
            h = int(stats[index, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue
            aspect = w / float(h)
            if aspect < 0.45 or aspect > 2.2:
                continue
            fill = area / float(w * h)
            if fill < 0.45:
                continue
            cx, cy = centroids[index]
            proximity = 1.0
            if self._last_dot is not None:
                distance = math.hypot(cx - self._last_dot[0], cy - self._last_dot[1])
                proximity = 1.0 / (1.0 + distance / 24.0)
            score = 0.6 * fill + 0.4 * proximity
            if score > best_score:
                best_score = score
                best = (float(cx), float(cy), area, score)
        return best

    def _subtract_static_canvas(self, mask, viewport, offset: tuple[int, int]) -> None:
        """Remove yellow scenery already painted on the map canvas."""
        template = self._template
        if template is None:
            return
        th, tw = template.shape[:2]
        ox, oy = offset
        roi = viewport[oy : oy + th, ox : ox + tw]
        if roi.shape[:2] != (th, tw):
            return
        diff = cv2.absdiff(roi, template)
        similar = diff.max(axis=2) < 22
        sub = mask[oy : oy + th, ox : ox + tw]
        sub[similar] = 0

    # -- geometry ----------------------------------------------------------
    def _to_native(self, dot_x: float, dot_y: float, offset: tuple[int, int]) -> tuple[float, float]:
        """Dot position -> canvas cell indices (origin based, half-up scaled)."""
        scale = max(1e-3, float(self.config.view_scale))
        return (dot_x - offset[0]) / scale, (dot_y - offset[1]) / scale

    def _anchor_rope(
        self,
        exec_state: str,
        dir_cmd: int,
        ladder_id: Optional[int],
        raw_wx: float,
    ) -> Optional[Rope]:
        if self._map is None or not self._map.ropes:
            return None
        if ladder_id is not None:
            rope = self._map.rope_by_id(ladder_id)
            if rope is not None and abs(rope.x - raw_wx) <= self._step_x:
                return rope
        if exec_state == "EXEC_CLIMB" and dir_cmd == 0:
            nearest = min(self._map.ropes, key=lambda r: abs(r.x - raw_wx))
            if abs(nearest.x - raw_wx) <= self._step_x:
                return nearest
        return None

    # -- observability -----------------------------------------------------
    def stats_dict(self) -> dict:
        payload = self.stats.as_dict()
        payload.update(
            {
                "ready": self.ready,
                "map_id": self._map.map_id if self._map else "",
                "scale": self._map.minimap.scale if self._map else 0.0,
                "view_scale": self.config.view_scale,
                "template_dims": list(self._template_dims),
                "offset": list(self._offset) if self._offset else None,
                "step_x": self._step_x,
            }
        )
        return payload
