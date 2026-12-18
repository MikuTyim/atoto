"""Unified WZ-export / JSON map loader.

Accepted JSON schema (all keys optional, unknown keys ignored)::

    {
      "map_id": "100000000", "name": "...", "street": "...",
      "dimensions": {"width": 3000, "height": 1200},
      "platforms": [{"id": 0, "x1": 0, "y1": 400, "x2": 300, "y2": 400,
                     "segments": [[0, 400, 300, 400]], "is_wall": false}],
      "ladderRopes": [{"id": 3, "x": 120, "y1": 100, "y2": 400, "kind": "ladder"}],
      "portals": [{"name": "out00", "type": 2, "x": 50, "y": 380,
                   "target_map": "100000001", "target_portal": "in00"}],
      "mobs": [{"id": 1210102, "name": "mushroom", "x": 200, "y": 400, "count": 3}],
      "miniMap": {"width": 200, "height": 90, "centerX": 1500, "centerY": 600,
                  "magnification": 2, "canvas": "minimap/100000000.png"}
    }

Exact slope segments are preserved (``segments``) so sloped platforms keep their
geometry; a flat platform has a single segment. Rope ids are sorted by their
upper bound so cross-platform rope lookups stay deterministic.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

try:  # canvas images are optional
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Platform:
    """A walkable foothold, optionally composed of several slope segments."""

    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    segments: tuple[tuple[float, float, float, float], ...] = ()
    is_wall: bool = False
    tags: tuple[str, ...] = ()

    @property
    def left(self) -> float:
        return min(self.x1, self.x2)

    @property
    def right(self) -> float:
        return max(self.x1, self.x2)

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def mid_x(self) -> float:
        return (self.left + self.right) * 0.5

    @property
    def avg_y(self) -> float:
        return (self.y1 + self.y2) * 0.5

    def y_at(self, x: float) -> float:
        """Interpolate the platform surface height at world ``x``."""
        x = min(max(x, self.left), self.right)
        segs = self.segments or ((self.x1, self.y1, self.x2, self.y2),)
        for sx1, sy1, sx2, sy2 in segs:
            lo, hi = min(sx1, sx2), max(sx1, sx2)
            if lo <= x <= hi:
                span = sx2 - sx1
                if abs(span) < 1e-6:
                    return sy1
                t = (x - sx1) / span
                return sy1 + t * (sy2 - sy1)
        # Outside every segment: clamp to the nearest segment end.
        best = min(segs, key=lambda s: min(abs(x - s[0]), abs(x - s[2])))
        return best[1] if abs(x - best[0]) <= abs(x - best[2]) else best[3]

    def contains_x(self, x: float) -> bool:
        return self.left - 0.5 <= x <= self.right + 0.5

    @property
    def is_narrow(self) -> bool:
        return self.width <= 1.0


@dataclass(frozen=True)
class Rope:
    """Ladder or rope segment; ``y1`` is the upper bound, ``y2`` the lower one."""

    id: int
    x: float
    y1: float
    y2: float
    kind: str = "ladder"

    @property
    def top(self) -> float:
        return min(self.y1, self.y2)

    @property
    def bottom(self) -> float:
        return max(self.y1, self.y2)

    @property
    def is_rope(self) -> bool:
        return self.kind.lower() in ("rope", "ladderrope")

    def spans_y(self, y: float) -> bool:
        return self.top <= y <= self.bottom


@dataclass(frozen=True)
class Portal:
    name: str
    type: int
    x: float
    y: float
    target_map: str = ""
    target_portal: str = ""

    @property
    def is_inter_map(self) -> bool:
        return bool(self.target_map)


@dataclass(frozen=True)
class MobSpawn:
    mob_id: int
    name: str
    x: float
    y: float
    count: int = 1


@dataclass(frozen=True)
class MiniMapMeta:
    width: int = 0
    height: int = 0
    center_x: float = 0.0
    center_y: float = 0.0
    magnification: float = 0.0
    canvas: Optional[Any] = None  # BGR ndarray when a PNG was exported
    canvas_path: str = ""
    # Actual minimap sprite pixel size (WZ canvasWidth/canvasHeight). Distinct
    # from width/height which hold WORLD dimensions in real WZ exports.
    canvas_width: int = 0
    canvas_height: int = 0

    @property
    def scale(self) -> float:
        return 2.0 ** float(self.magnification)

    @property
    def has_canvas(self) -> bool:
        return self.canvas is not None and getattr(self.canvas, "size", 0) > 0


@dataclass(frozen=True)
class MapData:
    map_id: str
    name: str = ""
    street: str = ""
    platforms: tuple[Platform, ...] = ()
    ropes: tuple[Rope, ...] = ()
    portals: tuple[Portal, ...] = ()
    mobs: tuple[MobSpawn, ...] = ()
    minimap: MiniMapMeta = field(default_factory=MiniMapMeta)
    width: int = 0
    height: int = 0
    source: str = ""

    # -- lookups -----------------------------------------------------------
    def platform_by_id(self, platform_id: Optional[int]) -> Optional[Platform]:
        if platform_id is None:
            return None
        for platform in self.platforms:
            if platform.id == platform_id:
                return platform
        return None

    def platform_for_x(self, x: float, *, tolerance: float = 0.0) -> Optional[Platform]:
        """Lowest (largest y) platform covering ``x``."""
        best: Optional[Platform] = None
        for platform in self.platforms:
            if platform.left - tolerance <= x <= platform.right + tolerance:
                if best is None or platform.y_at(x) > best.y_at(x):
                    best = platform
        return best

    def nearest_platform(self, x: float, y: float) -> Optional[Platform]:
        if not self.platforms:
            return None

        def cost(platform: Platform) -> float:
            dx = 0.0
            if x < platform.left:
                dx = platform.left - x
            elif x > platform.right:
                dx = x - platform.right
            return abs(platform.y_at(min(max(x, platform.left), platform.right)) - y) + dx * 2.0

        return min(self.platforms, key=cost)

    def ropes_at(self, x: float, *, tolerance: float = 3.0) -> tuple[Rope, ...]:
        return tuple(r for r in self.ropes if abs(r.x - x) <= tolerance)

    def rope_by_id(self, rope_id: Optional[int]) -> Optional[Rope]:
        if rope_id is None:
            return None
        for rope in self.ropes:
            if rope.id == rope_id:
                return rope
        return None

    def portal_by_name(self, name: str) -> Optional[Portal]:
        for portal in self.portals:
            if portal.name == name:
                return portal
        return None

    def mob_platforms(self) -> tuple[int, ...]:
        """Platform ids that actually spawn mobs (combat default patrol set)."""
        ids: list[int] = []
        for mob in self.mobs:
            platform = self.nearest_platform(mob.x, mob.y)
            if platform is not None and platform.id not in ids:
                ids.append(platform.id)
        return tuple(ids)


def _parse_platform(entry: dict, index: int) -> Optional[Platform]:
    if not isinstance(entry, dict):
        return None
    x1 = _f(entry.get("x1", entry.get("left", entry.get("x"))), float("nan"))
    x2 = _f(entry.get("x2", entry.get("right", entry.get("x"))), float("nan"))
    y1 = _f(entry.get("y1", entry.get("top", entry.get("y"))), float("nan"))
    y2 = _f(entry.get("y2", entry.get("bottom", entry.get("y"))), float("nan"))
    if any(v != v for v in (x1, x2, y1, y2)):
        return None

    segments: list[tuple[float, float, float, float]] = []
    raw_segments = entry.get("segments") or entry.get("slopes") or []
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            if isinstance(seg, (list, tuple)) and len(seg) >= 4:
                segments.append((_f(seg[0]), _f(seg[1]), _f(seg[2]), _f(seg[3])))
            elif isinstance(seg, dict):
                segments.append(
                    (
                        _f(seg.get("x1", seg.get("left"))),
                        _f(seg.get("y1", seg.get("top"))),
                        _f(seg.get("x2", seg.get("right"))),
                        _f(seg.get("y2", seg.get("bottom"))),
                    )
                )
    if not segments:
        segments = [(x1, y1, x2, y2)]

    tags = entry.get("tags") or []
    if not isinstance(tags, (list, tuple)):
        tags = []
    return Platform(
        id=_i(entry.get("id"), index),
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        segments=tuple(segments),
        is_wall=bool(entry.get("is_wall", entry.get("wall", False))),
        tags=tuple(str(t) for t in tags),
    )


def _parse_rope(entry: dict, index: int) -> Optional[Rope]:
    if not isinstance(entry, dict):
        return None
    x = _f(entry.get("x", entry.get("cx")), float("nan"))
    y1 = _f(entry.get("y1", entry.get("top", entry.get("uy"))), float("nan"))
    y2 = _f(entry.get("y2", entry.get("bottom", entry.get("dy"))), float("nan"))
    if any(v != v for v in (x, y1, y2)):
        return None
    return Rope(
        id=_i(entry.get("id"), index),
        x=x,
        y1=min(y1, y2),
        y2=max(y1, y2),
        kind=str(entry.get("kind", entry.get("type", "ladder")) or "ladder"),
    )


def _parse_portal(entry: dict, index: int) -> Optional[Portal]:
    if not isinstance(entry, dict):
        return None
    x = _f(entry.get("x", entry.get("px")), float("nan"))
    y = _f(entry.get("y", entry.get("py")), float("nan"))
    if x != x or y != y:
        return None
    return Portal(
        name=str(entry.get("name", entry.get("pn", f"portal{index}"))),
        type=_i(entry.get("type", entry.get("pt")), 0),
        x=x,
        y=y,
        target_map=str(entry.get("target_map", entry.get("tm", "")) or ""),
        target_portal=str(entry.get("target_portal", entry.get("tn", "")) or ""),
    )


def _parse_mob(entry: dict) -> Optional[MobSpawn]:
    if not isinstance(entry, dict):
        return None
    x = _f(entry.get("x", entry.get("cx")), float("nan"))
    y = _f(entry.get("y", entry.get("cy")), float("nan"))
    if x != x or y != y:
        return None
    return MobSpawn(
        mob_id=_i(entry.get("id", entry.get("mob_id")), 0),
        name=str(entry.get("name", "") or ""),
        x=x,
        y=y,
        count=max(1, _i(entry.get("count"), 1)),
    )


def _parse_minimap(entry: dict, base_dir: str) -> MiniMapMeta:
    if not isinstance(entry, dict):
        return MiniMapMeta()
    canvas_path = str(entry.get("canvas", entry.get("path", "")) or "")
    canvas = None
    resolved = ""
    if canvas_path:
        resolved = canvas_path if os.path.isabs(canvas_path) else os.path.join(base_dir, canvas_path)
        if cv2 is not None and os.path.isfile(resolved):
            image = cv2.imread(resolved, cv2.IMREAD_UNCHANGED)
            if image is not None:
                canvas = image
        elif not os.path.isfile(resolved):
            resolved = ""
    canvas_w = _i(entry.get("canvasWidth", entry.get("canvas_width")), 0)
    canvas_h = _i(entry.get("canvasHeight", entry.get("canvas_height")), 0)
    if canvas_w <= 0 and canvas is not None:
        canvas_w = int(canvas.shape[1])
    if canvas_h <= 0 and canvas is not None:
        canvas_h = int(canvas.shape[0])
    return MiniMapMeta(
        width=_i(entry.get("width"), 0 if canvas is None else int(canvas.shape[1])),
        height=_i(entry.get("height"), 0 if canvas is None else int(canvas.shape[0])),
        center_x=_f(entry.get("centerX", entry.get("center_x")), 0.0),
        center_y=_f(entry.get("centerY", entry.get("center_y")), 0.0),
        magnification=_f(entry.get("magnification", entry.get("mag")), 0.0),
        canvas=canvas,
        canvas_path=resolved,
        canvas_width=canvas_w,
        canvas_height=canvas_h,
    )


class MapLoader:
    """Load, normalize and cache map metadata from a WZ/JSON export directory."""

    def __init__(self, directory: str, *, cache_size: int = 8) -> None:
        self.directory = directory
        self.cache_size = max(1, int(cache_size))
        self._cache: dict[str, MapData] = {}
        self._order: list[str] = []

    def available_maps(self) -> list[str]:
        if not self.directory or not os.path.isdir(self.directory):
            return []
        ids: list[str] = []
        for name in sorted(os.listdir(self.directory)):
            if name.lower().endswith(".json"):
                ids.append(os.path.splitext(name)[0])
        return ids

    def load(self, map_id: str) -> Optional[MapData]:
        key = str(map_id)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        for candidate in (os.path.join(self.directory, f"{key}.json"), os.path.join(self.directory, key)):
            if os.path.isfile(candidate):
                data = self.load_file(candidate, map_id=key)
                if data is not None:
                    self._remember(key, data)
                return data
        return None

    def load_file(self, path: str, *, map_id: str = "") -> Optional[MapData]:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return self.from_dict(
            payload,
            default_id=map_id or os.path.splitext(os.path.basename(path))[0],
            base_dir=os.path.dirname(os.path.abspath(path)),
            source=path,
        )

    def _remember(self, key: str, data: MapData) -> None:
        self._cache[key] = data
        self._order.append(key)
        while len(self._order) > self.cache_size:
            oldest = self._order.pop(0)
            if oldest != key:
                self._cache.pop(oldest, None)

    def invalidate(self, map_id: Optional[str] = None) -> None:
        if map_id is None:
            self._cache.clear()
            self._order.clear()
        else:
            self._cache.pop(str(map_id), None)

    @staticmethod
    def from_dict(payload: dict, *, default_id: str = "", base_dir: str = "", source: str = "") -> MapData:
        # Normalize the cn-map-library-v2 WZJS export (footholds dict,
        # mapName, miniMap.canvasFile) into the internal example schema.
        if str(payload.get("schema", "")).startswith("cn-map-library") or (
            "footholds" in payload and "platforms" not in payload
        ):
            payload = _normalize_cn_map(payload, base_dir)

        platforms = [
            p
            for p in (_parse_platform(entry, index) for index, entry in enumerate(payload.get("platforms") or []))
            if p is not None
        ]
        raw_ropes = payload.get("ladderRopes") or payload.get("ropes") or payload.get("ladder_ropes") or []
        ropes = [r for r in (_parse_rope(entry, index) for index, entry in enumerate(raw_ropes)) if r is not None]
        # "upper-bound sorted ids": stable ordering by the rope's top edge, and
        # ids are reassigned in that order so lookups stay deterministic.
        ropes.sort(key=lambda rope: (rope.top, rope.x))
        ropes = [
            Rope(id=index, x=rope.x, y1=rope.top, y2=rope.bottom, kind=rope.kind)
            for index, rope in enumerate(ropes)
        ]
        portals = [p for p in (_parse_portal(e, i) for i, e in enumerate(payload.get("portals") or [])) if p]
        mobs = [m for m in (_parse_mob(e) for e in (payload.get("mobs") or payload.get("spawns") or [])) if m]

        dims = payload.get("dimensions") or {}
        minimap = _parse_minimap(payload.get("miniMap") or payload.get("minimap") or {}, base_dir)
        return MapData(
            map_id=str(payload.get("map_id", payload.get("id", default_id)) or default_id),
            name=str(payload.get("name", "") or ""),
            street=str(payload.get("street", "") or ""),
            platforms=tuple(platforms),
            ropes=tuple(ropes),
            portals=tuple(portals),
            mobs=tuple(mobs),
            minimap=minimap,
            width=_i(dims.get("width", payload.get("width")), 0),
            height=_i(dims.get("height", payload.get("height")), 0),
            source=source,
        )


def platform_ids(platforms: Iterable[Platform]) -> tuple[int, ...]:
    return tuple(p.id for p in platforms)


def _normalize_cn_map(payload: dict, base_dir: str) -> dict:
    """Rewrite a ``cn-map-library-v2`` WZJS export into the internal schema.

    Real exports use a dict-of-footholds, ``mapName``/``streetName``, and a
    ``miniMap.canvasFile`` filename that lives under ``canvas/``. We map each
    field to the example schema so the rest of the pipeline is unchanged.
    """
    # footholds: dict {str(id): {id, x1, y1, x2, y2}} -> list[platform]
    platforms: list[dict] = []
    fh = payload.get("footholds")
    if isinstance(fh, dict):
        for raw_id, entry in fh.items():
            if not isinstance(entry, dict):
                continue
            try:
                pid = _i(entry.get("id"), _i(raw_id, 0))
                x1, y1 = _f(entry.get("x1")), _f(entry.get("y1"))
                x2, y2 = _f(entry.get("x2")), _f(entry.get("y2"))
            except (TypeError, ValueError):
                continue
            platforms.append(
                {
                    "id": pid,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "segments": [[x1, y1, x2, y2]],
                }
            )
    elif isinstance(fh, list):
        platforms = [e for e in fh if isinstance(e, dict)]

    # ladderRopes: [ {id, x, y1, y2, isLadder} ]
    ropes: list[dict] = []
    for entry in payload.get("ladderRopes") or []:
        if not isinstance(entry, dict):
            continue
        kind = "ladder" if entry.get("isLadder") else "rope"
        ropes.append(
            {
                "id": _i(entry.get("id"), 0),
                "x": _f(entry.get("x")),
                "y1": _f(entry.get("y1")),
                "y2": _f(entry.get("y2")),
                "kind": kind,
            }
        )

    # portals: [ {portalName, type, toMap, toName, x, y} ]
    portals: list[dict] = []
    for entry in payload.get("portals") or []:
        if not isinstance(entry, dict):
            continue
        to_map = _i(entry.get("toMap", 0))
        portals.append(
            {
                "name": str(entry.get("portalName", "") or ""),
                "type": _i(entry.get("type"), 0),
                "x": _f(entry.get("x")),
                "y": _f(entry.get("y")),
                "target_map": str(to_map) if to_map not in (0, 999999999) else "",
                "target_portal": str(entry.get("toName", "") or ""),
            }
        )

    # mobs: [ {id, x, y} ]  -> MobSpawn(mob_id=id)
    mobs: list[dict] = []
    for entry in payload.get("mobs") or []:
        if not isinstance(entry, dict):
            continue
        mobs.append(
            {
                "id": _i(entry.get("id"), 0),
                "name": str(entry.get("mobName", entry.get("name", "")) or ""),
                "x": _f(entry.get("x")),
                "y": _f(entry.get("y")),
                "count": 1,
            }
        )

    # miniMap: canvasFile -> canvas/<file>
    mm = dict(payload.get("miniMap") or {})
    canvas_file = str(mm.get("canvasFile", "") or "")
    if canvas_file:
        mm["canvas"] = os.path.join("canvas", os.path.basename(canvas_file))

    map_id = payload.get("mapId", payload.get("map_id", ""))
    normalized = {
        "map_id": str(map_id) if map_id != "" else "",
        "name": str(payload.get("mapName", "") or ""),
        "street": str(payload.get("streetName", "") or ""),
        "platforms": platforms,
        "ladderRopes": ropes,
        "portals": portals,
        "mobs": mobs,
        "miniMap": mm,
        "dimensions": {
            "width": _i((payload.get("miniMap") or {}).get("width"), 0),
            "height": _i((payload.get("miniMap") or {}).get("height"), 0),
        },
    }
    return normalized
