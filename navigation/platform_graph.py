"""Directed platform graph builder: walk / jump / drop / climb / teleport / portal.

Edge generation is entirely platform-agnostic: no platform id, map id or screen
coordinate is hardcoded. Geometry and reachability come from
:class:`navigation.physics.PhysicsProfile`.

Node = platform id. Each edge stores the exact takeoff and landing X so the
navigator can plan a position-aware route rather than a platform-id route.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Iterator, Optional

from map_data.map_loader import MapData, Platform, Rope

from .physics import CLIMB_SPEED_PX, PhysicsProfile


class EdgeKind(str, Enum):
    WALK = "WALK"
    JUMP_UP = "JUMP_UP"
    JUMP_SIDE = "JUMP_SIDE"
    JUMP_DROP = "JUMP_DROP"
    WALK_DROP = "WALK_DROP"
    CLIMB = "CLIMB"
    ROPE_TRANSFER = "ROPE_TRANSFER"
    TELEPORT_SIDE = "TELEPORT_SIDE"
    TELEPORT_DROP = "TELEPORT_DROP"
    PORTAL = "PORTAL"


JUMP_KINDS = (EdgeKind.JUMP_UP, EdgeKind.JUMP_SIDE, EdgeKind.JUMP_DROP)
DROP_KINDS = (EdgeKind.JUMP_DROP, EdgeKind.WALK_DROP)


@dataclass(frozen=True)
class Edge:
    kind: EdgeKind
    src: int
    dst: int
    cost: float
    takeoff_x: float
    landing_x: float
    takeoff_y: float = 0.0
    landing_y: float = 0.0
    rope_id: Optional[int] = None
    portal: str = ""

    @property
    def is_jump(self) -> bool:
        return self.kind in JUMP_KINDS

    @property
    def is_drop(self) -> bool:
        return self.kind in DROP_KINDS

    @property
    def is_climb(self) -> bool:
        return self.kind is EdgeKind.CLIMB

    @property
    def is_teleport(self) -> bool:
        return self.kind in (EdgeKind.TELEPORT_SIDE, EdgeKind.TELEPORT_DROP)

    def as_dict(self) -> dict:
        return {
            "kind": self.kind.value,
            "src": self.src,
            "dst": self.dst,
            "cost": round(self.cost, 3),
            "takeoff_x": round(self.takeoff_x, 1),
            "landing_x": round(self.landing_x, 1),
            "rope_id": self.rope_id,
            "portal": self.portal,
        }


def _overlap(a: Platform, b: Platform) -> tuple[float, float]:
    lo = max(a.left, b.left)
    hi = min(a.right, b.right)
    return lo, hi


def _gap(a: Platform, b: Platform) -> float:
    if a.right < b.left:
        return b.left - a.right
    if b.right < a.left:
        return a.left - b.right
    return 0.0


def _clamp_to(platform: Platform, x: float, margin: float) -> float:
    lo = platform.left + margin
    hi = platform.right - margin
    if hi < lo:
        return platform.mid_x
    return min(max(x, lo), hi)


class PlatformGraph:
    """Directed graph of platform transitions for a single map."""

    def __init__(
        self,
        map_data: MapData,
        physics: PhysicsProfile,
        *,
        enable_teleport: bool = True,
        enable_portals: bool = True,
        walk_level_tolerance_px: float = 12.0,
    ) -> None:
        self.map_data = map_data
        self.physics = physics
        self.enable_teleport = bool(enable_teleport)
        self.enable_portals = bool(enable_portals)
        self.walk_level_tolerance_px = float(walk_level_tolerance_px)
        self.platforms: dict[int, Platform] = {p.id: p for p in map_data.platforms}
        self.ropes: dict[int, Rope] = {r.id: r for r in map_data.ropes}
        self._out: dict[int, list[Edge]] = {pid: [] for pid in self.platforms}
        self._build()

    # -- lookup ------------------------------------------------------------
    def platform(self, platform_id: Optional[int]) -> Optional[Platform]:
        if platform_id is None:
            return None
        return self.platforms.get(int(platform_id))

    def edges_from(self, platform_id: Optional[int]) -> tuple[Edge, ...]:
        if platform_id is None:
            return ()
        return tuple(self._out.get(int(platform_id), ()))

    def all_edges(self) -> Iterator[Edge]:
        for edges in self._out.values():
            yield from edges

    def neighbors(self, platform_id: int) -> tuple[int, ...]:
        return tuple({edge.dst for edge in self._out.get(int(platform_id), ())})

    def edge_between(self, src: int, dst: int) -> Optional[Edge]:
        for edge in self._out.get(int(src), ()):
            if edge.dst == int(dst):
                return edge
        return None

    @property
    def edge_count(self) -> int:
        return sum(len(edges) for edges in self._out.values())

    def rope(self, rope_id: Optional[int]) -> Optional[Rope]:
        if rope_id is None:
            return None
        return self.ropes.get(int(rope_id))

    # -- building ----------------------------------------------------------
    def _add(self, edge: Edge) -> None:
        bucket = self._out.setdefault(edge.src, [])
        for existing in bucket:
            if existing.dst == edge.dst and existing.kind is edge.kind:
                return
        bucket.append(edge)

    def _build(self) -> None:
        platforms = list(self.platforms.values())
        walk_speed = max(self.physics.walk_speed_px, 1e-3)
        for a in platforms:
            for b in platforms:
                if a.id == b.id:
                    continue
                self._pair_edges(a, b, walk_speed)
        self._rope_edges(walk_speed)
        if self.enable_portals:
            self._portal_edges()
        if self.enable_teleport and self.physics.teleport_dist_x > 0:
            self._teleport_edges()

    def _pair_edges(self, a: Platform, b: Platform, walk_speed: float) -> None:
        lo, hi = _overlap(a, b)
        gap = _gap(a, b)
        if hi >= lo:
            ax, bx = (lo + hi) * 0.5, (lo + hi) * 0.5
            dy = b.y_at(bx) - a.y_at(ax)
        else:
            ax = a.right if a.right < b.left else a.left
            bx = b.left if a.right < b.left else b.right
            dy = b.y_at(bx) - a.y_at(ax)

        if gap > self.physics.jump_reach_x * 1.15 and not self._covers(ax, bx):
            return

        margin = min(self.physics.cliff_margin_px, max(0.0, a.width * 0.25))
        takeoff = _clamp_to(a, ax, margin)
        landing = _clamp_to(b, bx, min(self.physics.cliff_margin_px, max(0.0, b.width * 0.25)))

        if gap <= 2.0 and abs(dy) <= self.walk_level_tolerance_px:
            cost = (abs(landing - takeoff) + gap) / walk_speed + 0.02
            self._add(Edge(EdgeKind.WALK, a.id, b.id, cost, takeoff, landing, a.y_at(takeoff), b.y_at(landing)))
            return

        if dy < -self.walk_level_tolerance_px:
            rise = -dy
            if self.physics.can_jump_up(rise, gap):
                t = self.physics.air_time_to_rise(rise) or 0.35
                self._add(
                    Edge(
                        EdgeKind.JUMP_UP,
                        a.id,
                        b.id,
                        t + gap / walk_speed + 0.12,
                        takeoff,
                        landing,
                        a.y_at(takeoff),
                        b.y_at(landing),
                    )
                )
            return

        if dy > self.walk_level_tolerance_px:
            if gap <= 6.0 and dy <= 42.0:
                self._add(
                    Edge(
                        EdgeKind.WALK_DROP,
                        a.id,
                        b.id,
                        self.physics.air_time_to_fall(dy) + 0.05,
                        takeoff,
                        landing,
                        a.y_at(takeoff),
                        b.y_at(landing),
                    )
                )
            if self.physics.can_drop(dy, gap):
                self._add(
                    Edge(
                        EdgeKind.JUMP_DROP,
                        a.id,
                        b.id,
                        self.physics.air_time_to_fall(dy) + 0.12,
                        takeoff,
                        landing,
                        a.y_at(takeoff),
                        b.y_at(landing),
                    )
                )
            return

        if self.physics.can_jump_side(dy, gap):
            self._add(
                Edge(
                    EdgeKind.JUMP_SIDE,
                    a.id,
                    b.id,
                    self.physics.air_time_level * 0.6 + gap / walk_speed + 0.12,
                    takeoff,
                    landing,
                    a.y_at(takeoff),
                    b.y_at(landing),
                )
            )

    @staticmethod
    def _covers(ax: float, bx: float) -> bool:
        return abs(ax - bx) < 1.0

    def _rope_edges(self, walk_speed: float) -> None:
        for rope in self.ropes.values():
            length = max(rope.bottom - rope.top, 1.0)
            climb_cost = length / CLIMB_SPEED_PX + 0.08
            lower: list[tuple[Platform, str]] = []
            upper: list[tuple[Platform, str]] = []
            for platform in self.platforms.values():
                if not (platform.left - 3.0 <= rope.x <= platform.right + 3.0):
                    continue
                surface = platform.y_at(rope.x)
                if abs(surface - rope.bottom) <= 14.0:
                    lower.append((platform, "direct"))
                elif 0.0 < rope.bottom - surface <= self.physics.jump_height * 0.8:
                    lower.append((platform, "jump"))
                if abs(surface - rope.top) <= 14.0:
                    upper.append((platform, "direct"))
                elif 0.0 < surface - rope.top <= self.physics.jump_height * 0.8:
                    upper.append((platform, "jump_up"))

            for low_platform, low_kind in lower:
                for high_platform, high_kind in upper:
                    if low_platform.id == high_platform.id:
                        continue
                    entry = walk_speed if low_kind == "jump" else 0.0
                    exit_extra = 0.18 if high_kind == "jump_up" else 0.0
                    self._add(
                        Edge(
                            EdgeKind.CLIMB,
                            low_platform.id,
                            high_platform.id,
                            climb_cost + entry + exit_extra,
                            rope.x,
                            rope.x,
                            low_platform.y_at(rope.x),
                            high_platform.y_at(rope.x),
                            rope_id=rope.id,
                        )
                    )
            # Rope to rope transfers near the top.
            for other in self.ropes.values():
                if other.id == rope.id:
                    continue
                if abs(other.x - rope.x) <= 60.0 and abs(other.top - rope.top) <= 40.0:
                    low_platform = min(lower, key=lambda item: abs(item[0].y_at(rope.x) - rope.bottom), default=None)
                    high_platform = min(upper, key=lambda item: abs(item[0].y_at(rope.x) - rope.top), default=None)
                    if low_platform is not None and high_platform is not None:
                        self._add(
                            Edge(
                                EdgeKind.ROPE_TRANSFER,
                                low_platform[0].id,
                                high_platform[0].id,
                                0.45 + abs(other.x - rope.x) / max(walk_speed, 1e-3),
                                rope.x,
                                other.x,
                                rope.top,
                                other.top,
                                rope_id=other.id,
                            )
                        )

    def _portal_edges(self) -> None:
        for portal in self.map_data.portals:
            target = self.map_data.portal_by_name(portal.target_portal) if portal.target_portal else None
            if target is None or (portal.target_map and portal.target_map != self.map_data.map_id):
                continue
            src_platform = self.map_data.nearest_platform(portal.x, portal.y)
            dst_platform = self.map_data.nearest_platform(target.x, target.y)
            if src_platform is None or dst_platform is None or src_platform.id == dst_platform.id:
                continue
            self._add(
                Edge(
                    EdgeKind.PORTAL,
                    src_platform.id,
                    dst_platform.id,
                    0.6,
                    portal.x,
                    target.x,
                    src_platform.y_at(portal.x),
                    dst_platform.y_at(target.x),
                    portal=portal.name,
                )
            )

    def _teleport_edges(self) -> None:
        span_x = self.physics.teleport_span("x")
        span_y = max(self.physics.teleport_span("y"), 1.0)
        for a in self.platforms.values():
            for b in self.platforms.values():
                if a.id == b.id:
                    continue
                for x_a in (a.left + 4.0, a.mid_x, a.right - 4.0):
                    if not (a.left <= x_a <= a.right):
                        x_a = a.mid_x
                    for x_b in (b.left + 4.0, b.mid_x, b.right - 4.0):
                        if not (b.left <= x_b <= b.right):
                            x_b = b.mid_x
                        dx = x_b - x_a
                        dy = b.y_at(x_b) - a.y_at(x_a)
                        if abs(dx) < 8.0 or abs(dx) > span_x:
                            continue
                        if abs(dy) > span_y + 8.0:
                            continue
                        kind = EdgeKind.TELEPORT_DROP if dy > self.walk_level_tolerance_px else EdgeKind.TELEPORT_SIDE
                        self._add(
                            Edge(kind, a.id, b.id, 0.45 + abs(dx) / max(span_x, 1.0), x_a, x_b, a.y_at(x_a), b.y_at(x_b))
                        )

    # -- helpers -----------------------------------------------------------
    def reachable_from(self, platform_id: int) -> set[int]:
        seen: set[int] = {int(platform_id)}
        stack = [int(platform_id)]
        while stack:
            node = stack.pop()
            for edge in self._out.get(node, ()):
                if edge.dst not in seen:
                    seen.add(edge.dst)
                    stack.append(edge.dst)
        return seen

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for edge in self.all_edges():
            counts[edge.kind.value] = counts.get(edge.kind.value, 0) + 1
        return {
            "map_id": self.map_data.map_id,
            "platforms": len(self.platforms),
            "ropes": len(self.ropes),
            "edges": self.edge_count,
            "edge_kinds": counts,
        }

    def describe(self) -> list[dict]:
        return [edge.as_dict() for edge in self.all_edges()]


def build_graph(map_data: MapData, physics: PhysicsProfile, **kwargs) -> PlatformGraph:
    return PlatformGraph(map_data, physics, **kwargs)


def edges_for_kinds(graph: PlatformGraph, kinds: Iterable[EdgeKind]) -> list[Edge]:
    wanted = set(kinds)
    return [edge for edge in graph.all_edges() if edge.kind in wanted]

