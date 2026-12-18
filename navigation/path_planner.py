"""Position-aware Dijkstra over the platform graph.

The planner is deliberately cheap (tens of milliseconds worst case on a
few-hundred-platform map) because the navigator may re-plan after every missed
landing. Positions, not just platform ids, are carried so the returned route can
be executed by a non-blocking FSM.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Optional

from .physics import PhysicsProfile
from .platform_graph import Edge, PlatformGraph


@dataclass(frozen=True)
class PathResult:
    edges: tuple[Edge, ...] = ()
    start_platform: Optional[int] = None
    goal_platform: Optional[int] = None
    goal_x: float = 0.0
    total_cost: float = 0.0
    reached: bool = False
    reason: str = ""
    expanded: int = 0

    @property
    def next_edge(self) -> Optional[Edge]:
        return self.edges[0] if self.edges else None

    @property
    def is_empty(self) -> bool:
        return not self.edges

    def as_dict(self) -> dict:
        return {
            "reached": self.reached,
            "reason": self.reason,
            "goal_platform": self.goal_platform,
            "total_cost": round(self.total_cost, 3),
            "steps": [edge.as_dict() for edge in self.edges],
        }


class PathPlanner:
    """Dijkstra with a positional start/goal cost."""

    def __init__(self, graph: PlatformGraph, physics: Optional[PhysicsProfile] = None) -> None:
        self.graph = graph
        self.physics = physics or graph.physics
        self._walk_speed = max(self.physics.walk_speed_px, 1e-3)

    def walk_cost(self, platform_id: Optional[int], from_x: float, to_x: float) -> float:
        if platform_id is None:
            return 0.0
        platform = self.graph.platform(platform_id)
        if platform is None:
            return abs(to_x - from_x) / self._walk_speed
        lo, hi = platform.left, platform.right
        span = abs(min(max(to_x, lo), hi) - min(max(from_x, lo), hi))
        return span / self._walk_speed

    def plan(
        self,
        start_platform: Optional[int],
        start_x: float,
        goal_platform: Optional[int],
        goal_x: float,
        *,
        max_expand: int = 4096,
    ) -> PathResult:
        if start_platform is None or goal_platform is None:
            return PathResult(reason="no_localization")
        if self.graph.platform(start_platform) is None or self.graph.platform(goal_platform) is None:
            return PathResult(reason="unknown_platform")
        start_platform = int(start_platform)
        goal_platform = int(goal_platform)
        if start_platform == goal_platform:
            cost = self.walk_cost(start_platform, start_x, goal_x)
            return PathResult(
                edges=(),
                start_platform=start_platform,
                goal_platform=goal_platform,
                goal_x=goal_x,
                total_cost=cost,
                reached=True,
                reason="already_on_platform",
            )

        counter = itertools.count()
        best: dict[int, float] = {start_platform: 0.0}
        queue: list[tuple[float, int, int, float, tuple[Edge, ...]]] = [
            (0.0, next(counter), start_platform, float(start_x), ())
        ]
        expanded = 0
        while queue and expanded < max_expand:
            cost, _, platform_id, pos_x, path = heapq.heappop(queue)
            if cost > best.get(platform_id, float("inf")) + 1e-9:
                continue
            expanded += 1
            if platform_id == goal_platform:
                total = cost + self.walk_cost(platform_id, pos_x, goal_x)
                return PathResult(
                    edges=path,
                    start_platform=start_platform,
                    goal_platform=goal_platform,
                    goal_x=goal_x,
                    total_cost=total,
                    reached=True,
                    reason="ok",
                    expanded=expanded,
                )
            for edge in self.graph.edges_from(platform_id):
                approach = self.walk_cost(platform_id, pos_x, edge.takeoff_x)
                new_cost = cost + approach + edge.cost
                if new_cost >= best.get(edge.dst, float("inf")) - 1e-9:
                    continue
                best[edge.dst] = new_cost
                heapq.heappush(queue, (new_cost, next(counter), edge.dst, float(edge.landing_x), path + (edge,)))
        return PathResult(
            start_platform=start_platform,
            goal_platform=goal_platform,
            goal_x=goal_x,
            reached=False,
            reason="unreachable" if not queue else "expansion_limit",
            expanded=expanded,
        )

    def plan_to_x(self, start_platform: Optional[int], start_x: float, goal_platform: Optional[int], goal_x: float) -> PathResult:
        return self.plan(start_platform, start_x, goal_platform, goal_x)

    def patrol_order(self, platform_ids: list[int]) -> list[int]:
        """Nearest-neighbour ordering used for patrol sweeps."""
        remaining = [int(p) for p in platform_ids if self.graph.platform(p) is not None]
        if len(remaining) <= 1:
            return remaining
        order = [remaining.pop(0)]
        while remaining:
            current = self.graph.platform(order[-1])
            if current is None:
                order.append(remaining.pop(0))
                continue
            nearest = min(
                remaining,
                key=lambda pid: abs((self.graph.platform(pid) or current).mid_x - current.mid_x),
            )
            remaining.remove(nearest)
            order.append(nearest)
        return order
