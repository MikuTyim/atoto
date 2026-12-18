"""Global inter-map portal graph.

Maps are nodes; inter-map portals are directed edges. The graph is built from
loaded map metadata only (never from a hardcoded map list), and supports looped
patrol tours used by the combat engine.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Iterable, Optional

from map_data.map_loader import MapData, MapLoader


@dataclass(frozen=True)
class WorldEdge:
    src_map: str
    dst_map: str
    portal: str
    target_portal: str = ""
    x: float = 0.0
    y: float = 0.0
    cost: float = 1.0

    def as_dict(self) -> dict:
        return {
            "src_map": self.src_map,
            "dst_map": self.dst_map,
            "portal": self.portal,
            "target_portal": self.target_portal,
            "cost": round(self.cost, 3),
        }


class WorldGraph:
    """Directed map graph with Dijkstra routing."""

    def __init__(self, loader: Optional[MapLoader] = None) -> None:
        self.loader = loader
        self._out: dict[str, list[WorldEdge]] = {}
        self._maps: dict[str, MapData] = {}

    def add_map(self, map_data: MapData) -> int:
        self._maps[map_data.map_id] = map_data
        edges = self._out.setdefault(map_data.map_id, [])
        added = 0
        for portal in map_data.portals:
            if not portal.target_map:
                continue
            edge = WorldEdge(
                src_map=map_data.map_id,
                dst_map=portal.target_map,
                portal=portal.name,
                target_portal=portal.target_portal,
                x=portal.x,
                y=portal.y,
            )
            if all(
                not (e.dst_map == edge.dst_map and e.portal == edge.portal) for e in edges
            ):
                edges.append(edge)
                added += 1
        return added

    def refresh(self, map_ids: Optional[Iterable[str]] = None) -> int:
        if self.loader is None:
            return 0
        ids = list(map_ids) if map_ids is not None else self.loader.available_maps()
        total = 0
        for map_id in ids:
            data = self.loader.load(map_id)
            if data is not None:
                total += self.add_map(data)
        return total

    def map_data(self, map_id: str) -> Optional[MapData]:
        if map_id in self._maps:
            return self._maps[map_id]
        if self.loader is None:
            return None
        data = self.loader.load(map_id)
        if data is not None:
            self.add_map(data)
        return data

    def edges_from(self, map_id: str) -> tuple[WorldEdge, ...]:
        return tuple(self._out.get(str(map_id), ()))

    def maps(self) -> tuple[str, ...]:
        return tuple(sorted(self._maps))

    def edge_count(self) -> int:
        return sum(len(edges) for edges in self._out.values())

    # -- routing -----------------------------------------------------------
    def route(self, start_map: str, goal_map: str) -> list[WorldEdge]:
        start_map, goal_map = str(start_map), str(goal_map)
        if not start_map or not goal_map:
            return []
        if start_map == goal_map:
            return []
        counter = itertools.count()
        queue: list[tuple[float, int, str]] = [(0.0, next(counter), start_map)]
        best: dict[str, float] = {start_map: 0.0}
        came: dict[str, WorldEdge] = {}
        while queue:
            cost, _, node = heapq.heappop(queue)
            if node == goal_map:
                path: list[WorldEdge] = []
                while node in came:
                    edge = came[node]
                    path.append(edge)
                    node = edge.src_map
                path.reverse()
                return path
            if cost > best.get(node, float("inf")) + 1e-9:
                continue
            for edge in self.edges_from(node):
                new_cost = cost + edge.cost
                if new_cost >= best.get(edge.dst_map, float("inf")) - 1e-9:
                    continue
                best[edge.dst_map] = new_cost
                came[edge.dst_map] = edge
                heapq.heappush(queue, (new_cost, next(counter), edge.dst_map))
        return []

    def map_route(self, start_map: str, goal_map: str) -> list[str]:
        return [start_map] + [edge.dst_map for edge in self.route(start_map, goal_map)]

    def tour(self, start_map: str, waypoints: Iterable[str], *, loop: bool = False) -> list[str]:
        """Full map sequence for a patrol tour (optionally looped)."""
        targets = [str(w) for w in waypoints if str(w)]
        if not targets:
            return [str(start_map)]
        sequence = [str(start_map)]
        current = str(start_map)
        for target in targets:
            hops = self.map_route(current, target)
            if len(hops) <= 1:
                if hops and hops[-1] == current:
                    continue
                continue
            sequence.extend(hops[1:])
            current = target
        if loop and sequence and sequence[0] != sequence[-1]:
            hops = self.map_route(sequence[-1], sequence[0])
            sequence.extend(hops[1:])
        return sequence

    def stats(self) -> dict:
        return {
            "maps": len(self._maps),
            "edges": self.edge_count(),
            "maps_with_exits": sum(1 for edges in self._out.values() if edges),
        }

    def describe(self) -> dict:
        return {
            "maps": sorted(self._maps),
            "edges": [edge.as_dict() for edges in self._out.values() for edge in edges],
        }
