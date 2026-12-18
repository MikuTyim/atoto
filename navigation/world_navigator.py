"""Non-blocking cross-map waypoint FSM.

Owns the platform navigator for map-local movement and switches maps through
inter-map portals. Map changes are confirmed by the OCR map reader (fast checks
on portal arrival) before the next hop is accepted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from map_data.map_loader import MapData, MapLoader

from .navigator import NavObservation, PlatformNavigator
from .physics import PhysicsProfile
from .platform_graph import PlatformGraph
from .world_graph import WorldEdge, WorldGraph


class WorldState(str, Enum):
    IDLE = "IDLE"
    PLAN = "PLAN"
    TRANSIT = "TRANSIT"
    PORTAL_APPROACH = "PORTAL_APPROACH"
    PORTAL_ENTER = "PORTAL_ENTER"
    VERIFY = "VERIFY"
    ARRIVED = "ARRIVED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class WorldObservation:
    now: float
    map_id: str = ""
    wx: float = 0.0
    wy: float = 0.0
    vx: float = 0.0
    platform_id: Optional[int] = None
    ladder_id: Optional[int] = None
    facing: int = 1


@dataclass(frozen=True)
class WorldCommand:
    state: str
    hop: int = 0
    hops: int = 0
    map_id: str = ""
    target_map: str = ""
    action: str = ""
    arrived: bool = False
    reason: str = ""
    detail: Optional[dict] = None

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "hop": self.hop,
            "hops": self.hops,
            "map_id": self.map_id,
            "target_map": self.target_map,
            "action": self.action,
            "arrived": self.arrived,
            "reason": self.reason,
        }


class WorldNavigator:
    """Drives multi-map tours one portal at a time."""

    def __init__(
        self,
        actions,
        loader: MapLoader,
        physics: PhysicsProfile,
        platform_navigator: PlatformNavigator,
        *,
        world_graph: Optional[WorldGraph] = None,
        enable_intra_map_portals: bool = True,
        portal_settle_sec: float = 0.3,
        portal_timeout_sec: float = 4.0,
        replan_cooldown_sec: float = 0.6,
    ) -> None:
        self.actions = actions
        self.loader = loader
        self.physics = physics
        self.platform = platform_navigator
        self.graph = world_graph or WorldGraph(loader)
        self.enable_intra_map_portals = bool(enable_intra_map_portals)
        self.portal_settle_sec = float(portal_settle_sec)
        self.portal_timeout_sec = float(portal_timeout_sec)
        self.replan_cooldown_sec = float(replan_cooldown_sec)

        self.state = WorldState.IDLE
        self.target_map = ""
        self.route: list[WorldEdge] = []
        self.hop_index = 0
        self.tour: list[str] = []
        self.loop = False
        self._tour_index = 0
        self._deadline = 0.0
        self._next_plan_at = 0.0
        self._map_at_portal = ""
        self._last_reason = ""
        self._current_map = ""
        self._platform_graph: Optional[PlatformGraph] = None

    # -- configuration -----------------------------------------------------
    def set_goal_map(self, map_id: str) -> None:
        self.target_map = str(map_id)
        self.tour = []
        self.state = WorldState.PLAN
        self.route = []
        self.hop_index = 0

    def set_tour(self, map_ids: Iterable[str], *, loop: bool = False, start_map: str = "") -> None:
        self.tour = [str(m) for m in map_ids if str(m)]
        self.loop = bool(loop)
        self._tour_index = 0
        if start_map:
            self._current_map = start_map
        self.state = WorldState.PLAN
        self.route = []
        self.hop_index = 0
        if self.tour:
            self.target_map = self.tour[0]

    def clear(self) -> None:
        self.state = WorldState.IDLE
        self.route = []
        self.hop_index = 0
        self.tour = []
        self._tour_index = 0
        self.target_map = ""
        self.platform.clear_goal()

    @property
    def current_map(self) -> str:
        return self._current_map

    @property
    def platform_graph(self) -> Optional[PlatformGraph]:
        return self._platform_graph

    def bind_map(self, map_data: Optional[MapData]) -> Optional[PlatformGraph]:
        if map_data is None:
            self._platform_graph = None
            self.platform.bind(PlatformGraph(MapData(map_id=""), self.physics))
            return None
        graph = PlatformGraph(
            map_data,
            self.physics,
            enable_portals=self.enable_intra_map_portals,
        )
        self._platform_graph = graph
        self.platform.bind(graph)
        self._current_map = map_data.map_id
        return graph

    # -- observation hooks -------------------------------------------------
    def on_map_changed(self, map_id: str) -> bool:
        """Called by the runtime engine when OCR resolves a new map id."""
        if not map_id or map_id == self._current_map:
            return False
        self._current_map = map_id
        data = self.loader.load(map_id)
        self.bind_map(data)
        if self.state in (WorldState.PORTAL_ENTER, WorldState.VERIFY):
            self.state = WorldState.VERIFY
            self._deadline = time.monotonic()
        return True

    # -- tick --------------------------------------------------------------
    def tick(self, obs: WorldObservation) -> WorldCommand:
        now = obs.now
        if getattr(self.actions, "override_active", False) or getattr(self.actions, "human_paused", False):
            return self._command(reason="paused")

        try:
            return self._tick_inner(obs, now)
        except Exception as exc:
            self.state = WorldState.FAILED
            self._last_reason = f"exception:{exc}"
            return self._command(reason=self._last_reason)

    def _tick_inner(self, obs: WorldObservation, now: float) -> WorldCommand:
        if self.state is WorldState.IDLE:
            return self._command(reason="idle")

        if self.state is WorldState.PLAN:
            if now < self._next_plan_at:
                return self._command(reason="replan_cooldown")
            return self._plan_next(obs, now)

        if self.state is WorldState.PORTAL_APPROACH:
            cmd = self.platform.tick(
                NavObservation(
                    now=now,
                    wx=obs.wx,
                    wy=obs.wy,
                    vx=obs.vx,
                    platform_id=obs.platform_id,
                    ladder_id=obs.ladder_id,
                    facing=obs.facing,
                )
            )
            if cmd.arrived:
                self.state = WorldState.PORTAL_ENTER
                self._deadline = now + self.portal_timeout_sec
                self._map_at_portal = obs.map_id or self._current_map
                self.actions.tap_key("up", 0.05, settle_s=self.portal_settle_sec)
                return self._command(action="up", reason="portal_enter", detail=cmd.as_dict())
            return self._command(reason="walk_to_portal", detail=cmd.as_dict())

        if self.state is WorldState.PORTAL_ENTER:
            current = obs.map_id or self._current_map
            if current and self._map_at_portal and current != self._map_at_portal:
                self.state = WorldState.VERIFY
                return self._command(reason="map_transition_seen")
            if now >= self._deadline:
                self.actions.tap_key("up", 0.05, settle_s=self.portal_settle_sec)
                self._deadline = now + self.portal_timeout_sec
                return self._command(action="up", reason="portal_retry")
            return self._command(reason="waiting_map")

        if self.state is WorldState.VERIFY:
            current = obs.map_id or self._current_map
            if self.hop_index < len(self.route):
                expected = self.route[self.hop_index].dst_map
                if current != expected:
                    self.state = WorldState.PORTAL_ENTER
                    self._deadline = now + self.portal_timeout_sec
                    return self._command(reason="unexpected_map")
                self.hop_index += 1
            self.state = WorldState.PLAN
            return self._command(reason="hop_done")

        if self.state is WorldState.ARRIVED:
            return self._command(arrived=True, reason="arrived")

        if self.state is WorldState.FAILED:
            if now < self._next_plan_at:
                return self._command(reason="failed_cooldown")
            self.state = WorldState.PLAN
            return self._command(reason="retry")

        return self._command(reason="unknown_state")

    def _plan_next(self, obs: WorldObservation, now: float) -> WorldCommand:
        current = obs.map_id or self._current_map
        if not current:
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_map_id")

        if current == self.target_map:
            if self.tour:
                if self._tour_index + 1 < len(self.tour):
                    self._tour_index += 1
                    self.target_map = self.tour[self._tour_index]
                    self.route = []
                    self.hop_index = 0
                elif self.loop:
                    self._tour_index = 0
                    self.target_map = self.tour[0]
                    self.route = []
                    self.hop_index = 0
                else:
                    self.state = WorldState.ARRIVED
                    return self._command(arrived=True, reason="tour_complete")
            else:
                self.state = WorldState.ARRIVED
                return self._command(arrived=True, reason="goal_reached")

        if not self.target_map:
            self.state = WorldState.FAILED
            self._last_reason = "no_target"
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_target")

        self.route = self.graph.route(current, self.target_map)
        self.hop_index = 0
        if not self.route:
            self.state = WorldState.FAILED
            self._last_reason = "no_route"
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_route")

        edge = self.route[0]
        data = self.loader.load(current)
        if data is None:
            self.state = WorldState.FAILED
            self._last_reason = "no_map_data"
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_map_data")
        if self._platform_graph is None or self._platform_graph.map_data.map_id != current:
            self.bind_map(data)

        portal = data.portal_by_name(edge.portal)
        if portal is None or self._platform_graph is None:
            self.state = WorldState.FAILED
            self._last_reason = "no_portal"
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_portal")

        platform = data.nearest_platform(portal.x, portal.y)
        if platform is None:
            self.state = WorldState.FAILED
            self._last_reason = "no_portal_platform"
            self._next_plan_at = now + self.replan_cooldown_sec
            return self._command(reason="no_portal_platform")

        self.platform.set_goal(platform.id, portal.x)
        self.state = WorldState.PORTAL_APPROACH
        return self._command(reason="hop_planned")

    # -- command helper ----------------------------------------------------
    def _command(self, *, action: str = "", arrived: bool = False, reason: str = "", detail=None) -> WorldCommand:
        target = ""
        if self.hop_index < len(self.route):
            target = self.route[self.hop_index].dst_map
        elif self.route:
            target = self.route[-1].dst_map
        else:
            target = self.target_map
        return WorldCommand(
            state=self.state.value,
            hop=self.hop_index,
            hops=len(self.route),
            map_id=self._current_map,
            target_map=target,
            action=action,
            arrived=arrived,
            reason=reason,
            detail=detail,
        )

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "current_map": self._current_map,
            "target_map": self.target_map,
            "hops": len(self.route),
            "hop_index": self.hop_index,
            "route": [edge.as_dict() for edge in self.route],
            "tour": list(self.tour),
            "loop": self.loop,
            "reason": self._last_reason,
        }
