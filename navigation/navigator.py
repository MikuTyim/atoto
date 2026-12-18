"""Non-blocking platform navigation FSM.

The navigator never sleeps for long: every tick either issues a HID combo and
returns, or does at most one short interruptible rest (~80 ms for narrow-ledge
micro taps). Long waits are represented as deadlines, so an override or a
human keypress can preempt the FSM immediately.

Stability rules (SKILL.md Phase 3):
  * micro-tap alignment only on narrow-to-narrow transitions;
  * atomic ``tap_key`` + ~80 ms settle instead of variable sleeps;
  * directional holds are released on ``EXEC_JUMP`` exit;
  * cliff safety margins are kept while walking on ledges;
  * rope grabs use ``_eff_wx = wx + vx * obs_lag_sec`` and a ~150 ms
    post-jump lockout so low ropes are not grabbed prematurely;
  * any missed landing triggers a cooldown-guarded re-plan.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .path_planner import PathPlanner, PathResult
from .physics import PhysicsProfile
from .platform_graph import Edge, EdgeKind, PlatformGraph


class NavState(str, Enum):
    IDLE = "IDLE"
    PLAN = "PLAN"
    ALIGN = "ALIGN"
    EXEC_WALK = "EXEC_WALK"
    EXEC_JUMP = "EXEC_JUMP"
    EXEC_DROP = "EXEC_DROP"
    EXEC_CLIMB = "EXEC_CLIMB"
    EXEC_TELEPORT = "EXEC_TELEPORT"
    EXEC_PORTAL = "EXEC_PORTAL"
    SETTLE = "SETTLE"
    VERIFY = "VERIFY"
    ARRIVED = "ARRIVED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class NavigatorConfig:
    arrive_tolerance_px: float = 6.0
    align_tolerance_px: float = 4.0
    narrow_ledge_px: float = 40.0
    micro_tap_px: float = 3.0
    micro_tap_rest_sec: float = 0.08
    replan_cooldown_sec: float = 0.4
    settle_timeout_sec: float = 1.1
    jump_timeout_sec: float = 1.2
    climb_timeout_sec: float = 3.0
    teleport_settle_sec: float = 0.39
    portal_settle_sec: float = 0.6
    cliff_margin_px: float = 10.0
    jump_lockout_sec: float = 0.15

    @classmethod
    def from_dict(cls, payload: Optional[dict], physics: Optional[PhysicsProfile] = None) -> "NavigatorConfig":
        payload = payload or {}
        defaults = cls()

        def num(key: str, fallback: float) -> float:
            try:
                return float(payload.get(key, fallback))
            except (TypeError, ValueError):
                return fallback

        return cls(
            arrive_tolerance_px=num("arrive_tolerance_px", defaults.arrive_tolerance_px),
            align_tolerance_px=num("align_tolerance_px", defaults.align_tolerance_px),
            narrow_ledge_px=num("narrow_ledge_px", defaults.narrow_ledge_px),
            micro_tap_px=num("micro_tap_px", defaults.micro_tap_px),
            micro_tap_rest_sec=num("settle_rest_sec", defaults.micro_tap_rest_sec),
            replan_cooldown_sec=num("replan_cooldown_sec", defaults.replan_cooldown_sec),
            settle_timeout_sec=num("settle_timeout_sec", defaults.settle_timeout_sec),
            jump_timeout_sec=num("jump_timeout_sec", defaults.jump_timeout_sec),
            climb_timeout_sec=num("climb_timeout_sec", defaults.climb_timeout_sec),
            teleport_settle_sec=num("post_teleport_settle_sec", defaults.teleport_settle_sec),
            portal_settle_sec=num("portal_settle_sec", defaults.portal_settle_sec),
            cliff_margin_px=num("cliff_margin_px", (physics.cliff_margin_px if physics else defaults.cliff_margin_px)),
            jump_lockout_sec=num(
                "jump_lockout_sec", (physics.rope_grab_lockout_sec if physics else defaults.jump_lockout_sec)
            ),
        )


@dataclass(frozen=True)
class NavObservation:
    now: float
    wx: float
    wy: float = 0.0
    vx: float = 0.0
    platform_id: Optional[int] = None
    ladder_id: Optional[int] = None
    facing: int = 1


@dataclass(frozen=True)
class NavCommand:
    state: str
    direction: int = 0
    action: str = ""
    target_x: float = 0.0
    arrived: bool = False
    reason: str = ""
    edge: Optional[str] = None
    plan_steps: int = 0

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "direction": self.direction,
            "action": self.action,
            "target_x": round(self.target_x, 1),
            "arrived": self.arrived,
            "reason": self.reason,
            "edge": self.edge,
            "plan_steps": self.plan_steps,
        }


class PlatformNavigator:
    """Executes planned edges as a tick-driven state machine."""

    def __init__(
        self,
        actions,
        physics: PhysicsProfile,
        graph: Optional[PlatformGraph] = None,
        planner: Optional[PathPlanner] = None,
        config: Optional[NavigatorConfig] = None,
    ) -> None:
        self.actions = actions
        self.physics = physics
        self.graph = graph
        self.planner = planner or (PathPlanner(graph, physics) if graph is not None else None)
        self.config = config or NavigatorConfig()
        self.state = NavState.IDLE
        self.goal_platform: Optional[int] = None
        self.goal_x = 0.0
        self.path: list[Edge] = []
        self.path_index = 0
        self.last_plan: Optional[PathResult] = None
        self._edge: Optional[Edge] = None
        self._deadline = 0.0
        self._lockout_until = 0.0
        self._next_plan_at = 0.0
        self._last_reason = ""
        self._misses = 0
        self._target_x = 0.0
        self._micro_taps = 0
        self._holding_direction = 0
        self._resume_at = 0.0

    # -- binding -----------------------------------------------------------
    def bind(self, graph: PlatformGraph, planner: Optional[PathPlanner] = None) -> None:
        self.graph = graph
        self.planner = planner or PathPlanner(graph, self.physics)
        self.path = []
        self.path_index = 0
        self._edge = None
        self.state = NavState.IDLE
        self._misses = 0

    def set_goal(self, platform_id: Optional[int], x: float) -> None:
        if platform_id is None:
            self.clear_goal()
            return
        if self.goal_platform != int(platform_id) or abs(self.goal_x - float(x)) > 1.0:
            self.path = []
            self.path_index = 0
            self._edge = None
            self.state = NavState.PLAN
        self.goal_platform = int(platform_id)
        self.goal_x = float(x)

    def clear_goal(self) -> None:
        self.goal_platform = None
        self.path = []
        self.path_index = 0
        self._edge = None
        self.state = NavState.IDLE
        self._release_direction()

    @property
    def exec_state(self) -> str:
        """State string consumed by the minimap tracker (rope anchoring)."""
        return self.state.value

    @property
    def arrived(self) -> bool:
        return self.state is NavState.ARRIVED

    @property
    def active_edge(self) -> Optional[Edge]:
        return self._edge

    # -- control -----------------------------------------------------------
    def reset_transient_on_resume(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else float(now)
        self._holding_direction = 0
        self._micro_taps = 0
        self._lockout_until = now + self.config.jump_lockout_sec
        self._resume_at = now
        if self.state in (NavState.ALIGN, NavState.EXEC_WALK, NavState.EXEC_JUMP, NavState.EXEC_DROP, NavState.EXEC_CLIMB,
                          NavState.EXEC_TELEPORT, NavState.EXEC_PORTAL):
            self.state = NavState.PLAN
            self.path = []
            self.path_index = 0
            self._edge = None

    def _release_direction(self) -> None:
        if self._holding_direction:
            self.actions.set_direction(0)
            self._holding_direction = 0

    def _blocked(self) -> bool:
        return bool(getattr(self.actions, "override_active", False) or getattr(self.actions, "human_paused", False))

    def _rest(self, seconds: float) -> None:
        if seconds > 0:
            self.actions.wait_interruptible(seconds)

    # -- helpers -----------------------------------------------------------
    def _platform_width(self, platform_id: Optional[int]) -> float:
        if self.graph is None or platform_id is None:
            return 1e6
        platform = self.graph.platform(platform_id)
        return 1e6 if platform is None else platform.width

    def _is_narrow(self, platform_id: Optional[int]) -> bool:
        return self._platform_width(platform_id) <= self.config.narrow_ledge_px

    def _cliff_safe_x(self, platform_id: Optional[int], target_x: float) -> float:
        if self.graph is None or platform_id is None:
            return target_x
        platform = self.graph.platform(platform_id)
        if platform is None:
            return target_x
        margin = min(self.config.cliff_margin_px, max(0.0, platform.width * 0.25))
        if platform.width <= 2 * margin:
            return platform.mid_x
        return min(max(target_x, platform.left + margin), platform.right - margin)

    def _walk_towards(self, obs: NavObservation, target_x: float) -> bool:
        """Hold a direction towards ``target_x``; True when within tolerance."""
        dx = target_x - obs.wx
        if abs(dx) <= self.config.arrive_tolerance_px:
            self._release_direction()
            return True
        direction = 1 if dx > 0 else -1
        if direction != self._holding_direction:
            self.actions.set_direction(direction)
            self._holding_direction = direction
        return False

    def _micro_align(self, obs: NavObservation, target_x: float, to_key: str) -> bool:
        """Fine tap alignment for narrow-to-narrow transitions."""
        dx = target_x - obs.wx
        if abs(dx) <= self.config.align_tolerance_px:
            return True
        key = "right" if dx > 0 else "left"
        if dx > self.config.micro_tap_px * 2:
            return self._walk_towards(obs, target_x)
        self._release_direction()
        self.actions.tap_key(key, 0.03, settle_s=self.config.micro_tap_rest_sec)
        self._micro_taps += 1
        return abs(dx) <= self.config.align_tolerance_px

    # -- tick --------------------------------------------------------------
    def tick(self, obs: NavObservation) -> NavCommand:
        if self._blocked():
            self._release_direction()
            return NavCommand(state=self.state.value, reason="paused")

        if self.goal_platform is None:
            if self.state is not NavState.IDLE:
                self._release_direction()
                self.state = NavState.IDLE
            return NavCommand(state=NavState.IDLE.value, reason="no_goal")

        if obs.now < self._resume_at:
            return NavCommand(state=self.state.value, reason="resume_guard")

        try:
            return self._tick_inner(obs)
        except Exception as exc:  # a navigator bug must never strand a held key
            self._release_direction()
            self.actions.release_all()
            self.state = NavState.FAILED
            self._last_reason = f"exception:{exc}"
            return NavCommand(state=self.state.value, reason=self._last_reason)

    def _tick_inner(self, obs: NavObservation) -> NavCommand:
        state = self.state

        if state in (NavState.IDLE, NavState.PLAN, NavState.FAILED):
            if obs.now < self._next_plan_at:
                return self._command(reason="replan_cooldown")
            if not self._ensure_plan(obs):
                return self._command(reason=self._last_reason)
            state = self.state

        if state is NavState.PLAN:
            return self._begin_current_edge(obs)

        if state is NavState.ALIGN:
            return self._tick_align(obs)

        if state is NavState.EXEC_WALK:
            return self._tick_walk(obs)

        if state is NavState.EXEC_JUMP:
            return self._tick_jump(obs)

        if state is NavState.EXEC_DROP:
            return self._tick_drop(obs)

        if state is NavState.EXEC_CLIMB:
            return self._tick_climb(obs)

        if state is NavState.EXEC_TELEPORT:
            return self._tick_teleport(obs)

        if state is NavState.EXEC_PORTAL:
            return self._tick_portal(obs)

        if state is NavState.SETTLE:
            if obs.now >= self._deadline:
                self.state = NavState.VERIFY
            return self._command(reason="settle")

        if state is NavState.VERIFY:
            return self._tick_verify(obs)

        if state is NavState.ARRIVED:
            if self._walk_towards(obs, self._cliff_safe_x(obs.platform_id, self.goal_x)):
                return self._command(arrived=True, reason="arrived")
            return self._command(reason="final_approach")

        return self._command(reason="idle")

    # -- planning ----------------------------------------------------------
    def _ensure_plan(self, obs: NavObservation) -> bool:
        if self.planner is None or self.graph is None:
            self.state = NavState.FAILED
            self._last_reason = "no_graph"
            return False
        result = self.planner.plan(obs.platform_id, obs.wx, self.goal_platform, self.goal_x)
        self.last_plan = result
        if not result.reached:
            self.state = NavState.FAILED
            self._last_reason = result.reason
            self._next_plan_at = obs.now + self.config.replan_cooldown_sec
            return False
        self.path = list(result.edges)
        self.path_index = 0
        self._edge = None
        self.state = NavState.PLAN
        self._last_reason = result.reason
        if not self.path:
            self._target_x = self._cliff_safe_x(obs.platform_id, self.goal_x)
            self.state = NavState.ARRIVED
        return True

    def _advance(self) -> None:
        self.path_index += 1
        self._edge = None
        self._micro_taps = 0
        self.state = NavState.PLAN

    def _current(self) -> Optional[Edge]:
        if 0 <= self.path_index < len(self.path):
            return self.path[self.path_index]
        return None

    def _begin_current_edge(self, obs: NavObservation) -> NavCommand:
        edge = self._current()
        if edge is None:
            self.state = NavState.ARRIVED
            self._release_direction()
            return self._command(arrived=True, reason="path_done")
        self._edge = edge
        self._target_x = edge.takeoff_x
        src_platform = obs.platform_id if obs.platform_id is not None else edge.src
        if edge.kind in (EdgeKind.WALK,):
            self._target_x = edge.landing_x
            self.state = NavState.EXEC_WALK
            return self._command(reason="walk")
        if edge.kind in (EdgeKind.JUMP_UP, EdgeKind.JUMP_SIDE, EdgeKind.JUMP_DROP):
            self.state = NavState.ALIGN
            return self._command(reason="align_for_jump")
        if edge.kind is EdgeKind.WALK_DROP:
            self._deadline = obs.now + self.config.jump_timeout_sec
            self.state = NavState.EXEC_DROP
            return self._command(reason="walk_drop")
        if edge.kind is EdgeKind.CLIMB:
            self._deadline = obs.now + self.config.climb_timeout_sec
            self.state = NavState.EXEC_CLIMB
            return self._command(reason="climb")
        if edge.kind in (EdgeKind.TELEPORT_SIDE, EdgeKind.TELEPORT_DROP):
            self.state = NavState.EXEC_TELEPORT
            return self._command(reason="teleport")
        if edge.kind is EdgeKind.PORTAL:
            self._deadline = obs.now + self.config.jump_timeout_sec
            self.state = NavState.EXEC_PORTAL
            return self._command(reason="portal")
        _ = src_platform
        self._advance()
        return self._command(reason="skip_edge")

    # -- per-state ticks ---------------------------------------------------
    def _tick_walk(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        target = edge.landing_x
        if self._walk_towards(obs, target):
            self._advance()
            return self._command(reason="walk_done")
        return self._command(reason="walking", target_x=target)

    def _tick_jump(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        if obs.now >= self._deadline:
            self._release_direction()
            self.state = NavState.VERIFY
            return self._command(reason="jump_timeout")
        if obs.platform_id == edge.dst:
            self._release_direction()
            self.state = NavState.VERIFY
            return self._command(reason="jump_landed")
        return self._command(reason="airborne")

    def _tick_drop(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        if self._walk_towards(obs, edge.landing_x):
            if obs.now >= self._deadline:
                self.state = NavState.VERIFY
                return self._command(reason="drop_timeout")
            return self._command(reason="dropping")
        if obs.platform_id == edge.dst:
            self._release_direction()
            self.state = NavState.VERIFY
            return self._command(reason="drop_landed")
        return self._command(reason="walk_off_edge", target_x=edge.landing_x)

    def _tick_climb(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        rope = self.graph.rope(edge.rope_id) if self.graph is not None else None
        rope_x = rope.x if rope is not None else edge.takeoff_x
        eff_wx = self.physics.effective_wx(obs.wx, obs.vx)
        if obs.now < self._lockout_until and edge.landing_y < edge.takeoff_y:
            return self._command(reason="grab_lockout")
        if abs(eff_wx - rope_x) > self.config.align_tolerance_px:
            narrow = self._is_narrow(obs.platform_id)
            if narrow:
                self._micro_align(obs, rope_x, "rope")
            else:
                self._walk_towards(obs, rope_x)
            return self._command(reason="align_rope", target_x=rope_x)
        self._release_direction()
        if "up" not in self.actions.held_keys:
            self.actions.key_down("up")
        if obs.now >= self._deadline:
            self.actions.key_up("up")
            self.state = NavState.VERIFY
            return self._command(reason="climb_timeout")
        if abs(obs.wy - edge.landing_y) <= 18.0 or obs.platform_id == edge.dst:
            self.actions.key_up("up")
            self.state = NavState.VERIFY
            return self._command(reason="climb_done")
        return self._command(reason="climbing", action="up", target_x=rope_x)

    def _tick_teleport(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        direction = 1 if edge.landing_x > edge.takeoff_x else -1
        if abs(obs.wx - edge.takeoff_x) > self.config.align_tolerance_px:
            self._walk_towards(obs, edge.takeoff_x)
            return self._command(reason="align_teleport", target_x=edge.takeoff_x)
        self._release_direction()
        key = "right" if direction > 0 else "left"
        # Atomic dir + teleport so the game samples both in the same frame.
        self.actions.press_combo([("down", key), ("down", "teleport"), ("up", "teleport"), ("up", key)])
        self._deadline = obs.now + self.config.teleport_settle_sec
        self.state = NavState.SETTLE
        return self._command(reason="teleport_cast", action="teleport")

    def _tick_portal(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        if self._walk_towards(obs, edge.takeoff_x):
            self._release_direction()
            if obs.now >= self._deadline:
                self.actions.tap_key("up", 0.05, settle_s=0.05)
                self._deadline = obs.now + self.config.portal_settle_sec
                self.state = NavState.SETTLE
                return self._command(reason="portal_enter", action="up")
        return self._command(reason="approach_portal", target_x=edge.takeoff_x)

    def _tick_verify(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        if obs.platform_id == edge.dst:
            self._misses = 0
            self._advance()
            return self._command(reason="verified")
        self._misses += 1
        self._next_plan_at = obs.now + self.config.replan_cooldown_sec
        self.state = NavState.PLAN
        self.path = []
        self.path_index = 0
        self._edge = None
        self._last_reason = "landing_missed"
        return self._command(reason="landing_missed")

    # -- jump commit -------------------------------------------------------
    def _commit_jump(self, obs: NavObservation, edge: Edge) -> NavCommand:
        """Align, then commit a jump/drop combo for ``edge``."""
        source_narrow = self._is_narrow(obs.platform_id)
        target_narrow = self._is_narrow(edge.dst)
        aligned = False
        if source_narrow and target_narrow:
            aligned = self._micro_align(obs, edge.takeoff_x, "jump")
        else:
            # Generous landing margin: plain hold is fine, no micro taps.
            aligned = self._walk_towards(obs, edge.takeoff_x)
        if not aligned:
            return self._command(reason="align_jump", target_x=edge.takeoff_x)

        self._release_direction()
        direction = 1 if edge.landing_x >= edge.takeoff_x else -1
        key = "right" if direction > 0 else "left"
        self.actions.press_combo([("down", key), ("down", "jump"), ("up", "jump")])
        # Keep the direction held for the air time, then release on exit.
        self.actions.wait_interruptible(min(0.06, self.physics.air_time_level * 0.25))
        self.actions.set_direction(0)
        self._lockout_until = obs.now + self.config.jump_lockout_sec
        self._deadline = obs.now + max(self.physics.air_time_level, self.config.jump_timeout_sec)
        self.state = NavState.EXEC_JUMP
        return self._command(reason="jump_commit", action="jump")

    def _tick_align(self, obs: NavObservation) -> NavCommand:
        edge = self._edge
        if edge is None:
            self._advance()
            return self._command(reason="no_edge")
        return self._commit_jump(obs, edge)

    # -- command helpers ---------------------------------------------------
    def _command(
        self,
        *,
        direction: Optional[int] = None,
        action: str = "",
        target_x: Optional[float] = None,
        arrived: bool = False,
        reason: str = "",
    ) -> NavCommand:
        edge = self._edge
        return NavCommand(
            state=self.state.value,
            direction=self._holding_direction if direction is None else int(direction),
            action=action,
            target_x=self._target_x if target_x is None else float(target_x),
            arrived=arrived,
            reason=reason,
            edge=edge.kind.value if edge is not None else None,
            plan_steps=len(self.path) - self.path_index,
        )

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "goal_platform": self.goal_platform,
            "goal_x": round(self.goal_x, 1),
            "path_steps": len(self.path),
            "path_index": self.path_index,
            "remaining": [edge.as_dict() for edge in self.path[self.path_index :][:8]],
            "misses": self._misses,
            "reason": self._last_reason,
            "holding_direction": self._holding_direction,
            "plan": self.last_plan.as_dict() if self.last_plan else None,
        }
