"""Unified patrol + combat FSM with anti-oscillation guards.

Guarantees (SKILL.md Phase 5):
  * empty custom platform list falls back to all mob-spawning platforms;
    ``sweeps=0`` means infinite cycles, and disabling auto-combat runs pure
    platform patrol on the same schedule;
  * ``hold-attack-while-valid`` keeps the attack key down through a short empty
    grace window, while movement keys are gated inside ``CAST_LOCK``;
  * a post-teleport settle barrier prevents stale pre-teleport frames from
    dragging the character backwards;
  * chase targets are committed with a bounded budget, TTL and abort cooldown so
    the character cannot ping-pong between two mobs;
  * sweep waypoints advance monotonically;
  * ``reset_transient_state_on_resume`` wipes stale keys/locks after an override
    or human pause.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional, Sequence

from .attack_skills import SkillSpec, find_best_aoe_stand_x, select_skill


class CombatState(str, Enum):
    IDLE = "IDLE"
    PATROL = "PATROL"
    CHASE = "CHASE"
    ATTACK = "ATTACK"
    CAST_LOCK = "CAST_LOCK"
    POST_TP_SETTLE = "POST_TP_SETTLE"
    PAUSED = "PAUSED"
    SWEEPS_DONE = "SWEEPS_DONE"


@dataclass(frozen=True)
class CombatConfig:
    enabled: bool = True
    mode: str = "coexist"
    patrol_platforms: tuple[int, ...] = ()
    sweeps: int = 0
    hold_attack_empty_grace_ms: int = 100
    cast_lock_ms: int = 180
    post_teleport_settle_sec: float = 0.39
    chase_lock_ttl_sec: float = 0.8
    chase_budget_sec: float = 1.6
    chase_abort_cooldown_sec: float = 1.2
    flip_guard_sec: float = 0.18
    flip_hysteresis_px: float = 12.0
    attack_range_px: float = 110.0
    arrive_tolerance_px: float = 8.0
    use_teleport: bool = False
    teleport_span_x: float = 150.0
    skills: tuple[SkillSpec, ...] = ()

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "CombatConfig":
        payload = payload or {}
        skills = tuple(SkillSpec.from_dict(item) for item in payload.get("skills") or [] if isinstance(item, dict))
        if not skills:
            skills = (SkillSpec(name="basic"),)
        platforms = payload.get("patrol_platforms") or []
        try:
            patrol = tuple(int(p) for p in platforms)
        except (TypeError, ValueError):
            patrol = ()
        return cls(
            enabled=bool(payload.get("enabled", True)),
            mode=str(payload.get("mode", "coexist") or "coexist"),
            patrol_platforms=patrol,
            sweeps=int(payload.get("sweeps", 0) or 0),
            hold_attack_empty_grace_ms=int(payload.get("hold_attack_empty_grace_ms", 100) or 0),
            cast_lock_ms=int(payload.get("cast_lock_ms", 180) or 0),
            post_teleport_settle_sec=float(payload.get("post_teleport_settle_sec", 0.39) or 0.0),
            chase_lock_ttl_sec=float(payload.get("chase_lock_ttl_sec", 0.8) or 0.0),
            chase_budget_sec=float(payload.get("chase_budget_sec", 1.6) or 0.0),
            chase_abort_cooldown_sec=float(payload.get("chase_abort_cooldown_sec", 1.2) or 0.0),
            flip_guard_sec=float(payload.get("flip_guard_sec", 0.18) or 0.0),
            flip_hysteresis_px=float(payload.get("flip_hysteresis_px", 12.0) or 0.0),
            attack_range_px=float(payload.get("attack_range_px", 110.0) or 0.0),
            arrive_tolerance_px=float(payload.get("arrive_tolerance_px", 8.0) or 0.0),
            use_teleport=bool(payload.get("use_teleport", False)),
            teleport_span_x=float(payload.get("teleport_span_x", 150.0) or 0.0),
            skills=skills,
        )


@dataclass(frozen=True)
class CombatObservation:
    now: float
    wx: float
    wy: float = 0.0
    vx: float = 0.0
    facing: int = 1
    platform_id: Optional[int] = None
    mobs: tuple[tuple[float, float], ...] = ()
    mobs_dying: int = 0
    drops: int = 0
    localization_valid: bool = True
    hp_pct: float = 1.0
    map_id: str = ""


@dataclass(frozen=True)
class CombatIntent:
    state: str
    direction: int = 0
    attack_key: str = ""
    holding_attack: bool = False
    target_x: Optional[float] = None
    skill: str = ""
    sweep_index: int = 0
    action: str = ""
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "direction": self.direction,
            "attack_key": self.attack_key,
            "holding": self.holding_attack,
            "target_x": None if self.target_x is None else round(self.target_x, 1),
            "skill": self.skill,
            "sweep_index": self.sweep_index,
            "action": self.action,
            "reason": self.reason,
        }


class CombatEngine:
    """Tick-driven combat/patrol controller."""

    def __init__(
        self,
        config: CombatConfig,
        *,
        actions=None,
        navigator=None,
        platform_centers: Optional[dict[int, float]] = None,
        default_patrol: Iterable[int] = (),
    ) -> None:
        self.config = config
        self.actions = actions
        self.navigator = navigator
        self.platform_centers = dict(platform_centers or {})
        self._default_patrol = tuple(int(p) for p in default_patrol)
        self.enabled = config.enabled

        self.state = CombatState.IDLE
        self._attack_key = ""
        self._cast_lock_until = 0.0
        self._post_tp_until = 0.0
        self._last_valid_at = 0.0
        self._chase_dir = 0
        self._chase_until = 0.0
        self._chase_budget_until = 0.0
        self._chase_cooldown_until = 0.0
        self._flip_guard_until = 0.0
        self._sweep_index = 0
        self._sweep_count = 0
        self._last_target_x: Optional[float] = None
        self._last_intent = CombatIntent(state=CombatState.IDLE.value, reason="init")
        self.attacks = 0
        self.chases = 0
        self.teleports = 0

    # -- configuration -----------------------------------------------------
    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not enabled:
            self._release_attack()

    def set_mode(self, mode: str) -> None:
        self.config = CombatConfig(**{**self.config.__dict__, "mode": mode})

    def set_patrol_platforms(self, platform_ids: Iterable[int]) -> None:
        self.config = CombatConfig(**{**self.config.__dict__, "patrol_platforms": tuple(int(p) for p in platform_ids)})
        self._sweep_index = 0
        self._sweep_count = 0

    def set_skill(self, skill: SkillSpec) -> None:
        skills = [s for s in self.config.skills if s.name != skill.name] + [skill]
        self.config = CombatConfig(**{**self.config.__dict__, "skills": tuple(skills)})

    def set_platform_centers(self, centers: dict[int, float], default_patrol: Iterable[int] = ()) -> None:
        self.platform_centers = dict(centers)
        if default_patrol:
            self._default_patrol = tuple(int(p) for p in default_patrol)

    @property
    def patrol_ids(self) -> tuple[int, ...]:
        return self.config.patrol_platforms or self._default_patrol

    # -- transient reset ---------------------------------------------------
    def reset_transient_state_on_resume(self, now: float) -> None:
        self._release_attack()
        self._cast_lock_until = 0.0
        self._post_tp_until = 0.0
        self._chase_dir = 0
        self._chase_until = 0.0
        self._chase_budget_until = 0.0
        self._flip_guard_until = 0.0
        self._last_target_x = None
        self.state = CombatState.IDLE
        self._last_intent = CombatIntent(state=self.state.value, reason="reset_on_resume")

    # -- action plumbing ---------------------------------------------------
    def _release_attack(self) -> None:
        if self.actions is not None and self._attack_key:
            self.actions.key_up(self._attack_key)
        self._attack_key = ""

    def _set_direction(self, direction: int) -> None:
        if direction == 0:
            if self.actions is not None:
                self.actions.set_direction(0)
            return
        if self.actions is not None:
            self.actions.set_direction(direction)

    def _hold_attack(self, skill: SkillSpec, now: float) -> None:
        if self.actions is not None:
            if self._attack_key != skill.key:
                if self._attack_key:
                    self.actions.key_up(self._attack_key)
                self.actions.key_down(skill.key)
            elif skill.key not in self.actions.held_keys:
                self.actions.key_down(skill.key)
        self._attack_key = skill.key
        self._cast_lock_until = now + max(skill.cast_lock_sec, self.config.cast_lock_ms / 1000.0)
        self.attacks += 1

    # -- tick --------------------------------------------------------------
    def tick(self, obs: CombatObservation) -> CombatIntent:
        now = obs.now
        if not self.enabled:
            self._release_attack()
            self._set_direction(0)
            self.state = CombatState.IDLE
            return self._intent(reason="disabled")

        if self._paused():
            self.reset_transient_state_on_resume(now)
            self.state = CombatState.PAUSED
            return self._intent(reason="paused")

        if now < self._post_tp_until:
            self._release_attack()
            self.state = CombatState.POST_TP_SETTLE
            return self._intent(reason="post_teleport_settle")

        if now < self._cast_lock_until:
            self.state = CombatState.CAST_LOCK
            return self._intent(reason="cast_lock")

        mobs = obs.mobs if obs.localization_valid else ()
        if mobs:
            self._last_valid_at = now

        target = self._pick_target(obs, mobs)
        if target is not None:
            return self._engage(obs, target)

        grace = self.config.hold_attack_empty_grace_ms / 1000.0
        if self._attack_key and (now - self._last_valid_at) <= grace:
            self.state = CombatState.ATTACK
            return self._intent(reason="hold_attack_grace")

        self._release_attack()
        self._set_direction(0)
        return self._patrol(obs)

    def _paused(self) -> bool:
        if self.actions is None:
            return False
        return bool(getattr(self.actions, "override_active", False) or getattr(self.actions, "human_paused", False))

    def _pick_target(self, obs: CombatObservation, mobs: Sequence[tuple[float, float]]) -> Optional[tuple[float, float]]:
        if not mobs:
            return None
        vertical = max(skill.reach_y_up + skill.reach_y_down for skill in self.config.skills) if self.config.skills else 100.0
        candidates = []
        for mob in mobs:
            mx, my = float(mob[0]), float(mob[1])
            if abs(my - obs.wy) > vertical:
                continue
            candidates.append((abs(mx - obs.wx), mx, my))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1], candidates[0][2]

    def _engage(self, obs: CombatObservation, target: tuple[float, float]) -> CombatIntent:
        now = obs.now
        target_x, target_y = target
        self._last_target_x = target_x

        aoe_stand = None
        aoe_skill = next((s for s in self.config.skills if s.aoe), None)
        if aoe_skill is not None:
            aoe_stand = find_best_aoe_stand_x(
                [m[0] for m in obs.mobs],
                origin_x=obs.wx,
                reach_x=aoe_skill.reach_x,
                behind_x=aoe_skill.behind_x,
                facing=obs.facing,
                step=4.0,
            )
        covered = 0
        if aoe_skill is not None and aoe_stand is not None:
            covered = sum(1 for m in obs.mobs if aoe_skill.covers(m[0] - aoe_stand, m[1] - obs.wy, facing=obs.facing))

        skill = select_skill(self.config.skills, mode=self.config.mode, mob_count_in_aoe=covered)
        if skill is None:
            self.state = CombatState.IDLE
            return self._intent(reason="no_skill")

        stand_x = aoe_stand if (skill.aoe and aoe_stand is not None) else target_x
        dx = stand_x - obs.wx
        dy = target_y - obs.wy

        if skill.covers(dx, dy, facing=obs.facing):
            if (dx > 0 and obs.facing < 0) or (dx < 0 and obs.facing > 0) or abs(dx) > 6.0:
                turn_key = "right" if dx > 0 else "left"
                if abs(dx) > 6.0 and self.actions is not None:
                    self.actions.set_direction(1 if dx > 0 else -1)
                elif self.actions is not None:
                    self.actions.tap_key(turn_key, 0.02)
            self._hold_attack(skill, now)
            self.state = CombatState.ATTACK
            return self._intent(
                attack_key=skill.key,
                holding_attack=True,
                target_x=target_x,
                skill=skill.name,
                reason="attack",
            )

        if (
            self.config.use_teleport
            and abs(dx) > self.config.attack_range_px
            and abs(dx) <= max(self.config.teleport_span_x, self.config.attack_range_px)
            and abs(dy) <= 40.0
            and self.actions is not None
        ):
            key = "right" if dx > 0 else "left"
            self._release_attack()
            self.actions.press_combo([("down", key), ("down", "teleport"), ("up", "teleport"), ("up", key)])
            self._post_tp_until = now + self.config.post_teleport_settle_sec
            self.teleports += 1
            self.state = CombatState.POST_TP_SETTLE
            return self._intent(action="teleport", reason="teleport_engage", target_x=target_x)

        return self._chase(obs, stand_x)

    def _chase(self, obs: CombatObservation, target_x: float) -> CombatIntent:
        now = obs.now
        dx = target_x - obs.wx
        if now < self._chase_cooldown_until:
            self._set_direction(0)
            self.state = CombatState.CHASE
            return self._intent(reason="chase_cooldown", target_x=target_x)

        if self._chase_budget_until <= 0.0:
            self._chase_budget_until = now + self.config.chase_budget_sec
        if now > self._chase_budget_until:
            self._chase_budget_until = 0.0
            self._chase_cooldown_until = now + self.config.chase_abort_cooldown_sec
            self._chase_dir = 0
            self._set_direction(0)
            self.state = CombatState.PATROL
            return self._intent(reason="chase_budget_exhausted")

        direction = 1 if dx > 0 else -1
        if self._chase_dir and direction != self._chase_dir:
            # Anti-oscillation: honour the commit window unless the target moved far.
            if now < self._flip_guard_until and abs(dx) < self.config.flip_hysteresis_px:
                direction = self._chase_dir
        if direction != self._chase_dir:
            self._chase_dir = direction
            self._flip_guard_until = now + self.config.flip_guard_sec
            self._chase_until = now + self.config.chase_lock_ttl_sec
            self.chases += 1
        self._release_attack()
        self._set_direction(direction)
        self.state = CombatState.CHASE
        return self._intent(direction=direction, reason="chase", target_x=target_x)

    def _patrol(self, obs: CombatObservation) -> CombatIntent:
        ids = self.patrol_ids
        if not ids:
            self.state = CombatState.IDLE
            return self._intent(reason="no_patrol")

        if self._sweep_index >= len(ids):
            self._sweep_count += 1
            if self.config.sweeps and self._sweep_count >= self.config.sweeps:
                self.state = CombatState.SWEEPS_DONE
                self._set_direction(0)
                return self._intent(reason="sweeps_done")
            self._sweep_index = 0

        platform_id = ids[self._sweep_index]
        if obs.platform_id != platform_id:
            target = self.platform_centers.get(platform_id)
            if self.navigator is not None and target is not None:
                self.navigator.set_goal(platform_id, target)
            self._set_direction(0)
            self.state = CombatState.PATROL
            return self._intent(reason="transit_platform", target_x=target)

        target_x = self.platform_centers.get(platform_id, obs.wx)
        dx = target_x - obs.wx
        if abs(dx) <= self.config.arrive_tolerance_px:
            self._sweep_index += 1
            self._set_direction(0)
            self.state = CombatState.PATROL
            return self._intent(reason="sweep_advance", target_x=target_x)
        direction = 1 if dx > 0 else -1
        self._set_direction(direction)
        self.state = CombatState.PATROL
        return self._intent(direction=direction, reason="patrol_walk", target_x=target_x)

    # -- intent ------------------------------------------------------------
    def _intent(
        self,
        *,
        direction: int = 0,
        attack_key: str = "",
        holding_attack: bool = False,
        target_x: Optional[float] = None,
        skill: str = "",
        action: str = "",
        reason: str = "",
    ) -> CombatIntent:
        intent = CombatIntent(
            state=self.state.value,
            direction=direction,
            attack_key=attack_key,
            holding_attack=holding_attack,
            target_x=target_x,
            skill=skill,
            sweep_index=self._sweep_index,
            action=action,
            reason=reason,
        )
        self._last_intent = intent
        return intent

    @property
    def last_intent(self) -> CombatIntent:
        return self._last_intent

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "enabled": self.enabled,
            "mode": self.config.mode,
            "sweep_index": self._sweep_index,
            "sweep_cycles": self._sweep_count,
            "patrol_platforms": list(self.patrol_ids),
            "attacks": self.attacks,
            "chases": self.chases,
            "teleports": self.teleports,
            "intent": self._last_intent.as_dict(),
            "skills": [skill.as_dict() for skill in self.config.skills],
        }
