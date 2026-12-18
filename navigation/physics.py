"""Calibrated physics model and reachability math.

All constants live in ``config/physics_profile.json``; nothing here hardcodes a
platform id or a map. Speeds scale with the character's speed percentage, and
teleport distances scale with the teleport skill level.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional

# Climb speed is a game constant (px/s) used only for edge cost estimation.
CLIMB_SPEED_PX = 110.0
DEFAULT_SPEED_PCT_RANGE = (50.0, 200.0)


@dataclass(frozen=True)
class PhysicsProfile:
    gravity: float = 2000.0
    jump_vy0: float = -555.0
    max_fall_speed: float = 670.0
    walk_speed: float = 125.0
    character_speed_pct: float = 100.0
    jump_speed_pct: float = 100.0
    feet_offset: float = 56.0
    obs_lag_sec: float = 0.115
    teleport_dist_x: float = 150.0
    teleport_dist_y: float = 0.0
    down_jump_press_sec: float = 0.06
    down_jump_hold_sec: float = 0.12
    down_jump_settle_sec: float = 0.2
    cliff_margin_px: float = 10.0
    rope_grab_lockout_sec: float = 0.15
    landing_tolerance_px: float = 14.0
    speed_pct_min: float = DEFAULT_SPEED_PCT_RANGE[0]
    speed_pct_max: float = DEFAULT_SPEED_PCT_RANGE[1]

    # -- construction ------------------------------------------------------
    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "PhysicsProfile":
        payload = payload or {}
        bounds = payload.get("speed_pct_range") or DEFAULT_SPEED_PCT_RANGE
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            lo, hi = DEFAULT_SPEED_PCT_RANGE
        defaults = cls()

        def num(key: str, fallback: float) -> float:
            try:
                value = float(payload.get(key, fallback))
            except (TypeError, ValueError):
                return fallback
            return fallback if value != value else value

        return cls(
            gravity=num("gravity", defaults.gravity),
            jump_vy0=num("jump_vy0", defaults.jump_vy0),
            max_fall_speed=num("max_fall_speed", defaults.max_fall_speed),
            walk_speed=num("walk_speed", defaults.walk_speed),
            character_speed_pct=num("character_speed_pct", defaults.character_speed_pct),
            jump_speed_pct=num("jump_speed_pct", defaults.jump_speed_pct),
            feet_offset=num("feet_offset", defaults.feet_offset),
            obs_lag_sec=num("obs_lag_sec", defaults.obs_lag_sec),
            teleport_dist_x=num("teleport_dist_x", defaults.teleport_dist_x),
            teleport_dist_y=num("teleport_dist_y", defaults.teleport_dist_y),
            down_jump_press_sec=num("down_jump_press_sec", defaults.down_jump_press_sec),
            down_jump_hold_sec=num("down_jump_hold_sec", defaults.down_jump_hold_sec),
            down_jump_settle_sec=num("down_jump_settle_sec", defaults.down_jump_settle_sec),
            cliff_margin_px=num("cliff_margin_px", defaults.cliff_margin_px),
            rope_grab_lockout_sec=num("rope_grab_lockout_sec", defaults.rope_grab_lockout_sec),
            landing_tolerance_px=num("landing_tolerance_px", defaults.landing_tolerance_px),
            speed_pct_min=lo,
            speed_pct_max=hi,
        )

    @classmethod
    def from_json(cls, path: str) -> "PhysicsProfile":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def with_speed_pct(self, pct: float) -> "PhysicsProfile":
        clamped = min(max(float(pct), self.speed_pct_min), self.speed_pct_max)
        return PhysicsProfile(**{**self.__dict__, "character_speed_pct": clamped})

    # -- derived quantities ------------------------------------------------
    @property
    def speed_factor(self) -> float:
        pct = min(max(self.character_speed_pct, self.speed_pct_min), self.speed_pct_max)
        return pct / 100.0

    @property
    def walk_speed_px(self) -> float:
        return self.walk_speed * self.speed_factor

    @property
    def jump_velocity(self) -> float:
        """Initial vertical velocity (negative = up), scaled by jump speed %."""
        factor = math.sqrt(max(self.jump_speed_pct, 1.0) / 100.0)
        return self.jump_vy0 * factor

    @property
    def jump_apex_time(self) -> float:
        return abs(self.jump_velocity) / max(self.gravity, 1e-3)

    @property
    def jump_height(self) -> float:
        return self.jump_velocity ** 2 / (2.0 * max(self.gravity, 1e-3))

    @property
    def air_time_level(self) -> float:
        return 2.0 * self.jump_apex_time

    @property
    def jump_reach_x(self) -> float:
        return self.walk_speed_px * self.air_time_level

    # -- reachability ------------------------------------------------------
    def air_time_to_fall(self, drop_px: float) -> float:
        """Time to fall ``drop_px`` (positive = downwards) from a standing jump."""
        drop = max(0.0, float(drop_px))
        v0 = self.jump_velocity
        g = max(self.gravity, 1e-3)
        return (-v0 + math.sqrt(max(v0 * v0 + 2.0 * g * drop, 0.0))) / g

    def air_time_to_rise(self, rise_px: float) -> Optional[float]:
        """Time when a jump first reaches ``rise_px`` above takeoff, or None."""
        rise = max(0.0, float(rise_px))
        if rise > self.jump_height:
            return None
        v0 = self.jump_velocity
        g = max(self.gravity, 1e-3)
        disc = v0 * v0 - 2.0 * g * rise
        if disc < 0:
            return None
        return (-v0 - math.sqrt(disc)) / g

    def can_jump_up(self, rise_px: float, dx_px: float = 0.0, *, margin_px: float = 8.0) -> bool:
        if rise_px > self.jump_height - margin_px:
            return False
        t = self.air_time_to_rise(rise_px)
        if t is None:
            return False
        return abs(dx_px) <= self.walk_speed_px * t * 0.92

    def can_jump_side(self, dy_px: float, dx_px: float, *, margin_px: float = 8.0) -> bool:
        dx = abs(dx_px)
        if dy_px >= 0:
            return dx <= self.jump_reach_x * 0.92
        return self.can_jump_up(-dy_px, dx, margin_px=margin_px)

    def can_drop(self, drop_px: float, dx_px: float, *, margin_px: float = 8.0) -> bool:
        """Walking off an edge and falling onto a platform ``drop_px`` below."""
        if drop_px <= 0:
            return abs(dx_px) <= self.jump_reach_x * 0.92
        t = self.air_time_to_fall(drop_px)
        return abs(dx_px) <= self.walk_speed_px * t * 0.92

    def effective_wx(self, wx: float, vx: float) -> float:
        """Lag-compensated X used for rope-grab timing decisions."""
        return float(wx) + float(vx) * self.obs_lag_sec

    def teleport_span(self, axis: str = "x", *, skill_pct: float = 100.0) -> float:
        base = self.teleport_dist_x if axis == "x" else self.teleport_dist_y
        return base * (float(skill_pct) / 100.0)

    def teleport_fits(self, dx: float, dy: float) -> bool:
        return abs(dx) <= self.teleport_span("x") and abs(dy) <= max(self.teleport_span("y"), 1.0)

    # -- timings -----------------------------------------------------------
    @property
    def settle_after_jump_sec(self) -> float:
        return 0.08

    @property
    def post_jump_lockout_sec(self) -> float:
        return max(0.0, self.rope_grab_lockout_sec)

    def as_dict(self) -> dict:
        payload = dict(self.__dict__)
        payload.update(
            {
                "walk_speed_px": round(self.walk_speed_px, 2),
                "jump_height": round(self.jump_height, 2),
                "jump_reach_x": round(self.jump_reach_x, 2),
                "air_time_level": round(self.air_time_level, 4),
            }
        )
        return payload
