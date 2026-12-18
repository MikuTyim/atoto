"""Skill models (single-target and AoE) with hitbox helpers and 1D clustering.

Hitboxes are expressed in world/local pixels relative to the character's feet,
mirrored by facing. ``find_best_aoe_stand_x`` is a 1D sweep-line that finds the
stand position covering the most mobs so AoE casts are never wasted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class SkillSpec:
    name: str
    key: str = "attack"
    aoe: bool = False
    reach_x: float = 95.0
    behind_x: float = 20.0
    reach_y_up: float = 60.0
    reach_y_down: float = 40.0
    cast_lock_ms: int = 180
    hitbox_w: float = 0.0
    hitbox_h: float = 0.0
    teleport: bool = False

    @classmethod
    def from_dict(cls, payload: dict) -> "SkillSpec":
        payload = payload or {}
        return cls(
            name=str(payload.get("name", "basic") or "basic"),
            key=str(payload.get("key", "attack") or "attack"),
            aoe=bool(payload.get("aoe", False)),
            reach_x=float(payload.get("reach_x", 95.0) or 95.0),
            behind_x=float(payload.get("behind_x", 20.0) or 0.0),
            reach_y_up=float(payload.get("reach_y_up", 60.0) or 0.0),
            reach_y_down=float(payload.get("reach_y_down", 40.0) or 0.0),
            cast_lock_ms=int(payload.get("cast_lock_ms", 180) or 180),
            hitbox_w=float(payload.get("hitbox_w", 0.0) or 0.0),
            hitbox_h=float(payload.get("hitbox_h", 0.0) or 0.0),
            teleport=bool(payload.get("teleport", False)),
        )

    @property
    def cast_lock_sec(self) -> float:
        return max(0.0, self.cast_lock_ms / 1000.0)

    def span(self, facing: int = 1) -> tuple[float, float]:
        """Horizontal coverage relative to the character, honouring facing."""
        forward = max(0.0, self.reach_x)
        back = max(0.0, self.behind_x)
        if facing >= 0:
            return (-back, forward)
        return (-forward, back)

    def covers(self, dx: float, dy: float, *, facing: int = 1) -> bool:
        lo, hi = self.span(facing)
        if not (lo - 1e-6 <= dx <= hi + 1e-6):
            return False
        return -self.reach_y_up - 1e-6 <= dy <= self.reach_y_down + 1e-6

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "key": self.key,
            "aoe": self.aoe,
            "reach_x": self.reach_x,
            "behind_x": self.behind_x,
            "reach_y_up": self.reach_y_up,
            "reach_y_down": self.reach_y_down,
            "cast_lock_ms": self.cast_lock_ms,
        }


def hitbox_rect(
    skill: SkillSpec,
    *,
    origin_x: float,
    origin_y: float,
    facing: int = 1,
) -> tuple[float, float, float, float]:
    """Axis-aligned hitbox ``(x1, y1, x2, y2)`` for preview drawing."""
    lo, hi = skill.span(facing)
    width = skill.hitbox_w or (hi - lo)
    height = skill.hitbox_h or (skill.reach_y_up + skill.reach_y_down)
    if skill.hitbox_w:
        lo = 0.0 if facing >= 0 else -width
        hi = width if facing >= 0 else 0.0
    return (
        origin_x + lo,
        origin_y - skill.reach_y_up,
        origin_x + hi,
        origin_y + max(skill.reach_y_down, height - skill.reach_y_up),
    )


def find_best_aoe_stand_x(
    mob_xs: Iterable[float],
    *,
    origin_x: float = 0.0,
    reach_x: float = 150.0,
    behind_x: float = 40.0,
    facing: int = 1,
    step: float = 1.0,
    max_shift: float = 260.0,
) -> Optional[float]:
    """1D sweep-line: stand X covering the most mobs (ties -> nearest origin)."""
    xs = sorted(float(x) for x in mob_xs)
    if not xs:
        return None
    lo_bound = origin_x - max_shift
    hi_bound = origin_x + max_shift
    # Candidate stands are anchored on each mob's window edges (mirrored by facing).
    forward, back = (reach_x, behind_x) if facing >= 0 else (behind_x, reach_x)
    candidates: set[float] = set()
    for x in xs:
        candidates.add(min(max(x - back, lo_bound), hi_bound))
        candidates.add(min(max(x + forward, lo_bound), hi_bound))
        candidates.add(min(max(x, lo_bound), hi_bound))
    if max_shift > 0:
        steps = int(max_shift / max(step, 1e-3))
        for index in range(-steps, steps + 1):
            candidates.add(origin_x + index * step)

    best_x = None
    best_key = (-1, -1.0)
    for stand in candidates:
        if facing >= 0:
            window_lo, window_hi = stand - behind_x, stand + reach_x
        else:
            window_lo, window_hi = stand - reach_x, stand + behind_x
        covered = 0
        for x in xs:
            if window_lo - 1e-6 <= x <= window_hi + 1e-6:
                covered += 1
            elif x > window_hi:
                break
        key = (covered, -abs(stand - origin_x))
        if key > best_key:
            best_key = key
            best_x = stand
    return best_x


def select_skill(
    skills: Sequence[SkillSpec],
    *,
    mode: str = "coexist",
    mob_count_in_aoe: int = 0,
) -> Optional[SkillSpec]:
    """Pick a skill for the configured mode (``coexist``/``single_only``/``aoe_only``)."""
    singles = [s for s in skills if not s.aoe]
    aoes = [s for s in skills if s.aoe]
    mode = (mode or "coexist").lower()
    if mode == "aoe_only":
        return aoes[0] if aoes else None
    if mode == "single_only":
        return singles[0] if singles else (aoes[0] if aoes else None)
    if mob_count_in_aoe >= 2 and aoes:
        return max(aoes, key=lambda s: s.reach_x)
    if singles:
        return singles[0]
    return aoes[0] if aoes else None
