"""Combat layer: skill models, AoE clustering and the patrol/combat FSM."""

from .attack_skills import (  # noqa: F401
    SkillSpec,
    find_best_aoe_stand_x,
    hitbox_rect,
    select_skill,
)
from .combat_engine import (  # noqa: F401
    CombatConfig,
    CombatEngine,
    CombatIntent,
    CombatObservation,
    CombatState,
)

__all__ = [
    "SkillSpec",
    "find_best_aoe_stand_x",
    "hitbox_rect",
    "select_skill",
    "CombatConfig",
    "CombatEngine",
    "CombatIntent",
    "CombatObservation",
    "CombatState",
]
