"""Combat FSM tests: skills, AoE clustering, anti-oscillation, sweeps."""

from __future__ import annotations

import unittest

from combat.attack_skills import SkillSpec, find_best_aoe_stand_x, hitbox_rect, select_skill
from combat.combat_engine import CombatConfig, CombatEngine, CombatObservation, CombatState


class FakeActions:
    def __init__(self) -> None:
        self.override_active = False
        self.human_paused = False
        self.direction = 0
        self.held: set[str] = set()
        self.direction_changes = 0
        self.combos: list[tuple] = []
        self.taps: list[str] = []

    def set_direction(self, direction: int) -> bool:
        if direction != self.direction:
            self.direction_changes += 1
        self.direction = int(direction)
        return True

    def key_down(self, action: str, **_kwargs) -> bool:
        self.held.add(action)
        return True

    def key_up(self, action: str, **_kwargs) -> bool:
        self.held.discard(action)
        return True

    def tap_key(self, action: str, duration_s: float = 0.03, **_kwargs) -> bool:
        self.taps.append(action)
        return True

    def press_combo(self, sequence, **_kwargs) -> bool:
        self.combos.append(tuple(sequence))
        return True

    @property
    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.held))

    def wait_interruptible(self, duration_s: float) -> bool:
        return False

    def release_all(self, **_kwargs) -> bool:
        self.held.clear()
        self.direction = 0
        return True


SINGLE = SkillSpec(name="basic", key="attack", reach_x=100.0, behind_x=20.0, reach_y_up=60.0, reach_y_down=40.0, cast_lock_ms=100)
AOE = SkillSpec(name="aoe", key="skill_1", aoe=True, reach_x=160.0, behind_x=40.0, cast_lock_ms=300)


class SkillTest(unittest.TestCase):
    def test_span_mirrors_with_facing(self) -> None:
        self.assertEqual(SINGLE.span(1), (-20.0, 100.0))
        self.assertEqual(SINGLE.span(-1), (-100.0, 20.0))

    def test_covers_respects_vertical_band(self) -> None:
        self.assertTrue(SINGLE.covers(50.0, 10.0, facing=1))
        self.assertFalse(SINGLE.covers(50.0, 300.0, facing=1))
        self.assertFalse(SINGLE.covers(-80.0, 0.0, facing=1))

    def test_hitbox_rect_mirrors(self) -> None:
        right = hitbox_rect(SINGLE, origin_x=100.0, origin_y=400.0, facing=1)
        left = hitbox_rect(SINGLE, origin_x=100.0, origin_y=400.0, facing=-1)
        self.assertAlmostEqual(right[0], 80.0)
        self.assertAlmostEqual(right[2], 200.0)
        self.assertAlmostEqual(left[0], 0.0)
        self.assertAlmostEqual(left[2], 120.0)

    def test_aoe_stand_finds_cluster(self) -> None:
        stand = find_best_aoe_stand_x([100.0, 130.0, 600.0], origin_x=0.0, reach_x=160.0, behind_x=40.0, step=4.0)
        self.assertIsNotNone(stand)
        assert stand is not None
        covered = sum(1 for x in (100.0, 130.0) if stand - 40.0 <= x <= stand + 160.0)
        self.assertEqual(covered, 2)

    def test_select_skill_modes(self) -> None:
        self.assertIs(select_skill([SINGLE, AOE], mode="single_only"), SINGLE)
        self.assertIs(select_skill([SINGLE, AOE], mode="aoe_only"), AOE)
        self.assertIs(select_skill([SINGLE, AOE], mode="coexist", mob_count_in_aoe=3), AOE)
        self.assertIs(select_skill([SINGLE, AOE], mode="coexist", mob_count_in_aoe=1), SINGLE)
        self.assertIsNone(select_skill([], mode="coexist"))


class CombatEngineTest(unittest.TestCase):
    def make_engine(self, **overrides) -> tuple[CombatEngine, FakeActions]:
        payload = {
            "enabled": True,
            "mode": "coexist",
            "hold_attack_empty_grace_ms": 100,
            "cast_lock_ms": 120,
            "post_teleport_settle_sec": 0.39,
            "chase_budget_sec": 0.5,
            "chase_abort_cooldown_sec": 0.5,
            "flip_guard_sec": 0.2,
            "flip_hysteresis_px": 12.0,
            "arrive_tolerance_px": 8.0,
            "skills": [
                {"name": "basic", "key": "attack", "reach_x": 100, "behind_x": 20, "cast_lock_ms": 120},
                {"name": "aoe", "key": "skill_1", "aoe": True, "reach_x": 160, "behind_x": 40, "cast_lock_ms": 120},
            ],
        }
        payload.update(overrides)
        actions = FakeActions()
        engine = CombatEngine(
            CombatConfig.from_dict(payload),
            actions=actions,
            platform_centers={0: 100.0, 1: 500.0},
            default_patrol=(0, 1),
        )
        return engine, actions

    def test_attack_in_reach_holds_key(self) -> None:
        engine, actions = self.make_engine()
        intent = engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        self.assertEqual(intent.state, CombatState.ATTACK.value)
        self.assertIn("attack", actions.held)
        self.assertIn(intent.skill, ("basic", "aoe"))

    def test_cast_lock_gates_movement(self) -> None:
        engine, actions = self.make_engine()
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        directions_before = actions.direction_changes
        intent = engine.tick(CombatObservation(now=1.05, wx=100.0, wy=400.0, platform_id=0, mobs=((400.0, 400.0),)))
        self.assertEqual(intent.state, CombatState.CAST_LOCK.value)
        self.assertEqual(actions.direction_changes, directions_before)

    def test_hold_attack_grace_keeps_key_down(self) -> None:
        engine, actions = self.make_engine(hold_attack_empty_grace_ms=400)
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        self.assertIn("attack", actions.held)
        engine.tick(CombatObservation(now=1.2, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        self.assertIn("attack", actions.held)
        self.assertEqual(engine.state, CombatState.ATTACK)

    def test_attack_released_after_grace(self) -> None:
        engine, actions = self.make_engine()
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        engine.tick(CombatObservation(now=1.5, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        self.assertNotIn("attack", actions.held)

    def test_anti_oscillation_limits_flips(self) -> None:
        engine, actions = self.make_engine()
        targets = (104.0, 96.0)
        flips = 0
        previous = 0
        for index in range(6):
            target = targets[index % 2]
            engine.tick(
                CombatObservation(
                    now=1.0 + index * 0.02,
                    wx=100.0,
                    wy=400.0,
                    platform_id=0,
                    mobs=((target, 400.0),),
                )
            )
            if actions.direction != previous:
                flips += 1
                previous = actions.direction
        self.assertLessEqual(flips, 1)

    def test_chase_budget_exhaustion_enters_cooldown(self) -> None:
        engine, actions = self.make_engine(chase_budget_sec=0.05, chase_abort_cooldown_sec=10.0)
        engine.tick(CombatObservation(now=1.0, wx=0.0, wy=400.0, platform_id=0, mobs=((600.0, 400.0),)))
        intent = engine.tick(CombatObservation(now=1.2, wx=10.0, wy=400.0, platform_id=0, mobs=((600.0, 400.0),)))
        self.assertEqual(intent.reason, "chase_budget_exhausted")
        intent2 = engine.tick(CombatObservation(now=1.3, wx=10.0, wy=400.0, platform_id=0, mobs=((600.0, 400.0),)))
        self.assertEqual(intent2.reason, "chase_cooldown")

    def test_post_teleport_settle_blocks_movement(self) -> None:
        engine, actions = self.make_engine(use_teleport=True, teleport_span_x=400.0, attack_range_px=50.0)
        intent = engine.tick(CombatObservation(now=1.0, wx=0.0, wy=400.0, platform_id=0, mobs=((300.0, 400.0),)))
        self.assertEqual(intent.action, "teleport")
        self.assertEqual(len(actions.combos), 1)
        settle = engine.tick(CombatObservation(now=1.1, wx=0.0, wy=400.0, platform_id=0, mobs=((10.0, 400.0),)))
        self.assertEqual(settle.state, CombatState.POST_TP_SETTLE.value)
        self.assertEqual(actions.direction, 0)

    def test_patrol_walks_then_advances_monotonically(self) -> None:
        engine, actions = self.make_engine()
        engine.set_patrol_platforms([0, 1])
        first = engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        self.assertEqual(first.reason, "sweep_advance")
        self.assertEqual(first.sweep_index, 1)
        second = engine.tick(CombatObservation(now=1.1, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        self.assertEqual(second.reason, "transit_platform")

    def test_sweeps_limit_reaches_done(self) -> None:
        engine, actions = self.make_engine(sweeps=1)
        engine.set_patrol_platforms([0])
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        intent = engine.tick(CombatObservation(now=1.1, wx=100.0, wy=400.0, platform_id=0, mobs=()))
        self.assertEqual(intent.state, CombatState.SWEEPS_DONE.value)

    def test_reset_transient_state_on_resume(self) -> None:
        engine, actions = self.make_engine()
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        self.assertIn("attack", actions.held)
        engine.reset_transient_state_on_resume(2.0)
        self.assertNotIn("attack", actions.held)
        self.assertEqual(engine.state, CombatState.IDLE)

    def test_disabled_engine_releases_keys(self) -> None:
        engine, actions = self.make_engine(enabled=False)
        intent = engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        self.assertEqual(intent.reason, "disabled")
        self.assertEqual(actions.held, set())

    def test_paused_by_override(self) -> None:
        engine, actions = self.make_engine()
        engine.tick(CombatObservation(now=1.0, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        actions.override_active = True
        intent = engine.tick(CombatObservation(now=1.1, wx=100.0, wy=400.0, platform_id=0, mobs=((150.0, 400.0),)))
        self.assertEqual(intent.state, CombatState.PAUSED.value)
        self.assertEqual(actions.held, set())


if __name__ == "__main__":
    unittest.main()
