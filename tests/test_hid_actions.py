"""HID transport + action layer tests against a mock NDJSON gateway."""

from __future__ import annotations

import time
import unittest

from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from support import MockHidGateway


class HidActionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = MockHidGateway().start()
        self.client = HidClient(host=self.gateway.host, port=self.gateway.port, reconnect_backoff_sec=0.05)
        self.actions = CharacterActions(self.client, walk_speed_px=100.0, human_priority=True)
        self.assertTrue(self.client.connect())

    def tearDown(self) -> None:
        self.client.close()
        self.gateway.stop()

    def test_tap_key_is_one_atomic_batch(self) -> None:
        self.assertTrue(self.actions.tap_key("jump", 0.04))
        payload = self.gateway.wait_inputs(1)[-1]
        events = payload.get("events") or []
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["action"], "down")
        self.assertEqual(events[0]["key"], "alt")
        self.assertEqual(events[0]["hold_ms"], 40)
        self.assertEqual(events[1]["action"], "up")

    def test_set_direction_releases_opposite_key(self) -> None:
        self.actions.set_direction(1)
        self.actions.set_direction(-1)
        events = self.gateway.wait_inputs(2)[-1].get("events") or []
        actions = [(e["key"], e["action"]) for e in events]
        self.assertIn(("right", "up"), actions)
        self.assertIn(("left", "down"), actions)
        self.assertEqual(self.actions.direction, -1)

    def test_press_combo_is_atomic_and_ordered(self) -> None:
        self.actions.press_combo([("down", "down"), ("down", "jump"), ("up", "jump")])
        events = self.gateway.wait_inputs(1)[-1].get("events") or []
        self.assertEqual(
            [(e["key"], e["action"]) for e in events],
            [("down", "down"), ("alt", "down"), ("alt", "up")],
        )
        self.assertGreaterEqual(self.actions.stats.combos, 1)

    def test_release_all_always_bypasses_gates(self) -> None:
        self.actions.begin_override()
        before = self.gateway.release_count
        self.assertTrue(self.actions.release_all())
        self.assertTrue(self.gateway.wait_releases(before + 1))

    def test_override_drops_bot_writes(self) -> None:
        self.actions.begin_override()
        self.assertFalse(self.actions.tap_key("jump", 0.02))
        self.assertGreaterEqual(self.actions.stats.dropped, 1)
        self.actions.end_override()

    def test_human_priority_pauses_bot_writes(self) -> None:
        self.gateway.human_active = True
        self.client.poll_status()
        self.assertTrue(self.actions.human_paused)
        self.assertFalse(self.actions.tap_key("jump", 0.02))
        self.gateway.human_active = False
        self.client.poll_status()
        self.assertTrue(self.actions.tap_key("jump", 0.02))

    def test_wait_interruptible_returns_on_override(self) -> None:
        started = time.monotonic()
        self.actions.begin_override()
        interrupted = self.actions.wait_interruptible(1.0)
        elapsed = time.monotonic() - started
        self.assertTrue(interrupted)
        self.assertLess(elapsed, 0.3)

    def test_tap_impulse_feeds_localization(self) -> None:
        self.actions.tap_key("right", 0.05)
        dx, dt = self.actions.consume_tap_impulse()
        self.assertAlmostEqual(dx, 5.0, places=3)
        self.assertAlmostEqual(dt, 0.05, places=3)
        dx2, _ = self.actions.consume_tap_impulse()
        self.assertEqual(dx2, 0.0)

    def test_reset_on_resume_clears_state(self) -> None:
        self.actions.set_direction(1)
        self.actions.begin_override()
        self.actions.end_override()
        self.assertEqual(self.actions.held_keys, ())
        self.assertEqual(self.actions.direction, 0)

    def test_down_jump_combo(self) -> None:
        self.assertTrue(self.actions.down_jump(press_s=0.01, hold_s=0.01))
        keys = [event["key"] for event in self.gateway.wait_inputs(1)[-1].get("events") or []]
        self.assertIn("down", keys)


if __name__ == "__main__":
    unittest.main()
