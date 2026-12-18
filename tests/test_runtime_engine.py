"""Runtime orchestrator tests: override pause/resume, leases, snapshots, commands."""

from __future__ import annotations

import json
import os
import time
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from web.runtime_engine import BotSnapshot, RuntimeEngine, redact

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(**overrides) -> dict:
    with open(os.path.join(WORKSPACE, "config", "bot_config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    for section, values in overrides.items():
        config.setdefault(section, {}).update(values)
    return config


class RuntimeEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = RuntimeEngine(load_config(), workspace=WORKSPACE)

    def tearDown(self) -> None:
        self.engine.override_server.deactivate("test")
        self.engine.stop()

    def test_override_start_pauses_capture_and_drops_leases(self) -> None:
        self.engine.acquire_lease("ui")
        self.assertTrue(self.engine._lease_active())
        self.engine._on_override_event("start", {"game_type": "rhythm", "phase": "play"})
        self.assertTrue(self.engine.grabber.paused)
        self.assertTrue(self.engine.pipeline._paused.is_set())
        self.assertFalse(self.engine._lease_active())
        self.assertTrue(self.engine._override_state["active"])
        self.assertFalse(self.engine._resume.is_set())

    def test_override_end_resumes_and_resets(self) -> None:
        self.engine._on_override_event("start", {"game_type": "rhythm"})
        self.engine.actions.set_direction(1)
        self.engine._on_override_event("end", {"reason": "end"})
        self.assertFalse(self.engine.grabber.paused)
        self.assertTrue(self.engine._resume.is_set())
        self.assertEqual(self.engine.actions.direction, 0)
        self.assertFalse(self.engine._override_state["active"])

    def test_encode_preview_is_skipped_without_lease(self) -> None:
        frame = np.zeros((120, 160, 3), np.uint8)
        self.engine._encode_preview(frame, time.monotonic(), 3)
        self.assertIsNone(self.engine._jpeg)

    def test_encode_preview_runs_with_lease(self) -> None:
        frame = np.zeros((120, 160, 3), np.uint8)
        self.engine.acquire_lease("ui")
        self.engine._encode_preview(frame, time.monotonic(), 3)
        self.assertIsNotNone(self.engine._jpeg)
        self.assertEqual(self.engine._jpeg_version, 3)

    def test_encode_preview_is_skipped_during_override(self) -> None:
        frame = np.zeros((120, 160, 3), np.uint8)
        self.engine.acquire_lease("ui")
        self.engine._on_override_event("start", {})
        self.engine._encode_preview(frame, time.monotonic(), 4)
        self.assertIsNone(self.engine._jpeg)

    def test_frame_endpoint_reports_override(self) -> None:
        self.engine.override_server.activate(1, {})
        status, body, headers = self.engine.frame_jpeg("ui", None)
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("X-Override-Active"), "1")
        self.assertIsNone(body)
        self.engine.override_server.deactivate("test")
        status, _body, _headers = self.engine.frame_jpeg("ui", None)
        self.assertEqual(status, 503)

    def test_snapshot_is_immutable(self) -> None:
        snapshot = self.engine.snapshot
        self.assertIsInstance(snapshot, BotSnapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.wx = 10.0  # type: ignore[misc]

    def test_publish_builds_payload(self) -> None:
        self.engine._publish(time.monotonic())
        payload = self.engine.state_payload()
        self.assertTrue(payload["ok"])
        self.assertIn("platforms", payload["map"])

    def test_command_allowlist_behaviour(self) -> None:
        self.assertFalse(self.engine.command("nope")["ok"])
        self.assertEqual(self.engine.command("set_mode", {"mode": "bad"})["code"], "bad_mode")
        self.assertTrue(self.engine.command("set_mode", {"mode": "aoe_only"})["ok"])
        self.assertTrue(self.engine.command("set_combat", {"enabled": False})["ok"])
        self.assertFalse(self.engine.combat.enabled)

    def test_set_patrol_command(self) -> None:
        result = self.engine.command("set_patrol", {"platforms": [0, 1], "sweeps": 3})
        self.assertTrue(result["ok"])
        self.assertEqual(list(self.engine.combat.patrol_ids), [0, 1])
        self.assertEqual(self.engine.combat.config.sweeps, 3)

    def test_set_vision_and_physics(self) -> None:
        self.assertTrue(self.engine.command("set_vision", {"conf": 0.55, "stride": 2})["ok"])
        self.assertAlmostEqual(self.engine.detector.conf, 0.55)
        result = self.engine.command("set_physics", {"speed_pct": 150, "teleport_dist_x": 200})
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(self.engine.physics.character_speed_pct, 150.0)
        self.assertAlmostEqual(self.engine.actions.walk_speed_px, 187.5, places=2)

    def test_release_all_and_key_test_commands(self) -> None:
        self.assertTrue(self.engine.command("release_all")["ok"])
        result = self.engine.command("key_test", {"key": "jump", "hold_ms": 20})
        self.assertTrue(result["ok"])

    def test_tour_command_and_clear(self) -> None:
        result = self.engine.command("set_tour", {"maps": ["100000001"], "loop": True})
        self.assertTrue(result["ok"])
        self.assertTrue(self.engine.world.tour)
        self.assertTrue(self.engine.command("stop_navigation")["ok"])
        self.assertFalse(self.engine.world.tour)

    def test_map_binding(self) -> None:
        self.assertTrue(self.engine._apply_map("100000000"))
        self.assertIsNotNone(self.engine.platform_graph)
        self.assertTrue(self.engine.tracker.ready)
        self.assertGreater(len(self.engine.combat.patrol_ids), 0)

    def test_mob_projection_uses_player_anchor(self) -> None:
        self.engine._apply_map("100000000")
        self.engine._frame = np.zeros((720, 1280, 3), np.uint8)
        from vision.yolo_detector import Detection

        self.engine.pipeline.tracker.tracks = []
        self.engine.pipeline._snapshot = type(self.engine.pipeline.latest)(
            detections=(Detection(0, "mob", 0.9, 700, 400, 740, 440),),
            mobs=(Detection(0, "mob", 0.9, 700, 400, 740, 440),),
        )
        self.engine._sample = None
        mobs = self.engine._mobs_world()
        self.assertEqual(len(mobs), 1)
        self.assertAlmostEqual(mobs[0][0], 720 - 640.0, places=1)

    def test_redact_removes_credentials(self) -> None:
        text = "connect host=127.0.0.1 token=supersecret password: hunter2"
        cleaned = redact(text)
        self.assertNotIn("supersecret", cleaned)
        self.assertNotIn("hunter2", cleaned)
        self.assertIn("***", cleaned)


class SnapshotPayloadTest(unittest.TestCase):
    def test_snapshot_serialization(self) -> None:
        payload = BotSnapshot(now=1.0, wx=1.5, wy=2.5, mobs=(3.0,)).as_dict()
        self.assertEqual(payload["player"]["wx"], 1.5)
        self.assertEqual(payload["mobs"], [3.0])


if __name__ == "__main__":
    unittest.main()
