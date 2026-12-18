"""Override server tests: ownership, TTL, disconnect recovery, coalescing."""

from __future__ import annotations

import json
import socket
import time
import unittest

from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from kvm.override_server import OverrideServer, map_axis_to_hid
from support import MockHidGateway


class OverrideClient:
    def __init__(self, port: int) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        self.sock.settimeout(2.0)
        self.buffer = b""

    def send(self, payload: dict, *, expect_reply: bool = True, timeout: float = 2.0):
        self.sock.sendall((json.dumps(payload) + "\n").encode())
        if not expect_reply:
            return None
        deadline = time.time() + timeout
        while b"\n" not in self.buffer:
            if time.time() > deadline:
                return None
            chunk = self.sock.recv(4096)
            if not chunk:
                return None
            self.buffer += chunk
        line, _, self.buffer = self.buffer.partition(b"\n")
        return json.loads(line.decode())

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class OverrideServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = MockHidGateway().start()
        self.hid = HidClient(host=self.gateway.host, port=self.gateway.port, reconnect_backoff_sec=0.05)
        self.hid.connect()
        self.actions = CharacterActions(self.hid)
        self.events: list[tuple[str, dict]] = []
        self.server = OverrideServer(
            self.actions,
            self.hid,
            port=0,
            watchdog_interval_sec=0.02,
            on_event=lambda name, payload: self.events.append((name, payload)),
        )
        self.assertTrue(self.server.start())
        self.client = OverrideClient(self.server.port)

    def tearDown(self) -> None:
        self.client.close()
        self.server.stop()
        self.hid.close()
        self.gateway.stop()

    def test_axis_mapping_bounds(self) -> None:
        self.assertGreaterEqual(map_axis_to_hid(0, 1920), -32768)
        self.assertLessEqual(map_axis_to_hid(1919, 1920), 32767)
        self.assertLess(map_axis_to_hid(0, 1920), map_axis_to_hid(1919, 1920))
        self.assertEqual(map_axis_to_hid(10, 0), 0)

    def test_start_pauses_bot_and_releases_keys(self) -> None:
        before = self.gateway.release_count
        reply = self.client.send({"id": 1, "op": "start", "ttl_ms": 2000, "game_type": "rhythm", "phase": "ready"})
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["id"], 1)
        self.assertTrue(self.server.active)
        self.assertTrue(self.actions.override_active)
        self.assertTrue(self.actions.override_pause_event.is_set())
        self.assertTrue(self.gateway.wait_releases(before + 1))
        self.assertEqual(self.server.status()["game_type"], "rhythm")
        self.assertEqual(self.events[0][0], "start")

    def test_heartbeat_extends_ttl(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 600})
        first = self.client.send({"op": "heartbeat", "ttl_ms": 600})
        self.assertTrue(first["ok"])
        time.sleep(0.3)
        second = self.client.send({"op": "heartbeat"})
        self.assertTrue(second["ok"])
        self.assertTrue(self.server.active)

    def test_ttl_expiry_auto_releases(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 500})
        before = self.gateway.release_count
        deadline = time.time() + 2.0
        while time.time() < deadline and self.server.active:
            time.sleep(0.02)
        self.assertFalse(self.server.active)
        self.assertFalse(self.actions.override_active)
        self.assertFalse(self.actions.override_pause_event.is_set())
        self.assertTrue(self.gateway.wait_releases(before + 1))
        self.assertGreaterEqual(self.server.stats.ttl_expired, 1)
        self.assertEqual(self.events[-1], ("end", {"reason": "ttl"}))

    def test_disconnect_releases_and_restores(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000, "mouse_mode": "relative"})
        self.client.close()
        deadline = time.time() + 2.0
        while time.time() < deadline and self.server.active:
            time.sleep(0.02)
        self.assertFalse(self.server.active)
        self.assertGreaterEqual(self.server.stats.disconnects, 1)
        self.assertFalse(self.actions.override_active)

    def test_rejects_non_owner(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000})
        other = OverrideClient(self.server.port)
        try:
            reply = other.send({"op": "move_px", "x": 10, "y": 10, "width": 100, "height": 100})
            self.assertFalse(reply["ok"])
            self.assertEqual(reply["code"], "not_owner")
            end = other.send({"op": "end"})
            self.assertEqual(end["code"], "not_owner")
        finally:
            other.close()

    def test_rejects_when_inactive(self) -> None:
        reply = self.client.send({"op": "move_px", "x": 1, "y": 1, "width": 10, "height": 10})
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["code"], "not_active")

    def test_noreply_is_silent_and_coalesced(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000})
        for index in range(120):
            self.client.send({"op": "move_px", "x": index, "y": index, "width": 800, "height": 600, "noreply": True}, expect_reply=False)
        time.sleep(0.35)
        stats = self.server.stats
        self.assertGreaterEqual(stats.moves_coalesced, 100)
        self.assertGreaterEqual(stats.moves_sent, 1)
        self.assertLess(stats.moves_sent, stats.moves_coalesced)
        moves = [r for r in self.gateway.requests if r.get("op") == "input" and any(e.get("type") == "mouse" for e in r.get("events") or [])]
        self.assertTrue(moves)
        # noreply requests must not produce a reply line
        self.client.sock.settimeout(0.15)
        with self.assertRaises(socket.timeout):
            self.client.sock.recv(16)

    def test_mouse_buttons_tracked_and_released(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000})
        self.client.send({"op": "mouse_down", "button": "left"})
        before = self.gateway.release_count
        reply = self.client.send({"op": "release_all"})
        self.assertTrue(reply["ok"])
        self.assertTrue(self.gateway.wait_releases(before + 1))
        self.assertTrue(self.gateway.wait_for(lambda: any(r.get("op") == "mouse_button" for r in self.gateway.requests)))

    def test_end_resumes_bot(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000})
        reply = self.client.send({"op": "end"})
        self.assertTrue(reply["ok"])
        self.assertFalse(self.server.active)
        self.assertTrue(self.actions.override_resume_event.is_set())
        self.assertEqual(self.actions.held_keys, ())

    def test_unknown_op(self) -> None:
        reply = self.client.send({"op": "teleport_to_moon"})
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["code"], "unknown_op")

    def test_bad_geometry_rejected(self) -> None:
        self.client.send({"op": "start", "ttl_ms": 5000})
        reply = self.client.send({"op": "move_px", "x": 1, "y": 1, "width": 0, "height": 0})
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["code"], "bad_geometry")


if __name__ == "__main__":
    unittest.main()
