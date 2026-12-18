"""Control-plane HTTP tests: loopback guards, allowlist, frame 204 semantics."""

from __future__ import annotations

import http.client
import json
import os
import unittest

from web.runtime_engine import RuntimeEngine
from web.server import ALLOWED_COMMANDS, create_server, is_loopback_host, is_loopback_origin

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config() -> dict:
    with open(os.path.join(WORKSPACE, "config", "bot_config.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


class WebServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RuntimeEngine(load_config(), workspace=WORKSPACE)
        cls.server = create_server(cls.engine, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        import threading

        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine.override_server.deactivate("test")
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method: str, path: str, *, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3.0)
        payload = None
        all_headers = {"Accept": "application/json"}
        if body is not None:
            payload = json.dumps(body).encode()
            all_headers["Content-Type"] = "application/json"
        all_headers.update(headers or {})
        conn.request(method, path, body=payload, headers=all_headers)
        response = conn.getresponse()
        data = response.read()
        result = (response.status, dict(response.getheaders()), data)
        conn.close()
        return result

    # -- helpers -----------------------------------------------------------
    def test_loopback_helpers(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1:8080"))
        self.assertTrue(is_loopback_host("localhost:8080"))
        self.assertTrue(is_loopback_host("[::1]:8080"))
        self.assertFalse(is_loopback_host("evil.com"))
        self.assertTrue(is_loopback_origin("http://127.0.0.1:8080"))
        self.assertFalse(is_loopback_origin("http://evil.com"))

    def test_state_endpoint(self) -> None:
        status, headers, body = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertTrue(payload["ok"])
        self.assertIn("capture", payload)
        self.assertIn("combat", payload)

    def test_static_index(self) -> None:
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"<html", body.lower())
        self.assertIn("text/html", headers.get("Content-Type", ""))

    def test_rejects_foreign_host(self) -> None:
        status, _headers, body = self.request("GET", "/api/state", headers={"Host": "evil.com"})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["code"], "bad_host")

    def test_rejects_foreign_origin(self) -> None:
        status, _headers, body = self.request("GET", "/api/state", headers={"Origin": "http://evil.com"})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["code"], "bad_origin")

    def test_rejects_cross_site_fetch(self) -> None:
        status, _headers, body = self.request("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["code"], "bad_fetch_site")

    def test_accepts_loopback_origin_with_cors(self) -> None:
        origin = f"http://127.0.0.1:{self.port}"
        status, headers, _body = self.request("GET", "/api/state", headers={"Origin": origin})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), origin)

    def test_command_allowlist(self) -> None:
        status, _headers, body = self.request("POST", "/api/command", body={"action": "set_mode", "params": {"mode": "single_only"}})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        status, _headers, body = self.request("POST", "/api/command", body={"action": "run_shell", "params": {}})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["code"], "action_not_allowed")
        self.assertIn("set_mode", ALLOWED_COMMANDS)
        self.assertNotIn("run_shell", ALLOWED_COMMANDS)

    def test_nan_rejected(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3.0)
        body = b'{"action": "set_physics", "params": {"speed_pct": NaN}}'
        conn.request("POST", "/api/command", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = json.loads(response.read())
        conn.close()
        self.assertEqual(response.status, 400)
        self.assertEqual(payload["code"], "bad_json")

    def test_frame_flow_and_304_like_semantics(self) -> None:
        self.engine._jpeg = b"\xff\xd8\xff\xdbfake"
        self.engine._jpeg_version = 7
        status, headers, body = self.request("GET", "/api/frame?since=6")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Frame-Version"), "7")
        self.assertEqual(body, b"\xff\xd8\xff\xdbfake")
        status, _headers, _body = self.request("GET", "/api/frame?since=7")
        self.assertEqual(status, 204)

    def test_frame_204_during_override(self) -> None:
        self.engine.override_server.activate(999, {"game_type": "rhythm", "ttl_ms": 3000})
        try:
            status, headers, body = self.request("GET", "/api/frame")
            self.assertEqual(status, 204)
            self.assertEqual(headers.get("X-Override-Active"), "1")
            self.assertEqual(body, b"")
        finally:
            self.engine.override_server.deactivate("test")

    def test_frame_503_when_waiting(self) -> None:
        self.engine._jpeg = None
        status, headers, _body = self.request("GET", "/api/frame")
        self.assertEqual(status, 503)
        self.assertIn("Retry-After", headers)

    def test_topology_and_live(self) -> None:
        status, _headers, body = self.request("GET", "/api/topology")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertTrue(payload["ok"])
        self.assertIn("platforms", payload)
        status, _headers, body = self.request("GET", "/api/topology/live")
        self.assertEqual(status, 200)
        self.assertIn("wx", json.loads(body))

    def test_logs_endpoint(self) -> None:
        status, _headers, body = self.request("GET", "/api/logs?limit=5")
        self.assertEqual(status, 200)
        self.assertIn("logs", json.loads(body))

    def test_unknown_path(self) -> None:
        status, _headers, _body = self.request("GET", "/api/nope")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
