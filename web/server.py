"""Localhost-only control plane: REST API plus the static dashboard.

Security invariants (SKILL.md Phase 7):
  * bind loopback only;
  * reject requests whose ``Host`` / ``Origin`` / ``Sec-Fetch-Site`` headers are
    not same-origin loopback (DNS-rebinding and CSRF protection);
  * allowlist ``/api/command`` actions and reject ``NaN`` / ``Infinity``;
  * frame endpoints answer ``204`` with ``X-Override-Active: 1`` while a
    minigame override owns the input channel.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .runtime_engine import RuntimeEngine

LOGGER = logging.getLogger("atoto.web")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/style.css": "style.css",
}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
}
ALLOWED_COMMANDS = frozenset(
    {
        "set_combat",
        "set_mode",
        "set_patrol",
        "set_vision",
        "set_physics",
        "set_skill",
        "set_map",
        "set_tour",
        "release_all",
        "key_test",
        "frame_lease",
        "stop_navigation",
    }
)
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
MAX_BODY_BYTES = 64 * 1024


def split_host(host_header: str) -> tuple[str, str]:
    """Split ``Host`` into (hostname, port) without trusting the value."""
    if not host_header:
        return "", ""
    value = host_header.strip()
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return value, ""
        hostname = value[1:end]
        rest = value[end + 1 :]
        port = rest[1:] if rest.startswith(":") else ""
        return hostname, port
    if ":" in value:
        hostname, _, port = value.partition(":")
        return hostname, port
    return value, ""


def is_loopback_host(host_header: str) -> bool:
    hostname, _ = split_host(host_header)
    return hostname.lower() in LOOPBACK_HOSTS


def is_loopback_origin(origin: str) -> bool:
    if not origin or origin == "null":
        return False
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in LOOPBACK_HOSTS


def _reject_non_finite(value: str):
    raise ValueError(f"non-finite number rejected: {value}")


def parse_json_body(raw: bytes) -> dict:
    if not raw:
        return {}
    payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    return payload


class ControlPlaneHandler(BaseHTTPRequestHandler):
    server_version = "atoto-control/0.1"
    protocol_version = "HTTP/1.1"
    engine: RuntimeEngine  # set on the server instance
    static_dir: str = STATIC_DIR

    # -- logging -----------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003 - stdlib signature
        LOGGER.debug("%s - %s", self.address_string(), fmt % args)

    # -- guards ------------------------------------------------------------
    def _guard(self) -> bool:
        if not is_loopback_host(self.headers.get("Host", "")):
            self._send_json(403, {"ok": False, "code": "bad_host"})
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            if not is_loopback_origin(origin):
                self._send_json(403, {"ok": False, "code": "bad_origin"})
                return False
            self._cors_origin = origin
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if fetch_site is not None and fetch_site not in ("same-origin", "none", "same-site"):
            self._send_json(403, {"ok": False, "code": "bad_fetch_site"})
            return False
        return True

    def _cors_headers(self) -> dict:
        origin = getattr(self, "_cors_origin", None)
        if not origin:
            return {}
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
            "Vary": "Origin",
        }

    # -- responses ---------------------------------------------------------
    def _send_bytes(self, status: int, body: bytes, content_type: str, headers: Optional[dict] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in self._cors_headers().items():
            self.send_header(key, value)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict, headers: Optional[dict] = None) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", headers)

    def _send_empty(self, status: int, headers: Optional[dict] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        for key, value in self._cors_headers().items():
            self.send_header(key, value)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()

    # -- verbs -------------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802 - stdlib signature
        if not self._guard():
            return
        self.send_response(204)
        for key, value in self._cors_headers().items():
            self.send_header(key, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        if not self._guard():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        engine = self.server.engine  # type: ignore[attr-defined]

        if path in STATIC_FILES:
            self._serve_static(STATIC_FILES[path])
            return
        if path == "/api/state":
            self._send_json(200, engine.state_payload())
            return
        if path == "/api/logs":
            limit = int(query.get("limit", ["200"])[0])
            self._send_json(200, {"ok": True, "logs": engine.logs(limit)})
            return
        if path == "/api/topology":
            self._send_json(200, engine.topology())
            return
        if path == "/api/topology/live":
            self._send_json(200, engine.topology_live())
            return
        if path == "/api/frame":
            client = query.get("client", ["default"])[0]
            since = query.get("since", [None])[0]
            status, body, headers = engine.frame_jpeg(client, int(since) if since and since.isdigit() else None)
            if body is None:
                self._send_empty(status, headers)
            else:
                self._send_bytes(status, body, "image/jpeg", headers)
            return
        if path == "/api/minimap_frame":
            client = query.get("client", ["default"])[0]
            since = query.get("since", [None])[0]
            status, body, headers = engine.minimap_jpeg(client, int(since) if since and since.isdigit() else None)
            if body is None:
                self._send_empty(status, headers)
            else:
                self._send_bytes(status, body, "image/jpeg", headers)
            return
        if path == "/api/health":
            self._send_json(200, {"ok": True, "running": engine.running})
            return
        self._send_json(404, {"ok": False, "code": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._guard():
            return
        parsed = urlparse(self.path)
        if parsed.path != "/api/command":
            self._send_json(404, {"ok": False, "code": "not_found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(400, {"ok": False, "code": "bad_length"})
            return
        raw = self.rfile.read(length)
        try:
            body = parse_json_body(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {"ok": False, "code": "bad_json", "detail": str(exc)})
            return
        action = str(body.get("action", "") or "")
        if action not in ALLOWED_COMMANDS:
            self._send_json(403, {"ok": False, "code": "action_not_allowed", "action": action})
            return
        params = body.get("params") or {}
        if not isinstance(params, dict):
            self._send_json(400, {"ok": False, "code": "bad_params"})
            return
        engine = self.server.engine  # type: ignore[attr-defined]
        result = engine.command(action, params)
        self._send_json(200 if result.get("ok") else 400, result)

    # -- static ------------------------------------------------------------
    def _serve_static(self, relative: str) -> None:
        base = os.path.abspath(self.server.static_dir)  # type: ignore[attr-defined]
        target = os.path.abspath(os.path.join(base, relative))
        if not target.startswith(base + os.sep) or not os.path.isfile(target):
            self._send_json(404, {"ok": False, "code": "not_found"})
            return
        extension = os.path.splitext(target)[1].lower()
        content_type = CONTENT_TYPES.get(extension, "application/octet-stream")
        with open(target, "rb") as handle:
            body = handle.read()
        self._send_bytes(200, body, content_type)


class ControlPlaneServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, address, handler_cls, engine: RuntimeEngine, static_dir: str) -> None:
        self.engine = engine
        self.static_dir = static_dir
        super().__init__(address, handler_cls)


def create_server(
    engine: RuntimeEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    static_dir: str = STATIC_DIR,
) -> ControlPlaneServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("control plane must bind loopback only")
    return ControlPlaneServer((host, port), ControlPlaneHandler, engine, static_dir)


def start_server(engine: RuntimeEngine, *, host: str = "127.0.0.1", port: int = 8080) -> tuple[ControlPlaneServer, threading.Thread]:
    server = create_server(engine, host=host, port=port)
    thread = threading.Thread(target=server.serve_forever, name="atoto-web", daemon=True)
    thread.start()
    engine.web_port = int(server.server_address[1])
    LOGGER.info("control plane listening on http://%s:%s", host, engine.web_port)
    return server, thread
