"""Persistent NDJSON TCP client for the LocalKVM HID gateway.

Wire protocol (one JSON object per line, 64 KB line cap, ``TCP_NODELAY``)::

    -> {"op": "hello", "token": "..."}            (only when a token is configured)
    -> {"op": "input", "events": [...]}           atomic multi-step combo
    -> {"op": "release_all"}
    -> {"op": "mouse_mode", "mode": "absolute"}
    -> {"op": "status"}
    <- {"ok": true, "human_active": false, "mouse_mode": "absolute", ...}

Every event in an ``input`` batch is applied atomically by the gateway, which is
how combos such as ``down + jump`` or ``dir + teleport`` stay in sync with the
game's input sampler.

The client never uses any local Win32 / OS synthetic input API.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

MAX_LINE_BYTES = 64 * 1024


class HidError(RuntimeError):
    """Raised for protocol-level misuse (never for transport hiccups)."""


@dataclass
class HidStats:
    sent: int = 0
    dropped: int = 0
    errors: int = 0
    reconnects: int = 0
    replies: int = 0

    def as_dict(self) -> dict:
        return {
            "sent": self.sent,
            "dropped": self.dropped,
            "errors": self.errors,
            "reconnects": self.reconnects,
            "replies": self.replies,
        }


@dataclass(frozen=True)
class GatewayStatus:
    connected: bool = False
    human_active: bool = False
    mouse_mode: str = "absolute"
    supports_move_px: bool = False


class HidClient:
    """Thread-safe, auto-reconnecting NDJSON HID gateway client."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 24900,
        *,
        token: str = "",
        connect_timeout_sec: float = 1.5,
        reconnect_backoff_sec: float = 0.5,
        max_line_bytes: int = MAX_LINE_BYTES,
        human_priority: bool = True,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.token = token or ""
        self.connect_timeout_sec = float(connect_timeout_sec)
        self.reconnect_backoff_sec = float(reconnect_backoff_sec)
        self.max_line_bytes = int(max_line_bytes)
        self.human_priority = bool(human_priority)

        self.stats = HidStats()
        self._sock: Optional[socket.socket] = None
        self._lock = threading.RLock()
        self._rx = bytearray()
        self._next_retry_at = 0.0
        self._status = GatewayStatus()
        self._suppressor: Optional[Callable[[], bool]] = None
        self._closed = False

    # -- guards ------------------------------------------------------------
    def set_suppressor(self, suppressor: Optional[Callable[[], bool]]) -> None:
        """Install a predicate returning True when bot writes must be dropped."""
        self._suppressor = suppressor

    def _suppressed(self) -> bool:
        if self.human_priority and self._status.human_active:
            return True
        return bool(self._suppressor and self._suppressor())

    @property
    def human_active(self) -> bool:
        return self._status.human_active

    @property
    def human_paused(self) -> bool:
        return self.human_priority and self._status.human_active

    @property
    def connected(self) -> bool:
        return self._sock is not None

    @property
    def status(self) -> GatewayStatus:
        return self._status

    # -- lifecycle ---------------------------------------------------------
    def connect(self) -> bool:
        with self._lock:
            return self._ensure_connected_locked(force=True)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._drop_socket_locked()

    def __enter__(self) -> "HidClient":
        self.connect()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _drop_socket_locked(self) -> None:
        sock, self._sock = self._sock, None
        self._rx.clear()
        self._status = GatewayStatus(connected=False, human_active=False, mouse_mode=self._status.mouse_mode)
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _mark_broken_locked(self, exc: BaseException) -> None:
        self.stats.errors += 1
        self._drop_socket_locked()
        self._next_retry_at = time.monotonic() + self.reconnect_backoff_sec

    def _ensure_connected_locked(self, *, force: bool = False) -> bool:
        if self._sock is not None:
            return True
        if self._closed:
            return False
        now = time.monotonic()
        if not force and now < self._next_retry_at:
            return False
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_sec)
        except OSError:
            self._next_retry_at = now + self.reconnect_backoff_sec
            return False
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.connect_timeout_sec)
        self._sock = sock
        self._rx.clear()
        self._next_retry_at = 0.0
        self._status = GatewayStatus(connected=True, human_active=False, mouse_mode=self._status.mouse_mode)
        if self.stats.sent or self.stats.errors:
            self.stats.reconnects += 1
        if self.token:
            hello = self._send_locked({"op": "hello", "token": self.token}, expect_reply=True, timeout=0.5)
            if hello is not None and hello.get("ok") is False:
                self._drop_socket_locked()
                self._next_retry_at = time.monotonic() + self.reconnect_backoff_sec
                return False
        return True

    # -- transport ---------------------------------------------------------
    def _send_locked(self, payload: dict, *, expect_reply: bool, timeout: Optional[float] = None) -> Optional[dict]:
        if not self._ensure_connected_locked():
            self.stats.dropped += 1
            return None
        body = json.dumps(payload, separators=(",", ":"), default=str)
        line = (body + "\n").encode("utf-8")
        if len(line) > self.max_line_bytes:
            raise HidError(f"request line too long: {len(line)} > {self.max_line_bytes}")
        sock = self._sock
        assert sock is not None
        try:
            sock.sendall(line)
            self.stats.sent += 1
        except OSError as exc:
            self._mark_broken_locked(exc)
            return None
        if not expect_reply:
            self._drain_locked()
            return {}
        reply = self._read_reply_locked(timeout if timeout is not None else self.connect_timeout_sec)
        if reply is None:
            # No answer: keep the socket but report the failure to the caller.
            self.stats.errors += 1
            self._drop_socket_locked()
            self._next_retry_at = time.monotonic() + self.reconnect_backoff_sec
        return reply

    def _drain_locked(self) -> None:
        sock = self._sock
        if sock is None:
            return
        try:
            sock.setblocking(False)
            try:
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    self._rx.extend(chunk)
            finally:
                sock.setblocking(True)
                sock.settimeout(self.connect_timeout_sec)
        except OSError:
            pass
        # Fire-and-forget requests still may answer; drop those stale lines.
        while True:
            idx = self._rx.find(b"\n")
            if idx < 0:
                break
            line = bytes(self._rx[:idx])
            del self._rx[: idx + 1]
            self._absorb_line(line)

    def _read_line_locked(self, deadline: float) -> Optional[bytes]:
        while True:
            idx = self._rx.find(b"\n")
            if idx >= 0:
                line = bytes(self._rx[:idx])
                del self._rx[: idx + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            sock = self._sock
            if sock is None:
                return None
            try:
                sock.settimeout(remaining)
                chunk = sock.recv(65536)
            except socket.timeout:
                return None
            except OSError:
                self._drop_socket_locked()
                return None
            if not chunk:
                self._drop_socket_locked()
                return None
            self._rx.extend(chunk)
            if len(self._rx) > self.max_line_bytes * 4:
                self._rx.clear()
                self.stats.errors += 1
                return None

    def _read_reply_locked(self, timeout: float) -> Optional[dict]:
        deadline = time.monotonic() + timeout
        while True:
            line = self._read_line_locked(deadline)
            if line is None:
                return None
            reply = self._absorb_line(line)
            if reply is not None:
                self.stats.replies += 1
                return reply

    def _absorb_line(self, line: bytes) -> Optional[dict]:
        if not line.strip():
            return None
        try:
            reply = json.loads(line.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            self.stats.errors += 1
            return None
        if not isinstance(reply, dict):
            return None
        if "human_active" in reply:
            self._status = GatewayStatus(
                connected=self._status.connected,
                human_active=bool(reply.get("human_active")),
                mouse_mode=str(reply.get("mouse_mode", self._status.mouse_mode)),
                supports_move_px=bool(reply.get("supports_move_px", self._status.supports_move_px)),
            )
        elif "mouse_mode" in reply:
            self._status = GatewayStatus(
                connected=self._status.connected,
                human_active=self._status.human_active,
                mouse_mode=str(reply.get("mouse_mode", self._status.mouse_mode)),
                supports_move_px=self._status.supports_move_px,
            )
        return reply

    # -- public API --------------------------------------------------------
    def ensure_connected(self) -> bool:
        with self._lock:
            return self._ensure_connected_locked()

    def request(self, payload: dict, *, expect_reply: bool = True, timeout: Optional[float] = None) -> Optional[dict]:
        with self._lock:
            return self._send_locked(payload, expect_reply=expect_reply, timeout=timeout)

    def send_input(self, events: Iterable[dict], *, bypass_override: bool = False, expect_reply: bool = False) -> bool:
        """Atomically send a batch of key/mouse events."""
        batch = list(events)
        if not batch:
            return True
        if not bypass_override and self._suppressed():
            self.stats.dropped += 1
            return False
        reply = self._send_locked({"op": "input", "events": batch}, expect_reply=expect_reply)
        return reply is not None

    def release_all(self) -> bool:
        """Emergency teardown: always bypasses the suppression guard."""
        reply = self._send_locked({"op": "release_all"}, expect_reply=False)
        return reply is not None

    def set_mouse_mode(self, mode: str) -> bool:
        reply = self._send_locked({"op": "mouse_mode", "mode": mode}, expect_reply=True, timeout=0.5)
        return bool(reply and reply.get("ok", True))

    def move_px(self, x: int, y: int, width: int, height: int, *, button: str = "none") -> bool:
        reply = self._send_locked(
            {"op": "move_px", "x": int(x), "y": int(y), "width": int(width), "height": int(height), "button": button},
            expect_reply=False,
        )
        return reply is not None

    def mouse_button(self, action: str, button: str = "left") -> bool:
        if action not in ("down", "up"):
            raise HidError(f"invalid mouse action: {action}")
        reply = self._send_locked({"op": "mouse_button", "action": action, "button": button}, expect_reply=False)
        return reply is not None

    def poll_status(self) -> GatewayStatus:
        reply = self.request({"op": "status"}, expect_reply=True, timeout=0.4)
        if reply is not None:
            human = bool(reply.get("human_active", False))
            self._status = GatewayStatus(
                connected=self.connected,
                human_active=human,
                mouse_mode=str(reply.get("mouse_mode", self._status.mouse_mode)),
                supports_move_px=bool(reply.get("supports_move_px", self._status.supports_move_px)),
            )
        return self._status

    def stats_dict(self) -> dict:
        payload = self.stats.as_dict()
        payload.update(
            {
                "connected": self.connected,
                "host": self.host,
                "port": self.port,
                "human_active": self.human_active,
                "mouse_mode": self._status.mouse_mode,
            }
        )
        return payload
