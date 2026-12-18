"""High-priority minigame override server (loopback plaintext NDJSON TCP).

Protocol (SKILL.md Phase 6):
  * bind ``127.0.0.1:24910`` by default, ``TCP_NODELAY=1``, 64 KB max line;
  * ``{"noreply": true}`` executes silently, otherwise the request ``id`` is
    echoed with ``{"ok": true/false, ...}``;
  * ops: ping / start / heartbeat / move_px / mouse_down / mouse_up / click /
    release_all / end;
  * a ``start`` session pauses the bot, releases all bot keys, switches mouse
    mode and maps pixel coordinates into signed 16-bit HID units;
  * a watchdog (20-50 ms) plus socket ``finally`` auto-release held inputs and
    restore the previous mouse mode when ``end`` is missed, TCP drops or the TTL
    expires.

Lock hierarchy (never invert): ``_state_lock`` -> flush pending move ->
``hid_lock`` -> ``_stats_lock``. The 60 Hz ``noreply`` move path bypasses
``_state_lock`` entirely through the coalescing ``KvmOverrideMover``.
"""

from __future__ import annotations

import json
import socket
import socketserver
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .character_actions import CharacterActions
from .hid_client import HidClient

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 24910
MAX_LINE_BYTES = 64 * 1024
TTL_DEFAULT_MS = 2000
TTL_MIN_MS = 500
TTL_MAX_MS = 30000
WATCHDOG_INTERVAL_SEC = 0.03


def map_axis_to_hid(coord: float, dim: int) -> int:
    """Map a pixel coordinate in ``[0, dim)`` to signed 16-bit HID units."""
    if dim <= 0:
        return 0
    clamped = int(min(max(coord, 0.0), float(dim - 1)))
    return int(round(((clamped + 0.5) / float(dim)) * 65535.0)) - 32768


@dataclass
class OverrideStats:
    sessions: int = 0
    moves_coalesced: int = 0
    moves_sent: int = 0
    ttl_expired: int = 0
    disconnects: int = 0
    rejected: int = 0
    releases: int = 0

    def as_dict(self) -> dict:
        return {
            "sessions": self.sessions,
            "moves_coalesced": self.moves_coalesced,
            "moves_sent": self.moves_sent,
            "ttl_expired": self.ttl_expired,
            "disconnects": self.disconnects,
            "rejected": self.rejected,
            "releases": self.releases,
        }


@dataclass
class OverrideSession:
    owner_id: int
    seq: int
    ttl_ms: int
    started_at: float
    expires_at: float
    last_seen: float
    game_type: str = ""
    phase: str = ""
    mouse_mode: str = "absolute"
    prior_mouse_mode: str = "absolute"
    held_buttons: set[str] = field(default_factory=set)


class KvmOverrideMover(threading.Thread):
    """Single coalescing worker: latest ``move_px`` wins, no ``_state_lock``."""

    def __init__(self, hid: HidClient, hid_lock: threading.RLock, stats: OverrideStats) -> None:
        super().__init__(name="kvm-override-mover", daemon=True)
        self._hid = hid
        self._hid_lock = hid_lock
        self._stats = stats
        self._lock = threading.Lock()
        self._pending: Optional[tuple[int, int, int, int, str, int, int]] = None
        self._wake = threading.Event()
        self._stop = threading.Event()

    def submit(self, x: int, y: int, width: int, height: int, button: str = "none") -> None:
        with self._lock:
            self._pending = (
                int(x),
                int(y),
                int(width),
                int(height),
                button,
                map_axis_to_hid(x, width),
                map_axis_to_hid(y, height),
            )
            self._stats.moves_coalesced += 1
        self._wake.set()

    def flush(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            return
        x, y, width, height, button, hx, hy = pending
        with self._hid_lock:
            if self._hid.status.supports_move_px:
                self._hid.move_px(x, y, width, height, button=button)
            else:
                # Override traffic is not bot traffic: bypass the bot gate.
                self._hid.send_input(
                    [
                        {
                            "type": "mouse",
                            "action": "move",
                            "absolute": True,
                            "x": hx,
                            "y": hy,
                            "button": button,
                        }
                    ],
                    bypass_override=True,
                )
        with self._lock:
            self._stats.moves_sent += 1

    def run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.2)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                self.flush()
            except Exception:
                time.sleep(0.01)

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()


class _OverrideTcpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 16

    def __init__(self, addr, handler_cls, override: "OverrideServer") -> None:
        self.override = override
        super().__init__(addr, handler_cls)


class _OverrideHandler(socketserver.StreamRequestHandler):
    timeout = 30.0

    def handle(self) -> None:
        override: OverrideServer = getattr(self.server, "override")
        sock = self.request
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        owner = override.register_socket(sock)
        try:
            while True:
                line = self.rfile.readline(override.max_line_bytes + 1)
                if not line:
                    break
                if len(line) > override.max_line_bytes:
                    override.write_reply(self.wfile, {"ok": False, "code": "line_too_long"})
                    break
                reply = override.handle_line(owner, line)
                if reply is not None:
                    override.write_reply(self.wfile, reply)
        except (ConnectionResetError, BrokenPipeError, socket.timeout):
            pass
        finally:
            override.unregister_socket(owner)


class OverrideServer:
    """Owns the override session, its watchdog and the HID hand-off."""

    def __init__(
        self,
        actions: CharacterActions,
        hid: HidClient,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        ttl_ms_default: int = TTL_DEFAULT_MS,
        ttl_ms_min: int = TTL_MIN_MS,
        ttl_ms_max: int = TTL_MAX_MS,
        max_line_bytes: int = MAX_LINE_BYTES,
        watchdog_interval_sec: float = WATCHDOG_INTERVAL_SEC,
        on_event: Optional[Callable[[str, dict], None]] = None,
    ) -> None:
        self.actions = actions
        self.hid = hid
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.ttl_ms_default = int(ttl_ms_default)
        self.ttl_ms_min = int(ttl_ms_min)
        self.ttl_ms_max = int(ttl_ms_max)
        self.max_line_bytes = int(max_line_bytes)
        self.watchdog_interval_sec = float(watchdog_interval_sec)
        self.on_event = on_event

        self.stats = OverrideStats()
        self._state_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._session: Optional[OverrideSession] = None
        self._session_seq = 0
        self._owner_seq = 0
        self._active_flag = False
        self._mover = KvmOverrideMover(hid, actions.hid_lock, self.stats)
        self._server: Optional[_OverrideTcpServer] = None
        self._watchdog: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        try:
            self._server = _OverrideTcpServer((self.host, self.requested_port), _OverrideHandler, self)
        except OSError:
            self._server = None
            return False
        self.port = int(self._server.server_address[1])
        self._mover.start()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="kvm-override-watchdog", daemon=True)
        self._watchdog.start()
        threading.Thread(target=self._server.serve_forever, name="kvm-override-accept", daemon=True).start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.deactivate("shutdown")
        server, self._server = self._server, None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        self._mover.stop()
        if self._watchdog is not None:
            self._watchdog.join(timeout=1.0)
        try:
            self.actions.release_all()
        finally:
            self.stats.releases += 1

    # -- socket bookkeeping ------------------------------------------------
    def register_socket(self, sock: socket.socket) -> int:
        with self._state_lock:
            self._owner_seq += 1
            return self._owner_seq

    def unregister_socket(self, owner: int) -> None:
        session = self._session
        if session is not None and session.owner_id == owner:
            with self._stats_lock:
                self.stats.disconnects += 1
            self.deactivate("disconnect")

    def write_reply(self, wfile, reply: dict) -> None:
        try:
            wfile.write((json.dumps(reply, separators=(",", ":")) + "\n").encode("utf-8"))
            wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # -- session control ---------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active_flag

    def status(self) -> dict:
        session = self._session
        now = time.monotonic()
        with self._stats_lock:
            stats = self.stats.as_dict()
        if session is None:
            return {"active": False, "sessions": stats["sessions"], "stats": stats, "seq": self._session_seq}
        return {
            "active": True,
            "seq": session.seq,
            "game_type": session.game_type,
            "phase": session.phase,
            "mouse_mode": session.mouse_mode,
            "started_at": session.started_at,
            "ttl_ms": session.ttl_ms,
            "ttl_remaining_ms": max(0, int((session.expires_at - now) * 1000.0)),
            "stats": stats,
        }

    def _clamp_ttl(self, value) -> int:
        try:
            ttl = int(value)
        except (TypeError, ValueError):
            ttl = self.ttl_ms_default
        return max(self.ttl_ms_min, min(self.ttl_ms_max, ttl))

    def _notify(self, event: str, payload: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event, payload)
        except Exception:
            pass

    def activate(self, owner: int, params: dict) -> dict:
        now = time.monotonic()
        ttl_ms = self._clamp_ttl(params.get("ttl_ms", self.ttl_ms_default))
        mouse_mode = str(params.get("mouse_mode", "absolute") or "absolute")
        game_type = str(params.get("game_type", "") or "")
        phase = str(params.get("phase", "") or "")
        take_over = bool(params.get("release_all", True))

        with self._state_lock:
            previous = self._session
            if previous is not None:
                self._flush_pending_locked()
                self._release_buttons_locked(previous)
                prior_mode = previous.prior_mouse_mode
                self._session_seq += 1
            else:
                prior_mode = self.hid.status.mouse_mode
                self._session_seq += 1

            self.actions.begin_override()
            with self.actions.hid_lock:
                if take_over:
                    self.hid.release_all()
                if mouse_mode and mouse_mode != "keep":
                    self.hid.set_mouse_mode(mouse_mode)

            self._session = OverrideSession(
                owner_id=owner,
                seq=self._session_seq,
                ttl_ms=ttl_ms,
                started_at=now,
                expires_at=now + ttl_ms / 1000.0,
                last_seen=now,
                game_type=game_type,
                phase=phase,
                mouse_mode=mouse_mode,
                prior_mouse_mode=prior_mode,
            )
            self._active_flag = True
            with self._stats_lock:
                self.stats.sessions += 1
                sessions = self.stats.sessions
        self._notify("start", {"seq": self._session_seq, "game_type": game_type, "phase": phase})
        return {
            "ok": True,
            "session_seq": self._session_seq,
            "ttl_ms": ttl_ms,
            "sessions": sessions,
            "mouse_mode": mouse_mode,
        }

    def deactivate(self, reason: str = "end") -> bool:
        with self._state_lock:
            session = self._session
            if session is None:
                self._active_flag = False
                return False
            self._flush_pending_locked()
            self._release_buttons_locked(session)
            with self.actions.hid_lock:
                if session.prior_mouse_mode and session.prior_mouse_mode != "keep":
                    self.hid.set_mouse_mode(session.prior_mouse_mode)
                self.hid.release_all()
            self._session = None
            self._active_flag = False
            self._session_seq += 1
            with self._stats_lock:
                if reason == "ttl":
                    self.stats.ttl_expired += 1
                self.stats.releases += 1
        self.actions.end_override()
        self._notify("end", {"reason": reason})
        return True

    def _flush_pending_locked(self) -> None:
        """Called with ``_state_lock`` held: flush then take ``hid_lock``."""
        self._mover.flush()

    def _release_buttons_locked(self, session: OverrideSession) -> None:
        buttons = sorted(session.held_buttons)
        session.held_buttons.clear()
        if not buttons:
            return
        with self.actions.hid_lock:
            for button in buttons:
                self.hid.mouse_button("up", button)

    def _watchdog_loop(self) -> None:
        interval = max(0.005, self.watchdog_interval_sec)
        while not self._stop.wait(interval):
            session = self._session
            if session is None:
                continue
            if time.monotonic() > session.expires_at:
                self.deactivate("ttl")

    # -- request handling --------------------------------------------------
    def handle_line(self, owner: int, raw: bytes) -> Optional[dict]:
        try:
            request = json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, UnicodeDecodeError):
            return {"ok": False, "code": "bad_request"}
        if not isinstance(request, dict):
            return {"ok": False, "code": "bad_request"}

        noreply = bool(request.get("noreply", False))
        request_id = request.get("id")
        op = str(request.get("op", "") or "")
        try:
            reply, silent = self._dispatch(owner, op, request)
        except Exception as exc:  # never kill the connection on a handler bug
            reply, silent = ({"ok": False, "code": "internal_error", "detail": str(exc)}, False)

        if noreply or silent:
            return None
        if reply is None:
            reply = {"ok": True}
        if request_id is not None:
            reply.setdefault("id", request_id)
        return reply

    def _dispatch(self, owner: int, op: str, request: dict) -> tuple[Optional[dict], bool]:
        if op == "ping":
            return ({"ok": True, "pong": True, "active": self._active_flag, "seq": self._session_seq}, False)

        session = self._session
        if op == "start":
            return (self.activate(owner, request), False)

        if op in ("heartbeat", "move_px", "mouse_down", "mouse_up", "click", "release_all", "end"):
            if session is None or not self._active_flag:
                with self._stats_lock:
                    self.stats.rejected += 1
                return ({"ok": False, "code": "not_active"}, False)
            if session.owner_id != owner:
                with self._stats_lock:
                    self.stats.rejected += 1
                return ({"ok": False, "code": "not_owner"}, False)

        if op == "heartbeat":
            now = time.monotonic()
            session.last_seen = now
            session.expires_at = now + session.ttl_ms / 1000.0
            if "ttl_ms" in request:
                session.ttl_ms = self._clamp_ttl(request["ttl_ms"])
                session.expires_at = now + session.ttl_ms / 1000.0
            phase = request.get("phase")
            if phase is not None:
                session.phase = str(phase)
            return ({"ok": True, "ttl_ms": session.ttl_ms, "ttl_remaining_ms": int((session.expires_at - now) * 1000)}, False)

        if op == "move_px":
            # Hot path: intentionally avoids _state_lock (latest-wins coalescing).
            x = _finite(request.get("x"), 0.0)
            y = _finite(request.get("y"), 0.0)
            width = int(_finite(request.get("width"), 0.0))
            height = int(_finite(request.get("height"), 0.0))
            if width <= 0 or height <= 0:
                return ({"ok": False, "code": "bad_geometry"}, False)
            button = str(request.get("button", "none") or "none")
            self._mover.submit(x, y, width, height, button)
            return ({"ok": True}, False)

        if op == "mouse_down":
            button = str(request.get("button", "left") or "left")
            self._maybe_move(session, request)
            with self.actions.hid_lock:
                self.hid.mouse_button("down", button)
            session.held_buttons.add(button)
            return ({"ok": True}, False)

        if op == "mouse_up":
            button = str(request.get("button", "left") or "left")
            with self.actions.hid_lock:
                self.hid.mouse_button("up", button)
            session.held_buttons.discard(button)
            return ({"ok": True}, False)

        if op == "click":
            button = str(request.get("button", "left") or "left")
            self._maybe_move(session, request)
            with self.actions.hid_lock:
                try:
                    self.hid.mouse_button("down", button)
                    self.hid.mouse_button("up", button)
                finally:
                    session.held_buttons.discard(button)
            return ({"ok": True}, False)

        if op == "release_all":
            with self._state_lock:
                self._flush_pending_locked()
                self._release_buttons_locked(session)
                with self.actions.hid_lock:
                    self.hid.release_all()
                with self._stats_lock:
                    self.stats.releases += 1
            return ({"ok": True}, False)

        if op == "end":
            self.deactivate("end")
            return ({"ok": True}, False)

        return ({"ok": False, "code": "unknown_op"}, False)

    def _maybe_move(self, session: OverrideSession, request: dict) -> None:
        if "x" not in request or "y" not in request:
            return
        width = int(_finite(request.get("width"), 0.0))
        height = int(_finite(request.get("height"), 0.0))
        if width <= 0 or height <= 0:
            return
        self._mover.submit(
            _finite(request.get("x"), 0.0),
            _finite(request.get("y"), 0.0),
            width,
            height,
        )
        self._mover.flush()


def _finite(value, default: float) -> float:
    """Reject NaN/Infinity coming off the wire (security invariant)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number
