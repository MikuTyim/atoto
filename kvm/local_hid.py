"""Local synthetic HID backend (no TCP gateway).

Single-machine counterpart of ``HidClient``. It translates the same NDJSON
event array (``{"type":"key","action":"down|up","key":...}`` and
``{"type":"mouse",...}``) into real Windows ``SendInput`` calls, presenting the
same public surface (``send_input/release_all/connected/poll_status/
stats_dict``) so ``CharacterActions`` works unchanged.

Only active when ``backend = "local"``. Requires Windows + ctypes.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

try:
    import ctypes
    from ctypes import wintypes
except Exception:  # pragma: no cover - non-Windows fallback
    ctypes = None  # type: ignore[assignment]
    wintypes = None  # type: ignore[assignment]

# Human-friendly key name -> Windows virtual-key code.
_KEY_VK: dict[str, int] = {
    "left": 0x25, "right": 0x27, "up": 0x26, "down": 0x28,
    "ctrl": 0x11, "alt": 0x12, "shift": 0x10,
    "space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B,
    "z": 0x5A, "x": 0x58, "c": 0x43, "a": 0x41, "s": 0x53, "d": 0x44,
    "q": 0x51, "w": 0x57, "e": 0x45, "r": 0x52,
    "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
}

# Hardware scan codes (Set 1) — old games like 北斗/冒险岛 read DirectInput
# scan codes and ignore pure virtual-key SendInput. We emit KEYEVENTF_SCANCODE.
_KEY_SCANCODE: dict[str, int] = {
    "left": 0x4B, "right": 0x4D, "up": 0x48, "down": 0x50,
    "ctrl": 0x1D, "alt": 0x38, "shift": 0x2A,
    "space": 0x39, "enter": 0x1C, "tab": 0x0F, "esc": 0x01,
    "z": 0x2C, "x": 0x2D, "c": 0x2E, "a": 0x1E, "s": 0x1F, "d": 0x20,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13,
    "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05,
}

_KEYEVENT_KEYDOWN = 0x0000
_KEYEVENT_KEYUP = 0x0008
_KEYEVENTF_SCANCODE = 0x0008
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010


@dataclass
class LocalHidStats:
    sent: int = 0
    dropped: int = 0
    errors: int = 0

    def as_dict(self) -> dict:
        return {"sent": self.sent, "dropped": self.dropped, "errors": self.errors}


@dataclass
class LocalHidStatus:
    connected: bool = True
    human_active: bool = False
    mouse_mode: str = "absolute"
    supports_move_px: bool = True


class LocalHidClient:
    """SendInput-backed client mirroring the ``HidClient`` surface."""

    def __init__(self, *, human_priority: bool = False) -> None:
        self._lock = threading.RLock()
        self._human_priority = bool(human_priority)
        self._status = LocalHidStatus()
        self.stats = LocalHidStats()
        self._held: set[int] = set()
        self._suppressor = None
        self._ready = ctypes is not None

    # -- surface compat ----------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._ready

    @property
    def human_active(self) -> bool:
        return self._status.human_active

    @property
    def status(self) -> LocalHidStatus:
        return self._status

    def connect(self) -> bool:
        return self._ready

    def ensure_connected(self) -> bool:
        return self._ready

    def poll_status(self) -> LocalHidStatus:
        return self._status

    def set_suppressor(self, suppressor) -> None:
        """Accept the bot-gate callable from CharacterActions (compat).

        We fold it into our own ``suppressed`` evaluation so override/human
        pauses still drop synthetic key events.
        """
        self._suppressor = suppressor

    @property
    def suppressed(self) -> bool:  # type: ignore[override]
        if self._human_priority and self._status.human_active:
            return True
        try:
            return bool(self._suppressor and self._suppressor())
        except Exception:
            return False

    # -- input delivery -----------------------------------------------------
    def _send_key(self, name: str, up: bool) -> None:
        if not self._ready:
            return
        scan = _KEY_SCANCODE.get(name)
        if scan is None:
            self.stats.errors += 1
            return
        flags = (_KEYEVENT_KEYUP if up else _KEYEVENT_KEYDOWN) | _KEYEVENTF_SCANCODE
        # wVk=0, wScan=<hardware scan code>, SCANCODE flags: old DirectInput games read this.
        inputs = InputKey(0, scan, 0, flags)
        n = ctypes.windll.user32.SendInput(1, ctypes.byref(inputs), ctypes.sizeof(inputs))
        if n != 1:
            self.stats.errors += 1

    def send_input(self, events: Iterable[dict], *, bypass_override: bool = False, expect_reply: bool = False) -> bool:
        batch = list(events)
        if not batch:
            return True
        if not bypass_override and self.suppressed:
            self.stats.dropped += 1
            return False
        ok = True
        with self._lock:
            for ev in batch:
                etype = ev.get("type", "key")
                action = str(ev.get("action", "")).lower()
                if etype == "key":
                    name = str(ev.get("key", "")).lower()
                    if name not in _KEY_SCANCODE:
                        self.stats.errors += 1
                        ok = False
                        continue
                    up = action == "up"
                    try:
                        self._send_key(name, up)
                        if up:
                            self._held.discard(name)
                        else:
                            self._held.add(name)
                        self.stats.sent += 1
                    except Exception:
                        self.stats.errors += 1
                        ok = False
                elif etype == "mouse":
                    # Minimal support: left click down/up.
                    btn = str(ev.get("button", "left")).lower()
                    flag_down = _MOUSEEVENTF_LEFTDOWN if btn == "left" else _MOUSEEVENTF_RIGHTDOWN
                    flag_up = _MOUSEEVENTF_LEFTUP if btn == "left" else _MOUSEEVENTF_RIGHTUP
                    try:
                        self._send_mouse(flag_up if action == "up" else flag_down)
                        self.stats.sent += 1
                    except Exception:
                        self.stats.errors += 1
                        ok = False
        return ok

    def _send_mouse(self, flags: int) -> None:
        if not self._ready:
            return
        inp = MouseInput(flags, 0)
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def release_all(self) -> bool:
        """Release every key we currently hold (teardown-safe)."""
        if not self._ready:
            return True
        with self._lock:
            for vk in list(self._held):
                try:
                    self._send_key(vk, True)
                except Exception:
                    pass
            self._held.clear()
        return True

    def set_mouse_mode(self, mode: str) -> bool:
        self._status.mouse_mode = mode
        return True

    def move_px(self, x: int, y: int, width: int, height: int, *, button: str = "none") -> bool:
        return True

    def stats_dict(self) -> dict:
        payload = self.stats.as_dict()
        payload.update(
            {
                "connected": self.connected,
                "human_active": self.human_active,
                "mouse_mode": self._status.mouse_mode,
                "backend": "local",
            }
        )
        return payload


# -- ctypes input structs ---------------------------------------------------
if ctypes is not None and wintypes is not None:

    # ULONG_PTR (pointer-width unsigned) for dwExtraInfo, NOT a typed pointer.
    _ULONG_PTR = ctypes.c_size_t

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", _ULONG_PTR)]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", _ULONG_PTR)]

    class _INPUT(ctypes.Structure):
        class _UNION(ctypes.Union):
            _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _UNION)]

    def InputKey(vk: int, scan: int, flags: int, extra: int = 0) -> "_INPUT":
        inp = _INPUT()
        inp.type = 1  # INPUT_KEYBOARD
        inp.ki = _KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=extra)
        return inp

    def MouseInput(flags: int, extra: int = 0) -> "_INPUT":
        inp = _INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=extra)
        return inp
else:  # pragma: no cover
    def InputKey(vk: int, flags: int, extra):  # type: ignore
        return None

    def MouseInput(flags: int, extra):  # type: ignore
        return None
