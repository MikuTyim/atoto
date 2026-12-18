"""Game action abstraction: the single place where bot input is emitted.

Responsibilities (SKILL.md Phase 1.2):
  * own the shared ``hid_lock`` used by navigation, combat and the override server;
  * gate every bot write on ``override_active`` / ``human_paused`` unless
    ``bypass_override=True`` (emergency teardown and ``release_all``);
  * provide interruptible sleeps so an override start aborts long action waits;
  * expose ``wait_interruptible``, ``consume_tap_impulse`` and
    ``reset_transient_state_on_resume`` to the navigation/combat layers.

All HID writes are funneled through :meth:`_write`, and every composite action
wraps execution in ``try ... finally: release_all()`` so a crash or an override
never leaves a key physically held down.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .hid_client import HidClient, HidError

# Logical action names -> default gateway key names (overridable via config).
DEFAULT_KEYMAP = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "jump": "alt",
    "teleport": "x",
    "attack": "ctrl",
    "skill_1": "a",
    "skill_2": "s",
    "pickup": "z",
    "hp_pot": "1",
    "mp_pot": "2",
}

HORIZONTAL_KEYS = ("left", "right")


@dataclass
class ActionStats:
    writes: int = 0
    dropped: int = 0
    keys_tapped: int = 0
    combos: int = 0
    releases: int = 0

    def as_dict(self) -> dict:
        return {
            "writes": self.writes,
            "dropped": self.dropped,
            "keys_tapped": self.keys_tapped,
            "combos": self.combos,
            "releases": self.releases,
        }


@dataclass
class ActionSnapshot:
    held_keys: tuple[str, ...] = ()
    direction: int = 0
    override_active: bool = False
    human_paused: bool = False
    last_tap_px: float = 0.0
    last_resume_at: float = 0.0
    stats: dict = field(default_factory=dict)


class CharacterActions:
    """Thread-safe, override-aware key/mouse action layer."""

    def __init__(
        self,
        hid: HidClient,
        keymap: Optional[dict] = None,
        *,
        walk_speed_px: float = 125.0,
        human_priority: bool = True,
    ) -> None:
        self.hid = hid
        self.keymap = dict(DEFAULT_KEYMAP)
        if keymap:
            self.keymap.update({k: v for k, v in keymap.items() if v})
        self.walk_speed_px = float(walk_speed_px)
        self.human_priority = bool(human_priority)

        self.hid_lock = threading.RLock()
        self.override_pause_event = threading.Event()
        self.override_resume_event = threading.Event()
        self.override_resume_event.set()
        self._override_active = False
        self._direction = 0
        self._held: set[str] = set()
        self._tap_px = 0.0
        self._tap_dt = 0.0
        self._last_tap_px = 0.0
        self._last_resume_at = 0.0
        self.stats = ActionStats()
        self._state_lock = threading.RLock()
        hid.set_suppressor(self._suppressed_by_bot_gate)

    # -- gates -------------------------------------------------------------
    @property
    def override_active(self) -> bool:
        return self._override_active

    @property
    def human_paused(self) -> bool:
        return self.human_priority and self.hid.human_active

    def _suppressed_by_bot_gate(self) -> bool:
        """Predicate installed on the HID client (defence in depth)."""
        return self._override_active or self.human_paused

    def _guard(self, bypass_override: bool) -> bool:
        if bypass_override:
            return True
        if self._override_active or self.human_paused:
            self.stats.dropped += 1
            return False
        return True

    # -- override lifecycle ------------------------------------------------
    def begin_override(self) -> bool:
        """Called by the override server when a minigame session starts."""
        first = not self._override_active
        self._override_active = True
        self.override_resume_event.clear()
        self.override_pause_event.set()
        if first:
            self._hard_release()
        return first

    def end_override(self, *, resume: bool = True) -> bool:
        was = self._override_active
        self._override_active = False
        self.override_pause_event.clear()
        if resume:
            self.override_resume_event.set()
        self.reset_transient_state_on_resume(time.monotonic())
        return was

    def reset_transient_state_on_resume(self, now: Optional[float] = None) -> None:
        """Wipe stale held keys and velocity/tap state after a pause ends."""
        with self.hid_lock:
            self._held.clear()
            self._direction = 0
            self._tap_px = 0.0
            self._tap_dt = 0.0
            self._last_resume_at = time.monotonic() if now is None else float(now)

    # -- interruptible sleep ----------------------------------------------
    def wait_interruptible(self, duration_s: float) -> bool:
        """Sleep up to ``duration_s``; return True when an override interrupted it."""
        deadline = time.monotonic() + max(0.0, float(duration_s))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            if self.override_pause_event.is_set() or self.human_paused:
                return True
            if self.override_pause_event.wait(min(remaining, 0.02)):
                return True

    def wait_for_resume(self, timeout_s: Optional[float] = None) -> bool:
        """Block a background thread while an override owns the input channel."""
        return self.override_resume_event.wait(timeout_s)

    # -- key helpers -------------------------------------------------------
    def key_for(self, action: str) -> str:
        return self.keymap.get(action, action)

    def _key_event(self, action: str, state: str, hold_ms: int = 0) -> dict:
        event = {"type": "key", "action": state, "key": self.key_for(action)}
        if hold_ms:
            event["hold_ms"] = int(hold_ms)
        return event

    def _write(self, events: Sequence[dict], *, bypass_override: bool = False) -> bool:
        if not events:
            return True
        if not self._guard(bypass_override):
            return False
        with self.hid_lock:
            try:
                ok = self.hid.send_input(events, bypass_override=bypass_override)
            except HidError:
                ok = False
            if ok:
                self.stats.writes += 1
            return ok

    # -- primitives --------------------------------------------------------
    def key_down(self, action: str, *, bypass_override: bool = False) -> bool:
        ok = self._write([self._key_event(action, "down")], bypass_override=bypass_override)
        if ok:
            with self._state_lock:
                self._held.add(action)
        return ok

    def key_up(self, action: str, *, bypass_override: bool = False) -> bool:
        ok = self._write([self._key_event(action, "up")], bypass_override=bypass_override)
        if ok:
            with self._state_lock:
                self._held.discard(action)
        return ok

    def tap_key(
        self,
        action: str,
        duration_s: float = 0.03,
        *,
        settle_s: float = 0.0,
        bypass_override: bool = False,
    ) -> bool:
        """Atomic down+up single event batch, then an optional short rest."""
        hold_ms = max(1, int(round(duration_s * 1000.0)))
        events = [self._key_event(action, "down", hold_ms=hold_ms), self._key_event(action, "up")]
        ok = self._write(events, bypass_override=bypass_override)
        if ok:
            self.stats.keys_tapped += 1
            if action in HORIZONTAL_KEYS:
                sign = -1.0 if action == "left" else 1.0
                dx = sign * self.walk_speed_px * float(duration_s)
                with self._state_lock:
                    self._tap_px += dx
                    self._tap_dt += float(duration_s)
                    self._last_tap_px = dx
        if settle_s > 0:
            self.wait_interruptible(settle_s)
        return ok

    def press_combo(self, sequence: Iterable[tuple[str, str]], *, gap_s: float = 0.0) -> bool:
        """Send a combo atomically, e.g. ``[("down", "down"), ("down", "jump")]``."""
        events = [self._key_event(action, state) for state, action in sequence]
        if not events:
            return True
        ok = self._write(events)
        if ok:
            self.stats.combos += 1
            with self._state_lock:
                for state, action in sequence:
                    if state == "down":
                        self._held.add(action)
                    else:
                        self._held.discard(action)
        if ok and gap_s > 0:
            self.wait_interruptible(gap_s)
        return ok

    def hold_keys(self, actions: Iterable[str]) -> bool:
        events = [self._key_event(a, "down") for a in actions]
        ok = self._write(events)
        if ok:
            with self._state_lock:
                self._held.update(actions)
        return ok

    def release_keys(self, actions: Iterable[str]) -> bool:
        actions = list(actions)
        events = [self._key_event(a, "up") for a in actions]
        ok = self._write(events)
        if ok:
            with self._state_lock:
                for a in actions:
                    self._held.discard(a)
        return ok

    def set_direction(self, direction: int) -> bool:
        """Set horizontal intent (-1 left, 0 neutral, +1 right) atomically."""
        direction = 0 if direction == 0 else (1 if direction > 0 else -1)
        with self._state_lock:
            if direction == self._direction:
                return True
            want = {1: "right", -1: "left"}.get(direction)
            drop = [k for k in HORIZONTAL_KEYS if k != want and k in self._held]
        events: list[dict] = [self._key_event(k, "up") for k in drop]
        if want:
            events.append(self._key_event(want, "down"))
        ok = self._write(events)
        if ok:
            with self._state_lock:
                for k in drop:
                    self._held.discard(k)
                if want:
                    self._held.add(want)
                self._direction = direction
        return ok

    @property
    def direction(self) -> int:
        return self._direction

    def jump(self, *, settle_s: float = 0.0) -> bool:
        return self.tap_key("jump", 0.03, settle_s=settle_s)

    def down_jump(self, *, press_s: float = 0.06, hold_s: float = 0.12) -> bool:
        """Down + jump combo used to drop through a platform."""
        ok = self.press_combo([("down", "down"), ("down", "jump")])
        if not ok:
            return False
        self.wait_interruptible(hold_s)
        self.release_keys(["down", "jump"])
        return True

    # -- mouse -------------------------------------------------------------
    def wheel(self, delta: int) -> bool:
        if not self._guard(False):
            return False
        with self.hid_lock:
            try:
                ok = self.hid.send_input([{"type": "mouse", "action": "wheel", "delta": int(delta)}])
            except HidError:
                ok = False
            if ok:
                self.stats.writes += 1
            return ok

    # -- teardown ----------------------------------------------------------
    def _hard_release(self) -> None:
        with self.hid_lock:
            try:
                self.hid.release_all()
            finally:
                with self._state_lock:
                    self._held.clear()
                    self._direction = 0
                self.stats.releases += 1

    def release_all(self, *, bypass_override: bool = True) -> bool:
        """Always bypasses gates: used by overrides, teardown and signal handlers."""
        with self.hid_lock:
            try:
                if not bypass_override and (self._override_active or self.human_paused):
                    self.stats.dropped += 1
                    return False
                ok = self.hid.release_all()
            finally:
                with self._state_lock:
                    self._held.clear()
                    self._direction = 0
                self.stats.releases += 1
        return ok

    # -- tap impulse feed for the 60 Hz minimap Kalman filter --------------
    def consume_tap_impulse(self) -> tuple[float, float]:
        """Return and clear accumulated sub-frame horizontal tap impulse."""
        with self._state_lock:
            px, dt = self._tap_px, self._tap_dt
            self._tap_px = 0.0
            self._tap_dt = 0.0
            return px, dt

    def peek_tap_impulse(self) -> tuple[float, float]:
        with self._state_lock:
            return self._tap_px, self._tap_dt

    # -- observability -----------------------------------------------------
    @property
    def held_keys(self) -> tuple[str, ...]:
        with self._state_lock:
            return tuple(sorted(self._held))

    def snapshot(self) -> ActionSnapshot:
        with self._state_lock:
            return ActionSnapshot(
                held_keys=tuple(sorted(self._held)),
                direction=self._direction,
                override_active=self._override_active,
                human_paused=self.human_paused,
                last_tap_px=self._last_tap_px,
                last_resume_at=self._last_resume_at,
                stats=self.stats.as_dict(),
            )
