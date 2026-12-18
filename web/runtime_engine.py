"""Runtime orchestrator: threads, immutable snapshots, leases and override sleep.

Thread model (SKILL.md Step 2 / Phase 6.2):
  * capture + localization   60 Hz  (never blocked by OCR/TCP/JPEG)
  * vision                   ~30 Hz  (YOLO itself lives in its own worker)
  * status bar               10 Hz
  * combat / navigation      40 Hz
  * web control plane        ThreadingHTTPServer

Cross-thread rule: every reader (web, UI) only sees immutable snapshots or
already-encoded JPEG bytes; no consumer ever touches a live frame buffer.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

from combat.combat_engine import CombatConfig, CombatEngine, CombatObservation, CombatState
from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from kvm.override_server import OverrideServer
from kvm.shm_capture import KvmFrameGrabber
from map_data.map_loader import MapData, MapLoader
from map_data.map_reader import MapReader
from map_data.minimap_tracker import MinimapConfig, MinimapSample, MinimapTracker
from map_data.ocr_worker import OcrWorker
from navigation.navigator import NavObservation, NavigatorConfig, PlatformNavigator
from navigation.path_planner import PathPlanner
from navigation.physics import PhysicsProfile
from navigation.platform_graph import PlatformGraph
from navigation.world_graph import WorldGraph
from navigation.world_navigator import WorldNavigator, WorldObservation, WorldState
from vision.facing_detector import FacingDetector
from vision.hybrid_pipeline import HybridPipeline, draw_overlay
from vision.status_bar_reader import StatusBarConfig, StatusBarReader
from vision.yolo_detector import YoloDetector

LOGGER = logging.getLogger("atoto.runtime")
FRAME_LEASE_TTL_SEC = 2.5


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BotSnapshot:
    """Immutable cross-thread view of the bot (never mutated after publish)."""

    now: float = 0.0
    frame_version: int = 0
    capture_fps: float = 0.0
    vision_fps: float = 0.0
    stalled: bool = False
    paused: bool = False
    map_id: str = ""
    map_name: str = ""
    wx: float = 0.0
    wy: float = 0.0
    vx: float = 0.0
    platform_id: Optional[int] = None
    facing: int = 1
    localization: Optional[dict] = None
    combat: dict = field(default_factory=dict)
    navigation: dict = field(default_factory=dict)
    world: dict = field(default_factory=dict)
    status_bar: dict = field(default_factory=dict)
    vision: dict = field(default_factory=dict)
    gateway: dict = field(default_factory=dict)
    override: dict = field(default_factory=dict)
    mobs: tuple = ()

    def as_dict(self) -> dict:
        return {
            "now": self.now,
            "frame_version": self.frame_version,
            "capture": {
                "fps": round(self.capture_fps, 1),
                "stalled": self.stalled,
                "paused": self.paused,
            },
            "player": {
                "wx": round(self.wx, 2),
                "wy": round(self.wy, 2),
                "vx": round(self.vx, 2),
                "platform_id": self.platform_id,
                "facing": self.facing,
            },
            "map": {"id": self.map_id, "name": self.map_name},
            "localization": self.localization,
            "combat": self.combat,
            "navigation": self.navigation,
            "world": self.world,
            "status_bar": self.status_bar,
            "vision": self.vision,
            "gateway": self.gateway,
            "override": self.override,
            "mobs": [m for m in self.mobs],
        }


class RingLogHandler(logging.Handler):
    """Bounded in-memory log ring with credential redaction."""

    def __init__(self, capacity: int = 400) -> None:
        super().__init__()
        self.records: deque = deque(maxlen=max(10, int(capacity)))
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            return
        entry = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(message),
        }
        with self._lock:
            self.records.append(entry)

    def dump(self, limit: int = 200) -> list[dict]:
        with self._lock:
            items = list(self.records)
        return items[-max(1, int(limit)) :]


_REDACT_PATTERN = re.compile(
    r"(?i)\b(token|password|passwd|secret|auth|apikey|api_key)\b\s*[=:]\s*(\"[^\"]*\"|'[^']*'|\S+)"
)


def redact(text: str) -> str:
    """Mask credentials in log lines (passwords must never reach the UI)."""
    return _REDACT_PATTERN.sub(lambda match: f"{match.group(1)}=***", str(text))


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class RuntimeEngine:
    """Owns every runtime thread and exposes the control-plane surface."""

    def __init__(self, config: dict, *, workspace: str = ".") -> None:
        self.config = config or {}
        self.workspace = os.path.abspath(workspace)
        self.log_handler = RingLogHandler(int(self._cfg("web.log_ring_size", 400)))
        self.log_handler.setLevel(logging.INFO)

        self.running = False
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._threads: list[threading.Thread] = []
        self._lock = threading.RLock()
        self._state_lock = threading.RLock()

        # -- transport -----------------------------------------------------
        # backend = "kvm" (default, dual-machine) | "local" (single-machine
        # mss capture + SendInput). The local backends mirror the same surface.
        self.backend = str(self._cfg("backend", "kvm") or "kvm").lower()
        if self.backend == "local":
            from kvm.local_capture import LocalFrameGrabber
            from kvm.local_hid import LocalHidClient

            region_raw = self.config.get("local", {}).get("region") or {}
            region = None
            if isinstance(region_raw, dict) and region_raw.get("width"):
                region = (
                    int(region_raw.get("left", 0)),
                    int(region_raw.get("top", 0)),
                    int(region_raw.get("width", 0)),
                    int(region_raw.get("height", 0)),
                )
            self.grabber = LocalFrameGrabber(
                monitor=int(self._cfg("local.monitor", 1) or 1),
                region=region,
                target_fps=float(self._cfg("shm.target_fps", 60) or 60),
                stall_timeout_sec=float(self._cfg("shm.stall_timeout_sec", 0.75) or 0.75),
            )
            hid_cfg = self.config.get("hid", {}) or {}
            self.hid = LocalHidClient(human_priority=bool(hid_cfg.get("human_priority", True)))
        else:
            self.grabber = KvmFrameGrabber(
                str(self._cfg("shm.name", "LocalKVM_Frame_v1")),
                target_fps=float(self._cfg("shm.target_fps", 60) or 60),
                attach_timeout_sec=float(self._cfg("shm.attach_timeout_sec", 5.0) or 5.0),
                stall_timeout_sec=float(self._cfg("shm.stall_timeout_sec", 0.75) or 0.75),
            )
            hid_cfg = self.config.get("hid", {}) or {}
            self.hid = HidClient(
                host=str(hid_cfg.get("host", "127.0.0.1")),
                port=int(hid_cfg.get("port", 24900)),
                token=str(hid_cfg.get("token", "") or ""),
                connect_timeout_sec=float(hid_cfg.get("connect_timeout_sec", 1.5) or 1.5),
                reconnect_backoff_sec=float(hid_cfg.get("reconnect_backoff_sec", 0.5) or 0.5),
                max_line_bytes=int(hid_cfg.get("max_line_bytes", 65536) or 65536),
                human_priority=bool(hid_cfg.get("human_priority", True)),
            )
        self.actions = CharacterActions(
            self.hid,
            hid_cfg.get("keymap") or {},
            walk_speed_px=float(self._cfg("physics.walk_speed", 125) or 125),
            human_priority=bool(hid_cfg.get("human_priority", True)),
        )

        # -- physics / map -------------------------------------------------
        self.physics = self._load_physics()
        self.actions.walk_speed_px = self.physics.walk_speed_px
        self.loader = MapLoader(os.path.join(self.workspace, str(self._cfg("map_data.dir", "data/maps"))))
        self.ocr = OcrWorker(
            str(self._cfg("map_data.ocr_backend", "auto") or "auto"),
            max_hz=float(self._cfg("map_data.ocr_max_hz", 2.0) or 2.0),
        )
        self.status_ocr = OcrWorker(
            str(self._cfg("map_data.ocr_backend", "auto") or "auto"),
            max_hz=0.5,
        )
        self.map_reader = MapReader(
            self.loader,
            aliases_path=self._resolve(str(self._cfg("map_data.ocr_aliases", "config/map_ocr_aliases.json"))),
            title_roi=self._roi("map_data.title_roi", (0.0, 0.02, 0.42, 0.06)),
            min_bright_ratio=float(self._cfg("map_data.title_min_bright_ratio", 0.02) or 0.02),
            ocr=self.ocr,
        )
        self.tracker = MinimapTracker(
            MinimapConfig.from_dict(self.config.get("minimap")),
            walk_speed_px=self.physics.walk_speed_px,
            feet_offset=self.physics.feet_offset,
        )
        self.map_data: Optional[MapData] = None
        self.platform_graph: Optional[PlatformGraph] = None
        self.world_graph = WorldGraph(self.loader)
        self.navigator = PlatformNavigator(
            self.actions,
            self.physics,
            config=NavigatorConfig.from_dict(self.config.get("navigation"), self.physics),
        )
        self.world = WorldNavigator(
            self.actions,
            self.loader,
            self.physics,
            self.navigator,
            world_graph=self.world_graph,
            enable_intra_map_portals=bool(self._cfg("navigation.world.enable_intra_map_portals", True)),
            portal_settle_sec=float(self._cfg("navigation.world.portal_arrival_ocr_delay_sec", 0.3) or 0.3),
        )

        # -- vision --------------------------------------------------------
        vision_cfg = self.config.get("vision", {}) or {}
        self.detector = YoloDetector(
            str(vision_cfg.get("model_path", "") or ""),
            backend=str(vision_cfg.get("backend", "auto") or "auto"),
            input_width=int(vision_cfg.get("input_width", 640) or 640),
            input_height=int(vision_cfg.get("input_height", 640) or 640),
            conf=float(vision_cfg.get("conf", 0.4) or 0.4),
            iou=float(vision_cfg.get("iou", 0.45) or 0.45),
            classes=list(vision_cfg.get("classes") or []),
            exclude_rects=self._exclude_rects(),
        )
        self.pipeline = HybridPipeline(
            self.detector,
            target_fps=float(vision_cfg.get("target_fps", 30) or 30),
            keyframe_stride=int(vision_cfg.get("keyframe_stride", 3) or 3),
            exclude_rects=self._exclude_rects(),
            show_box_labels=bool(vision_cfg.get("show_box_labels", True)),
        )
        facing_cfg = vision_cfg.get("facing") or {}
        self.facing = FacingDetector(
            mode=str(facing_cfg.get("mode", "hybrid") or "hybrid"),
            hysteresis_frames=int(facing_cfg.get("hysteresis_frames", 3) or 3),
            min_conf=float(facing_cfg.get("min_conf", 0.55) or 0.55),
        )
        self.status_reader = StatusBarReader(StatusBarConfig.from_dict(self.config.get("status_bar")), self.status_ocr)

        # -- combat --------------------------------------------------------
        self.combat = CombatEngine(CombatConfig.from_dict(self.config.get("combat")), actions=self.actions, navigator=self.navigator)

        # -- override ------------------------------------------------------
        override_cfg = self.config.get("override_server", {}) or {}
        self.override_server = OverrideServer(
            self.actions,
            self.hid,
            host=str(override_cfg.get("host", "127.0.0.1")),
            port=int(override_cfg.get("port", 24910)),
            ttl_ms_default=int(override_cfg.get("ttl_ms_default", 2000)),
            ttl_ms_min=int(override_cfg.get("ttl_ms_min", 500)),
            ttl_ms_max=int(override_cfg.get("ttl_ms_max", 30000)),
            max_line_bytes=int(override_cfg.get("max_line_bytes", 65536)),
            watchdog_interval_sec=float(override_cfg.get("watchdog_interval_sec", 0.03) or 0.03),
            on_event=self._on_override_event,
        )

        # -- frames / leases -----------------------------------------------
        self._frame: Optional[np.ndarray] = None
        self._frame_version = 0
        self._jpeg: Optional[bytes] = None
        self._jpeg_version = -1
        self._jpeg_at = 0.0
        self._minimap_jpeg: Optional[bytes] = None
        self._minimap_version = -1
        self._minimap_at = 0.0
        self._leases: dict[str, float] = {}
        self._lease_ttl = float(self._cfg("web.frame_lease_ttl_sec", FRAME_LEASE_TTL_SEC) or FRAME_LEASE_TTL_SEC)
        self._jpeg_quality = int(self._cfg("web.frame_jpeg_quality", 70) or 70)
        self._frame_max_fps = float(self._cfg("web.frame_max_fps", 12) or 12)

        self._snapshot = BotSnapshot()
        self._sample: Optional[MinimapSample] = None
        self._override_state = {"active": False, "game_type": "", "phase": "", "started_at": 0.0}
        self._started_at = 0.0
        self._capture_attached = False
        self._lead_hits: deque = deque()
        self.started_at = 0.0
        self.web_port = int(self._cfg("web.port", 8080) or 8080)

    # -- config helpers ----------------------------------------------------
    def _cfg(self, dotted: str, default: Any) -> Any:
        node: Any = self.config
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    def _resolve(self, path: str) -> str:
        if not path:
            return ""
        return path if os.path.isabs(path) else os.path.join(self.workspace, path)

    def _roi(self, dotted: str, default) -> tuple[float, float, float, float]:
        value = self._cfg(dotted, None)
        if isinstance(value, dict):
            return (
                float(value.get("nx", default[0]) or 0.0),
                float(value.get("ny", default[1]) or 0.0),
                float(value.get("nw", default[2]) or 0.0),
                float(value.get("nh", default[3]) or 0.0),
            )
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            return tuple(float(v) for v in value[:4])  # type: ignore[return-value]
        return default

    def _load_physics(self) -> PhysicsProfile:
        path = self._resolve(str(self._cfg("navigation.physics_profile", "config/physics_profile.json")))
        try:
            return PhysicsProfile.from_json(path)
        except (OSError, ValueError):
            LOGGER.warning("physics profile missing at %s, using defaults", path)
            return PhysicsProfile()

    def _exclude_rects(self) -> list[tuple[float, float, float, float]]:
        rects: list[tuple[float, float, float, float]] = []
        if bool(self._cfg("vision.exclude_minimap", True)):
            roi = self._roi("minimap.roi", (0.0, 0.0, 0.0, 0.0))
            if roi[2] > 0 and roi[3] > 0:
                rects.append(roi)
        if bool(self._cfg("vision.exclude_hud", True)):
            rects.append(self._roi("status_bar.roi", (0.0, 0.93, 1.0, 0.07)))
        return rects

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        if self.running:
            return True
        self._stop.clear()
        self._resume.set()
        self.started_at = time.time()
        self.ocr.start()
        self.status_ocr.start()
        self._capture_attached = self.grabber.start(timeout=float(self._cfg("shm.attach_timeout_sec", 5.0) or 5.0))
        if not self._capture_attached:
            LOGGER.warning("shared memory '%s' not attached yet; capture thread will keep retrying", self.grabber._client.name)
        self.hid.connect()
        self.pipeline.start()
        self.world_graph.refresh()
        self._apply_initial_map()
        if bool(self._cfg("override_server.enabled", True)):
            if self.override_server.start():
                LOGGER.info("override server listening on %s:%s", self.override_server.host, self.override_server.port)
            else:
                LOGGER.warning("override server could not bind %s:%s", self.override_server.host, self.override_server.port)
        self.running = True
        for name, target in (
            ("capture", self._capture_loop),
            ("vision", self._vision_loop),
            ("status", self._status_loop),
            ("combat", self._combat_loop),
        ):
            thread = threading.Thread(target=target, name=f"atoto-{name}", daemon=True)
            thread.start()
            self._threads.append(thread)
        LOGGER.info("runtime started (workspace=%s)", self.workspace)
        return True

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self._stop.set()
        self._resume.set()
        try:
            self.actions.release_all()
        finally:
            pass
        try:
            self.override_server.stop()
        except Exception:
            pass
        self.pipeline.stop()
        self.ocr.stop()
        self.status_ocr.stop()
        self.hid.close()
        self.grabber.close()
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads.clear()
        LOGGER.info("runtime stopped")

    # -- threads -----------------------------------------------------------
    def _wait_resume(self, timeout: float = 0.05) -> bool:
        if self._resume.is_set():
            return False
        self._resume.wait(timeout)
        return True

    def _capture_loop(self) -> None:
        interval = 1.0 / max(float(self._cfg("shm.target_fps", 60) or 60), 1.0)
        next_at = time.monotonic()
        while not self._stop.is_set():
            if self._wait_resume():
                continue
            if not self.grabber.attached:
                if not self.grabber.start(timeout=0.2):
                    time.sleep(0.2)
                    continue
                self._capture_attached = True
            frame = self.grabber.read()
            now = time.monotonic()
            if frame is None:
                self._sleep_until(next_at + interval)
                next_at = max(next_at + interval, time.monotonic() - interval)
                continue
            with self._lock:
                self._frame = frame
                self._frame_version += 1
                version = self._frame_version
            try:
                self._localize(frame, now)
                self._maybe_read_title(frame, now)
                self._encode_preview(frame, now, version)
                self._publish(now)
            except Exception as exc:  # a perception bug must never kill capture
                LOGGER.exception("capture tick failed: %s", exc)
            next_at += interval
            self._sleep_until(next_at)

    def _sleep_until(self, deadline: float) -> None:
        delay = deadline - time.monotonic()
        if delay > 0:
            self._stop.wait(min(delay, 0.05))

    def _localize(self, frame, now: float) -> None:
        tap_px, tap_dt = self.actions.consume_tap_impulse()
        sample = self.tracker.update(
            frame,
            now=now,
            dir_cmd=self.actions.direction,
            exec_state=self.navigator.exec_state,
            ladder_id=None,
            tap_px=tap_px,
            tap_dt=tap_dt,
        )
        if sample is not None:
            self._sample = sample

    def _maybe_read_title(self, frame, now: float) -> None:
        if now - getattr(self, "_last_title_at", 0.0) < 0.5:
            return
        self._last_title_at = now
        match = self.map_reader.detect(frame, now=now)
        if match is None:
            return
        if match.map_id and match.map_id != (self.map_data.map_id if self.map_data else ""):
            self._apply_map(match.map_id, name=match.name)

    def _vision_loop(self) -> None:
        interval = 1.0 / max(float(self._cfg("vision.target_fps", 30) or 30), 1.0)
        while not self._stop.is_set():
            if self._wait_resume():
                continue
            with self._lock:
                frame = None if self._frame is None else self._frame
            if frame is None:
                self._stop.wait(0.05)
                continue
            try:
                snapshot = self.pipeline.step(frame)
                self.facing.update(
                    now=time.monotonic(),
                    frame=frame,
                    player_box=snapshot.player_box,
                    motion_dx=self._sample.vx if self._sample else 0.0,
                    detections=snapshot.detections,
                )
            except Exception as exc:
                LOGGER.exception("vision tick failed: %s", exc)
            self._stop.wait(interval)

    def _status_loop(self) -> None:
        interval = 1.0 / max(float(self._cfg("status_bar.read_hz", 10) or 10), 1.0)
        while not self._stop.is_set():
            if self._wait_resume():
                continue
            with self._lock:
                frame = self._frame
            if frame is not None:
                try:
                    self.status_reader.update(frame, time.monotonic())
                except Exception as exc:
                    LOGGER.exception("status bar tick failed: %s", exc)
            self._stop.wait(interval)

    def _combat_loop(self) -> None:
        interval = 1.0 / max(float(self._cfg("combat.hz", 40) or 40), 1.0)
        while not self._stop.is_set():
            if self._wait_resume():
                continue
            if self.actions.override_active or self.actions.human_paused:
                self._stop.wait(interval)
                continue
            now = time.monotonic()
            sample = self._sample
            platform_id = self._platform_at(sample)
            obs = NavObservation(
                now=now,
                wx=sample.wx if sample else 0.0,
                wy=sample.wy if sample else 0.0,
                vx=sample.vx if sample else 0.0,
                platform_id=platform_id,
                facing=self.facing.result.direction,
            )
            try:
                world_active = self.world.state not in (WorldState.IDLE, WorldState.ARRIVED, WorldState.FAILED)
                if world_active:
                    self.world.tick(
                        WorldObservation(
                            now=now,
                            map_id=self.map_data.map_id if self.map_data else "",
                            wx=obs.wx,
                            wy=obs.wy,
                            vx=obs.vx,
                            platform_id=platform_id,
                            facing=obs.facing,
                        )
                    )
                else:
                    self.navigator.tick(obs)
                mobs = self._mobs_world()
                intent = self.combat.tick(
                    CombatObservation(
                        now=now,
                        wx=obs.wx,
                        wy=obs.wy,
                        vx=obs.vx,
                        facing=self.facing.result.direction,
                        platform_id=platform_id,
                        mobs=mobs,
                        localization_valid=sample is not None,
                        hp_pct=self.status_reader.snapshot.hp_pct,
                        map_id=self.map_data.map_id if self.map_data else "",
                    )
                )
                if world_active and intent.state in (CombatState.PATROL.value, CombatState.IDLE.value):
                    self.actions.set_direction(0)
            except Exception as exc:
                LOGGER.exception("combat tick failed: %s", exc)
                self.actions.release_all()
            self._stop.wait(interval)

    # -- perception -> world ------------------------------------------------
    def _platform_at(self, sample: Optional[MinimapSample]) -> Optional[int]:
        if sample is None or self.map_data is None:
            return None
        platform = self.map_data.platform_for_x(sample.wx, tolerance=4.0)
        if platform is None:
            platform = self.map_data.nearest_platform(sample.wx, sample.wy)
            if platform is not None and abs(platform.y_at(sample.wx) - sample.wy) > 60.0:
                return None
        return platform.id if platform is not None else None

    def _mobs_world(self) -> tuple[tuple[float, float], ...]:
        snapshot = self.pipeline.latest
        if not snapshot.mobs or self._frame is None:
            return ()
        frame_w = self._frame.shape[1]
        frame_h = self._frame.shape[0]
        anchor_x = frame_w * float(self._cfg("vision.player_anchor.nx", 0.5) or 0.5)
        anchor_y = frame_h * float(self._cfg("vision.player_anchor.ny", 0.62) or 0.62)
        wx = self._sample.wx if self._sample else 0.0
        wy = self._sample.wy if self._sample else 0.0
        lag = self.physics.obs_lag_sec
        vx = self._sample.vx if self._sample else 0.0
        out: list[tuple[float, float]] = []
        for mob in snapshot.mobs:
            mx = wx + (mob.cx - anchor_x) + vx * lag
            my = wy + (mob.cy - anchor_y)
            out.append((mx, my))
        return tuple(out)

    # -- map binding -------------------------------------------------------
    def _apply_initial_map(self) -> None:
        active = str(self._cfg("map_data.active_map_id", "") or "")
        if active:
            self._apply_map(active)
            return
        available = self.loader.available_maps()
        if available:
            self._apply_map(available[0])
        else:
            LOGGER.warning("no map JSON found under %s", self.loader.directory)

    def _apply_map(self, map_id: str, *, name: str = "") -> bool:
        data = self.loader.load(map_id)
        if data is None:
            LOGGER.warning("map data for %s not found", map_id)
            if name:
                self.map_data = MapData(map_id=str(map_id), name=name)
                self.tracker.set_map(None)
            return False
        self.map_data = data
        self.tracker.set_map(data)
        self.platform_graph = PlatformGraph(
            data,
            self.physics,
            enable_teleport=bool(self._cfg("navigation.enable_teleport", True)),
            enable_portals=bool(self._cfg("navigation.enable_portals", True)),
        )
        self.navigator.bind(self.platform_graph, PathPlanner(self.platform_graph, self.physics))
        self.world.bind_map(data)
        centers = {p.id: p.mid_x for p in data.platforms}
        self.combat.set_platform_centers(centers, data.mob_platforms())
        LOGGER.info("map bound: %s (%s) platforms=%d edges=%d", data.map_id, data.name, len(data.platforms), self.platform_graph.edge_count)
        return True

    # -- preview encoding --------------------------------------------------
    def _lease_active(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._state_lock:
            expired = [key for key, expiry in self._leases.items() if expiry < now]
            for key in expired:
                self._leases.pop(key, None)
            return bool(self._leases)

    def acquire_lease(self, client_id: str) -> None:
        with self._state_lock:
            self._leases[str(client_id or "default")] = time.monotonic() + self._lease_ttl

    def _encode_preview(self, frame, now: float, version: int) -> None:
        if cv2 is None or self.actions.override_active:
            return
        if not self._lease_active(now):
            return
        if now - self._jpeg_at < 1.0 / max(self._frame_max_fps, 1.0):
            return
        overlay = self.pipeline.latest
        image = draw_overlay(frame.copy(), overlay, show_labels=self.pipeline.show_box_labels) if overlay.detections else frame
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
        if not ok:
            return
        with self._lock:
            self._jpeg = buffer.tobytes()
            self._jpeg_version = version
            self._jpeg_at = now
        if now - self._minimap_at >= 0.2:
            self._encode_minimap(frame, now, version)

    def _encode_minimap(self, frame, now: float, version: int) -> None:
        nx, ny, nw, nh = self._roi("minimap.roi", (0.0, 0.0, 0.0, 0.0))
        if nw <= 0 or nh <= 0:
            return
        height, width = frame.shape[:2]
        x = int(nx * width)
        y = int(ny * height)
        w = max(1, int(nw * width))
        h = max(1, int(nh * height))
        crop = frame[y : y + h, x : x + w]
        if crop.size == 0:
            return
        ok, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
        if not ok:
            return
        with self._lock:
            self._minimap_jpeg = buffer.tobytes()
            self._minimap_version = version
            self._minimap_at = now

    # -- narrative snapshot ------------------------------------------------
    def _publish(self, now: float) -> None:
        sample = self._sample
        platform_id = self._platform_at(sample)
        mobs = tuple(round(m[0], 1) for m in self._mobs_world()) if self.pipeline.latest.mobs else ()
        snapshot = BotSnapshot(
            now=time.time(),
            frame_version=self._frame_version,
            capture_fps=self.grabber.capture_fps,
            vision_fps=self.pipeline.latest.fps,
            stalled=self.grabber.stalled,
            paused=self.grabber.paused,
            map_id=self.map_data.map_id if self.map_data else "",
            map_name=self.map_data.name if self.map_data else "",
            wx=sample.wx if sample else 0.0,
            wy=sample.wy if sample else 0.0,
            vx=sample.vx if sample else 0.0,
            platform_id=platform_id,
            facing=self.facing.result.direction,
            localization=sample.as_dict() if sample else None,
            combat=self.combat.snapshot(),
            navigation=self.navigator.snapshot(),
            world=self.world.snapshot(),
            status_bar=self.status_reader.snapshot.as_dict(),
            vision=self.pipeline.latest.as_dict(),
            gateway=self.hid.stats_dict(),
            override=self.override_server.status(),
            mobs=mobs,
        )
        self._snapshot = snapshot

    @property
    def snapshot(self) -> BotSnapshot:
        return self._snapshot

    # -- override ----------------------------------------------------------
    def _on_override_event(self, event: str, payload: dict) -> None:
        if event == "start":
            self._override_state = {
                "active": True,
                "game_type": payload.get("game_type", ""),
                "phase": payload.get("phase", ""),
                "started_at": time.time(),
            }
            self._resume.clear()
            self.grabber.set_paused(True)
            self.pipeline.set_paused(True)
            with self._state_lock:
                self._leases.clear()
            self.actions.release_all()
            LOGGER.info("override started: game=%s phase=%s", payload.get("game_type", ""), payload.get("phase", ""))
        else:
            self._override_state = {
                "active": False,
                "game_type": self._override_state.get("game_type", ""),
                "phase": self._override_state.get("phase", ""),
                "started_at": 0.0,
            }
            self.grabber.set_paused(False)
            self.pipeline.set_paused(False)
            self.navigator.reset_transient_on_resume()
            self.combat.reset_transient_state_on_resume(time.monotonic())
            self.actions.reset_transient_state_on_resume()
            self._resume.set()
            LOGGER.info("override ended (%s)", payload.get("reason", "end"))

    # -- read APIs ---------------------------------------------------------
    def state_payload(self) -> dict:
        snapshot = self._snapshot
        payload = snapshot.as_dict()
        payload.update(
            {
                "ok": True,
                "uptime_sec": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
                "running": self.running,
                "capture": {
                    **payload.get("capture", {}),
                    "attached": self.grabber.attached,
                    "paused": self.grabber.paused,
                    "stalled": self.grabber.stalled,
                    "fps": round(self.grabber.capture_fps, 1),
                    "size": list(self.grabber.frame_size),
                    "stats": self.grabber.stats.as_dict(),
                },
                "map": {
                    **payload.get("map", {}),
                    "platforms": len(self.map_data.platforms) if self.map_data else 0,
                    "mobs": len(self.map_data.mobs) if self.map_data else 0,
                    "edges": self.platform_graph.edge_count if self.platform_graph else 0,
                },
                "map_reader": self.map_reader.stats_dict(),
                "tracker": self.tracker.stats_dict(),
                "status_bar": self.status_reader.stats_dict(),
                "vision": self.pipeline.stats_dict(),
                "facing": self.facing.stats_dict(),
                "gateway": self.hid.stats_dict(),
                "actions": self.actions.snapshot().stats,
                "override": self.override_server.status(),
                "navigation": self.navigator.snapshot(),
                "web": {
                    "port": self.web_port,
                    "leases": len(self._leases),
                    "frame_version": self._frame_version,
                    "lease_ttl_sec": self._lease_ttl,
                },
                "physics": {
                    "walk_speed_px": round(self.physics.walk_speed_px, 2),
                    "jump_height": round(self.physics.jump_height, 2),
                    "speed_pct": self.physics.character_speed_pct,
                    "obs_lag_sec": self.physics.obs_lag_sec,
                    "teleport_dist_x": self.physics.teleport_dist_x,
                },
                "ocr": self.ocr.stats_dict(),
            }
        )
        return payload

    def logs(self, limit: int = 200) -> list[dict]:
        return self.log_handler.dump(limit)

    def topology(self) -> dict:
        data = self.map_data
        if data is None:
            return {"ok": True, "map": None, "platforms": [], "ropes": [], "portals": [], "edges": [], "mobs": []}
        edges = self.platform_graph.describe() if self.platform_graph else []
        return {
            "ok": True,
            "map": {
                "id": data.map_id,
                "name": data.name,
                "street": data.street,
                "width": data.width,
                "height": data.height,
                "minimap": {
                    "width": data.minimap.width,
                    "height": data.minimap.height,
                    "center_x": data.minimap.center_x,
                    "center_y": data.minimap.center_y,
                    "magnification": data.minimap.magnification,
                    "scale": data.minimap.scale,
                },
            },
            "platforms": [
                {
                    "id": p.id,
                    "x1": p.x1,
                    "y1": p.y1,
                    "x2": p.x2,
                    "y2": p.y2,
                    "segments": [list(seg) for seg in p.segments],
                    "width": p.width,
                    "narrow": p.width <= float(self._cfg("navigation.narrow_ledge_px", 40) or 40),
                }
                for p in data.platforms
            ],
            "ropes": [{"id": r.id, "x": r.x, "y1": r.y1, "y2": r.y2, "kind": r.kind} for r in data.ropes],
            "portals": [
                {"name": p.name, "x": p.x, "y": p.y, "type": p.type, "target_map": p.target_map, "target_portal": p.target_portal}
                for p in data.portals
            ],
            "mobs": [{"id": m.mob_id, "name": m.name, "x": m.x, "y": m.y, "count": m.count} for m in data.mobs],
            "edges": edges,
            "patrol": list(self.combat.patrol_ids),
            "player": {
                "wx": round(self._snapshot.wx, 1),
                "wy": round(self._snapshot.wy, 1),
                "feet_offset": self.physics.feet_offset,
                "platform_id": self._snapshot.platform_id,
            },
            "route": list(self.navigator.path[self.navigator.path_index :]) if self.navigator.path else [],
        }

    def topology_live(self) -> dict:
        snapshot = self._snapshot
        return {
            "ok": True,
            "t": round(time.time(), 3),
            "wx": round(snapshot.wx, 1),
            "wy": round(snapshot.wy, 1),
            "vx": round(snapshot.vx, 1),
            "platform_id": snapshot.platform_id,
            "facing": snapshot.facing,
            "state": snapshot.navigation.get("state", ""),
            "combat": snapshot.combat.get("state", ""),
            "sweep_index": snapshot.combat.get("sweep_index", 0),
            "override_active": bool(self.override_server.active),
            "fps": round(snapshot.capture_fps, 1),
            "frame_version": snapshot.frame_version,
        }

    def frame_jpeg(self, client_id: str, since_version: Optional[int]) -> tuple[int, Optional[bytes], dict]:
        if self.override_server.active:
            return 204, None, {"X-Override-Active": "1"}
        self.acquire_lease(client_id)
        with self._lock:
            jpeg = self._jpeg
            version = self._jpeg_version
        if jpeg is None:
            return 503, None, {"Retry-After": "0.2"}
        if since_version is not None and version == since_version:
            return 204, None, {"X-Frame-Version": str(version)}
        return 200, jpeg, {"X-Frame-Version": str(version), "Cache-Control": "no-store"}

    def minimap_jpeg(self, client_id: str, since_version: Optional[int]) -> tuple[int, Optional[bytes], dict]:
        if self.override_server.active:
            return 204, None, {"X-Override-Active": "1"}
        self.acquire_lease(client_id)
        with self._lock:
            jpeg = self._minimap_jpeg
            version = self._minimap_version
        if jpeg is None:
            return 204, None, {"X-Minimap": "unavailable"}
        if since_version is not None and version == since_version:
            return 204, None, {"X-Frame-Version": str(version)}
        return 200, jpeg, {"X-Frame-Version": str(version), "Cache-Control": "no-store"}

    # -- commands ----------------------------------------------------------
    def command(self, action: str, params: Optional[dict] = None) -> dict:
        params = params or {}
        handler = {
            "set_combat": self._cmd_set_combat,
            "set_mode": self._cmd_set_mode,
            "set_patrol": self._cmd_set_patrol,
            "set_vision": self._cmd_set_vision,
            "set_physics": self._cmd_set_physics,
            "set_skill": self._cmd_set_skill,
            "set_map": self._cmd_set_map,
            "set_tour": self._cmd_set_tour,
            "release_all": self._cmd_release_all,
            "key_test": self._cmd_key_test,
            "frame_lease": self._cmd_frame_lease,
            "stop_navigation": self._cmd_stop_navigation,
        }.get(str(action))
        if handler is None:
            return {"ok": False, "code": "unknown_action"}
        try:
            return handler(params)
        except (TypeError, ValueError) as exc:
            return {"ok": False, "code": "bad_params", "detail": str(exc)}

    def _cmd_set_combat(self, params: dict) -> dict:
        enabled = bool(params.get("enabled", True))
        self.combat.set_enabled(enabled)
        return {"ok": True, "enabled": enabled}

    def _cmd_set_mode(self, params: dict) -> dict:
        mode = str(params.get("mode", "coexist"))
        if mode not in ("coexist", "single_only", "aoe_only"):
            return {"ok": False, "code": "bad_mode"}
        self.combat.set_mode(mode)
        return {"ok": True, "mode": mode}

    def _cmd_set_patrol(self, params: dict) -> dict:
        platforms = params.get("platforms") or []
        if not isinstance(platforms, list):
            return {"ok": False, "code": "bad_params"}
        ids = [int(p) for p in platforms if _is_finite(p)]
        self.combat.set_patrol_platforms(ids)
        if "sweeps" in params:
            sweeps = int(params["sweeps"]) if _is_finite(params["sweeps"]) else 0
            self.combat.config = CombatConfig(**{**self.combat.config.__dict__, "sweeps": max(0, sweeps)})
        return {"ok": True, "platforms": ids, "sweeps": self.combat.config.sweeps}

    def _cmd_set_vision(self, params: dict) -> dict:
        if "conf" in params and _is_finite(params["conf"]):
            self.detector.conf = float(params["conf"])
        if "stride" in params and _is_finite(params["stride"]):
            self.pipeline.set_keyframe_stride(int(params["stride"]))
        if "target_fps" in params and _is_finite(params["target_fps"]):
            self.pipeline.set_target_fps(float(params["target_fps"]))
        if "show_box_labels" in params:
            self.pipeline.set_show_box_labels(bool(params["show_box_labels"]))
        return {"ok": True, "vision": self.pipeline.stats_dict()}

    def _cmd_set_physics(self, params: dict) -> dict:
        updates = {}
        if "speed_pct" in params and _is_finite(params["speed_pct"]):
            updates["character_speed_pct"] = min(max(float(params["speed_pct"]), 50.0), 200.0)
        if "teleport_dist_x" in params and _is_finite(params["teleport_dist_x"]):
            updates["teleport_dist_x"] = min(max(float(params["teleport_dist_x"]), 0.0), 500.0)
        if not updates:
            return {"ok": False, "code": "bad_params"}
        self.physics = PhysicsProfile(**{**self.physics.__dict__, **updates})
        self.actions.walk_speed_px = self.physics.walk_speed_px
        if self.map_data is not None:
            self._apply_map(self.map_data.map_id)
        return {"ok": True, "physics": {"speed_pct": self.physics.character_speed_pct, "walk_speed_px": self.physics.walk_speed_px}}

    def _cmd_set_skill(self, params: dict) -> dict:
        from combat.attack_skills import SkillSpec

        skill_payload = params.get("skill") or {}
        if not isinstance(skill_payload, dict) or not skill_payload.get("name"):
            return {"ok": False, "code": "bad_params"}
        self.combat.set_skill(SkillSpec.from_dict(skill_payload))
        return {"ok": True, "skills": [s.as_dict() for s in self.combat.config.skills]}

    def _cmd_set_map(self, params: dict) -> dict:
        map_id = str(params.get("map_id", "") or "")
        if not map_id:
            return {"ok": False, "code": "bad_params"}
        ok = self._apply_map(map_id)
        return {"ok": ok, "map_id": map_id}

    def _cmd_set_tour(self, params: dict) -> dict:
        maps = params.get("maps") or []
        if not isinstance(maps, list):
            return {"ok": False, "code": "bad_params"}
        loop = bool(params.get("loop", False))
        current = self.map_data.map_id if self.map_data else ""
        if maps:
            self.world.set_tour([str(m) for m in maps], loop=loop, start_map=current)
        else:
            self.world.clear()
        return {"ok": True, "tour": self.world.snapshot()}

    def _cmd_stop_navigation(self, _params: dict) -> dict:
        self.world.clear()
        self.navigator.clear_goal()
        self.actions.set_direction(0)
        return {"ok": True}

    def _cmd_release_all(self, _params: dict) -> dict:
        self.actions.release_all()
        return {"ok": True}

    def _cmd_key_test(self, params: dict) -> dict:
        key = str(params.get("key", "") or "")
        hold_ms = int(params.get("hold_ms", 60) or 60)
        if not key:
            return {"ok": False, "code": "bad_params"}
        if params.get("release", False):
            self.actions.key_up(key, bypass_override=True)
            return {"ok": True, "released": key}
        self.actions.tap_key(key, max(0.01, hold_ms / 1000.0), bypass_override=False)
        return {"ok": True, "tapped": key, "hold_ms": hold_ms}

    def _cmd_frame_lease(self, params: dict) -> dict:
        self.acquire_lease(str(params.get("client_id", "default")))
        return {"ok": True, "ttl_sec": self._lease_ttl}


def _is_finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return not (math.isnan(number) or math.isinf(number))
