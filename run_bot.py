#!/usr/bin/env python3
"""CLI entrypoint: boot the bot with graceful SIGINT/SIGTERM shutdown.

Examples::

    python run_bot.py --check                       # validate config only
    python run_bot.py                              # full runtime + web UI
    python run_bot.py --duration 20 --print-state   # smoke test, then exit
    python run_bot.py --dry-run                     # web UI only, no capture

Shutdown always ends with ``CharacterActions.release_all()`` so no key is ever
left physically held down.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Optional

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from kvm.shm_capture import FmtCode, expected_data_len  # noqa: E402
from web.runtime_engine import RuntimeEngine  # noqa: E402
from web.server import start_server  # noqa: E402

LOGGER = logging.getLogger("atoto")


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"config root must be an object: {path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="atoto — dual-machine KVM vision bot")
    parser.add_argument("--config", default=os.path.join(WORKSPACE, "config", "bot_config.json"))
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument("--shm-name", default="")
    parser.add_argument("--hid-host", default="")
    parser.add_argument("--hid-port", type=int, default=0)
    parser.add_argument("--web-host", default="")
    parser.add_argument("--web-port", type=int, default=0)
    parser.add_argument("--no-web", action="store_true", help="do not start the control plane")
    parser.add_argument("--no-override", action="store_true", help="do not start the override server")
    parser.add_argument("--no-combat", action="store_true", help="start with auto-combat disabled")
    parser.add_argument("--duration", type=float, default=0.0, help="run for N seconds then exit")
    parser.add_argument("--print-state", action="store_true", help="print the final state snapshot")
    parser.add_argument("--check", action="store_true", help="validate configuration and exit")
    parser.add_argument("--dry-run", action="store_true", help="skip capture attach (web UI only)")
    parser.add_argument("--shm-timeout", type=float, default=-1.0)
    parser.add_argument("--log-level", default="")
    return parser


def configure_logging(level: str, ring_handler: Optional[logging.Handler] = None) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        stream = logging.StreamHandler(stream=sys.stdout)
        stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
        root.addHandler(stream)
    if ring_handler is not None and ring_handler not in root.handlers:
        ring_handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(ring_handler)


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    overrides: dict = {}
    if args.shm_name:
        overrides.setdefault("shm", {})["name"] = args.shm_name
    if args.shm_timeout >= 0:
        overrides.setdefault("shm", {})["attach_timeout_sec"] = args.shm_timeout
    if args.hid_host:
        overrides.setdefault("hid", {})["host"] = args.hid_host
    if args.hid_port:
        overrides.setdefault("hid", {})["port"] = args.hid_port
    if args.web_host:
        overrides.setdefault("web", {})["host"] = args.web_host
    if args.web_port:
        overrides.setdefault("web", {})["port"] = args.web_port
    if args.no_web:
        overrides.setdefault("web", {})["enabled"] = False
    if args.no_override:
        overrides.setdefault("override_server", {})["enabled"] = False
    if args.no_combat:
        overrides.setdefault("combat", {})["enabled"] = False
    if args.log_level:
        overrides.setdefault("logging", {})["level"] = args.log_level
    return deep_merge(config, overrides)


def validate_config(config: dict, workspace: str) -> list[str]:
    problems: list[str] = []
    shm_name = str((config.get("shm") or {}).get("name", ""))
    if not shm_name:
        problems.append("shm.name is empty")
    host = str((config.get("hid") or {}).get("host", "127.0.0.1"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        problems.append(f"hid.host must be loopback, got {host}")
    web_host = str((config.get("web") or {}).get("host", "127.0.0.1"))
    if web_host not in ("127.0.0.1", "localhost", "::1"):
        problems.append(f"web.host must be loopback, got {web_host}")
    override_host = str((config.get("override_server") or {}).get("host", "127.0.0.1"))
    if override_host not in ("127.0.0.1", "localhost", "::1"):
        problems.append(f"override_server.host must be loopback, got {override_host}")

    physics_path = str((config.get("navigation") or {}).get("physics_profile", ""))
    physics_path = physics_path if os.path.isabs(physics_path) else os.path.join(workspace, physics_path)
    if not os.path.isfile(physics_path):
        problems.append(f"physics profile missing: {physics_path}")

    aliases = str((config.get("map_data") or {}).get("ocr_aliases", ""))
    aliases = aliases if os.path.isabs(aliases) else os.path.join(workspace, aliases)
    if aliases and not os.path.isfile(aliases):
        problems.append(f"map OCR aliases missing: {aliases}")

    map_dir = str((config.get("map_data") or {}).get("dir", "data/maps"))
    map_dir = map_dir if os.path.isabs(map_dir) else os.path.join(workspace, map_dir)
    if not os.path.isdir(map_dir):
        problems.append(f"map data directory missing: {map_dir}")

    expected = expected_data_len(int(FmtCode.YUY2), 1920, 1080)
    if expected != 1920 * 1080 * 2:
        problems.append("frame format math is inconsistent")
    return problems


def print_summary(config: dict, workspace: str) -> None:
    shm = config.get("shm") or {}
    hid = config.get("hid") or {}
    web = config.get("web") or {}
    override = config.get("override_server") or {}
    maps = config.get("map_data") or {}
    print("atoto configuration")
    print(f"  workspace      : {workspace}")
    print(f"  shared memory  : {shm.get('name')} (slots={shm.get('slots', 2)}, target={shm.get('target_fps')} FPS)")
    print(f"  HID gateway    : {hid.get('host')}:{hid.get('port')} human_priority={hid.get('human_priority')}")
    print(f"  override       : {override.get('host')}:{override.get('port')} enabled={override.get('enabled')}")
    print(f"  web control    : http://{web.get('host')}:{web.get('port')} enabled={web.get('enabled')}")
    print(f"  map dir        : {maps.get('dir')} active={maps.get('active_map_id') or '(auto)'}")
    print(f"  combat         : enabled={(config.get('combat') or {}).get('enabled')} mode={(config.get('combat') or {}).get('mode')}")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = os.path.abspath(args.workspace)
    try:
        config = apply_overrides(load_config(args.config), args)
    except (OSError, ValueError) as exc:
        print(f"cannot load config: {exc}", file=sys.stderr)
        return 2

    problems = validate_config(config, workspace)
    print_summary(config, workspace)
    if problems:
        print("configuration problems:")
        for problem in problems:
            print(f"  - {problem}")
        if args.check:
            return 1
    elif args.check:
        print("configuration OK")
        return 0

    engine = RuntimeEngine(config, workspace=workspace)
    configure_logging(str((config.get("logging") or {}).get("level", "INFO")), engine.log_handler)

    stop_event = threading.Event()

    def _handle(signum, _frame):
        LOGGER.warning("signal %s received, shutting down", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle)
        except (ValueError, OSError):  # pragma: no cover - non-main thread / windows quirks
            pass

    server = None
    web_cfg = config.get("web") or {}
    if bool(web_cfg.get("enabled", True)):
        try:
            server, _thread = start_server(
                engine,
                host=str(web_cfg.get("host", "127.0.0.1")),
                port=int(web_cfg.get("port", 8080)),
            )
            print(f"control plane: http://{web_cfg.get('host', '127.0.0.1')}:{engine.web_port}")
        except OSError as exc:
            LOGGER.error("control plane failed to bind: %s", exc)
            if not args.dry_run and args.duration <= 0:
                return 1

    if args.dry_run:
        LOGGER.warning("dry-run: capture attach disabled, web UI only")
        engine.running = False
    else:
        engine.start()

    started = time.monotonic()
    try:
        while not stop_event.is_set():
            if args.duration > 0 and (time.monotonic() - started) >= args.duration:
                break
            stop_event.wait(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            engine.actions.release_all()
        finally:
            pass
        engine.stop()
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        if args.print_state:
            print(json.dumps(engine.state_payload(), ensure_ascii=False, indent=2, default=str))
        LOGGER.info("bye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
