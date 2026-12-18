"""Static isolation scan: production code keeps the dual-machine red lines.

Scans every production package (never ``tests/``) for forbidden APIs:
local synthetic input, local screen grab, game memory reads, and any ownership
of the shared memory segment (``create=True`` / ``unlink``).
"""

from __future__ import annotations

import io
import os
import re
import tokenize
import unittest

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRODUCTION_DIRS = ("kvm", "map_data", "navigation", "vision", "combat", "web")
PRODUCTION_FILES = ("run_bot.py",)

# The single-machine local backend deliberately uses local screen grab
# (mss) and synthetic input (SendInput). It is an explicit user opt-in
# (backend = "local"), not a violation of the dual-machine red line.
LOCAL_BACKEND_FILES = {
    os.path.join("kvm", "local_capture.py"),
    os.path.join("kvm", "local_hid.py"),
}

FORBIDDEN = {
    "SendInput": "Win32 synthetic input",
    "SetCursorPos": "Win32 synthetic input",
    "keybd_event": "Win32 synthetic input",
    "mouse_event": "Win32 synthetic input",
    "ReadProcessMemory": "game memory reading",
    "WriteProcessMemory": "game memory writing",
    "ImageGrab": "local screen grab",
    "BitBlt": "local screen grab",
    "importmss": "local screen grab",
    "create=True": "shared memory ownership",
    ".unlink(": "shared memory ownership",
    "pymem": "game memory reading",
}


def strip_strings_and_comments(path: str) -> str:
    """Return executable tokens only (docstrings/comments may name banned APIs)."""
    with open(path, "rb") as handle:
        source = handle.read()
    pieces: list[str] = []
    try:
        for token in tokenize.tokenize(io.BytesIO(source).readline):
            if token.type in (
                tokenize.STRING,
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
            ):
                continue
            pieces.append(token.string)
    except tokenize.TokenError:
        return source.decode("utf-8", "replace")
    return re.sub(r"\s+", "", "".join(pieces))


def production_files() -> list[str]:
    files: list[str] = []
    for directory in PRODUCTION_DIRS:
        root = os.path.join(WORKSPACE, directory)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name != "__pycache__"]
            for name in filenames:
                if name.endswith(".py"):
                    files.append(os.path.join(dirpath, name))
    for name in PRODUCTION_FILES:
        path = os.path.join(WORKSPACE, name)
        if os.path.isfile(path):
            files.append(path)
    return files


class IsolationTest(unittest.TestCase):
    def test_production_packages_exist(self) -> None:
        for directory in PRODUCTION_DIRS:
            self.assertTrue(os.path.isdir(os.path.join(WORKSPACE, directory)), directory)
        self.assertGreaterEqual(len(production_files()), 15)

    def test_no_forbidden_apis_in_production(self) -> None:
        violations: list[str] = []
        for path in production_files():
            rel = os.path.relpath(path, WORKSPACE)
            if rel in LOCAL_BACKEND_FILES:
                continue  # explicit single-machine opt-in backend
            code = strip_strings_and_comments(path)
            for needle, reason in FORBIDDEN.items():
                if needle in code:
                    violations.append(f"{rel}: {needle} ({reason})")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_capture_client_attaches_read_only(self) -> None:
        code = strip_strings_and_comments(os.path.join(WORKSPACE, "kvm", "shm_capture.py"))
        self.assertIn("create=False", code)
        self.assertNotIn("create=True", code)
        self.assertNotIn(".unlink(", code)

    def test_shutdown_releases_all_keys(self) -> None:
        entry = strip_strings_and_comments(os.path.join(WORKSPACE, "run_bot.py"))
        self.assertIn("release_all()", entry)
        with open(os.path.join(WORKSPACE, "run_bot.py"), "r", encoding="utf-8") as handle:
            self.assertIn("SIGTERM", "".join(handle.read().split()))
        override = strip_strings_and_comments(os.path.join(WORKSPACE, "kvm", "override_server.py"))
        self.assertIn("release_all()", override)

    def test_override_server_is_loopback_only(self) -> None:
        with open(os.path.join(WORKSPACE, "kvm", "override_server.py"), "r", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn('DEFAULT_HOST = "127.0.0.1"', text)


if __name__ == "__main__":
    unittest.main()
