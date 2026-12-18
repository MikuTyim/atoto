"""Shared test helpers. Synthetic SHM producer and mock HID gateway only."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import uuid
from multiprocessing import shared_memory

import numpy as np

HEADER_FORMAT = "<4sIIIIIIIQQI12x"
HEADER_SIZE = 64


class SyntheticShmWriter:
    """Test-only producer: creates and unlinks its own shared memory segment."""

    def __init__(self, name: str = "", *, width: int = 64, height: int = 48, fmt_code: int = 1, slots: int = 2) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fmt_code = int(fmt_code)
        self.slots = max(2, int(slots))
        self.slot_size = self.data_len * 2  # generous slot padding
        self.name = name or f"/atoto_test_{uuid.uuid4().hex[:10]}"
        if not self.name.startswith("/"):
            self.name = "/" + self.name
        self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=HEADER_SIZE + slots * self.slot_size)
        self.seq = 0
        self.active = 0
        self._lock = threading.Lock()
        self._write_header(seq=0, slot=0)

    @property
    def data_len(self) -> int:
        if self.fmt_code == 1:
            return self.width * self.height * 3
        if self.fmt_code == 0:
            return self.width * self.height * 2
        return self.width * self.height * 3 // 2

    def _write_header(self, *, seq: int, slot: int, data_len: int = -1, width: int = -1, height: int = -1) -> None:
        payload = struct.pack(
            HEADER_FORMAT,
            b"LKVM",
            1,
            self.slot_size,
            slot,
            self.width if width < 0 else width,
            self.height if height < 0 else height,
            self.fmt_code,
            self.data_len if data_len < 0 else data_len,
            seq,
            time.time_ns(),
            4242,
        )
        self.shm.buf[:HEADER_SIZE] = payload

    def payload_for(self, frame: np.ndarray) -> bytes:
        if self.fmt_code == 1:
            return frame.astype(np.uint8).tobytes()
        return frame.astype(np.uint8).tobytes()

    def write(self, frame: np.ndarray, *, seq: int = -1, torn: bool = False) -> int:
        """Publish one frame and return the sequence used."""
        with self._lock:
            self.seq = self.seq + 1 if seq < 0 else int(seq)
            slot = 1 - self.active
            payload = self.payload_for(frame)
            offset = HEADER_SIZE + slot * self.slot_size
            self.shm.buf[offset : offset + len(payload)] = payload
            self._write_header(seq=self.seq, slot=slot)
            if torn:
                # Re-publish a header from a different generation to simulate a tear.
                self._write_header(seq=self.seq + 2, slot=slot)
            self.active = slot
            return self.seq

    def write_header_only(self, *, seq: int, slot: int, data_len: int = -1) -> None:
        self._write_header(seq=seq, slot=slot, data_len=data_len)

    def close(self) -> None:
        try:
            self.shm.close()
            self.shm.unlink()
        except FileNotFoundError:
            pass


class MockHidGateway:
    """Minimal NDJSON HID gateway used to assert wire-level behaviour."""

    def __init__(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(4)
        self._server.settimeout(0.2)
        self.host, self.port = self._server.getsockname()
        self.requests: list[dict] = []
        self.human_active = False
        self.mouse_mode = "absolute"
        self.release_count = 0
        self.supports_move_px = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mock-hid", daemon=True)

    def start(self) -> "MockHidGateway":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buffer = b""
        try:
            while not self._stop.is_set():
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buffer += chunk
                while b"\n" in buffer:
                    line, _, buffer = buffer.partition(b"\n")
                    if not line.strip():
                        continue
                    try:
                        request = json.loads(line.decode())
                    except ValueError:
                        continue
                    reply = self._handle(request)
                    if reply is not None:
                        conn.sendall((json.dumps(reply) + "\n").encode())
        except OSError:
            return
        finally:
            conn.close()

    def _handle(self, request: dict) -> dict:
        self.requests.append(request)
        op = request.get("op")
        if op == "hello":
            return {"ok": True}
        if op == "input":
            return {"ok": True, "human_active": self.human_active}
        if op == "release_all":
            self.release_count += 1
            return {"ok": True}
        if op == "mouse_mode":
            self.mouse_mode = str(request.get("mode", self.mouse_mode))
            return {"ok": True, "mouse_mode": self.mouse_mode}
        if op == "move_px":
            return {"ok": True, "supports_move_px": self.supports_move_px}
        if op == "mouse_button":
            return {"ok": True}
        if op == "status":
            return {"ok": True, "human_active": self.human_active, "mouse_mode": self.mouse_mode, "supports_move_px": self.supports_move_px}
        return {"ok": False, "code": "unknown_op"}

    # -- assertions helpers -------------------------------------------------
    def inputs(self) -> list[dict]:
        return [r for r in self.requests if r.get("op") == "input"]

    def last_input(self) -> dict:
        inputs = self.inputs()
        return inputs[-1] if inputs else {}

    def wait_for(self, predicate, timeout: float = 1.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def wait_inputs(self, count: int = 1, timeout: float = 1.0) -> list[dict]:
        self.wait_for(lambda: len(self.inputs()) >= count, timeout)
        return self.inputs()

    def wait_releases(self, count: int, timeout: float = 1.0) -> bool:
        return self.wait_for(lambda: self.release_count >= count, timeout)

    def ops(self) -> list[str]:
        return [str(r.get("op")) for r in self.requests]
