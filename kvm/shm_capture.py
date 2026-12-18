"""Read-only shared-memory frame capture for the LocalKVM gateway.

The producer (capture agent) owns the segment; this module is a *client*:

  * attach with ``SharedMemory(name=..., create=False)``;
  * never write, never ``unlink()``, only ``close()`` the local handle;
  * tolerate producer restarts, frame tears and stalls without raising.

Header layout (64 bytes, little endian)::

    <4sIIIIIIIQQI12x
     magic="LKVM" | version | slot_size | active_slot | width | height
     | fmt_code | data_len | seq | timestamp_ns | writer_pid | pad 12x

Anti-tear read (SKILL.md Phase 1):
  unpack H1 -> copy slot payload -> unpack H2; accept when the first 48 header
  bytes are unchanged (case A), or when ``seq2 == seq1 + 1`` with the other slot
  active and unchanged geometry (case B).
"""

from __future__ import annotations

import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from multiprocessing import shared_memory
from typing import Optional

import numpy as np

try:  # OpenCV is only needed for decoding, keep import soft for linting/tests
    import cv2
except Exception:  # pragma: no cover - exercised only on broken installs
    cv2 = None  # type: ignore[assignment]

HEADER_MAGIC = b"LKVM"
HEADER_VERSION = 1
HEADER_FORMAT = "<4sIIIIIIIQQI12x"
HEADER_STRUCT = struct.Struct(HEADER_FORMAT)
HEADER_SIZE = HEADER_STRUCT.size
STABLE_PREFIX_SIZE = 48
SLOT_COUNT = 2


class FmtCode(IntEnum):
    """Pixel formats carried inside a slot."""

    YUY2 = 0
    BGR = 1
    NV12 = 2


def expected_data_len(fmt_code: int, width: int, height: int) -> int:
    """Payload byte count for a format/geometry pair (0 when unsupported)."""
    if width <= 0 or height <= 0:
        return 0
    try:
        fmt = FmtCode(int(fmt_code))
    except ValueError:
        return 0
    if fmt is FmtCode.YUY2:
        return width * height * 2
    if fmt is FmtCode.BGR:
        return width * height * 3
    if fmt is FmtCode.NV12:
        return width * height * 3 // 2
    return 0


@dataclass(frozen=True)
class FrameHeader:
    """Parsed 64-byte producer header."""

    magic: bytes
    version: int
    slot_size: int
    active_slot: int
    width: int
    height: int
    fmt_code: int
    data_len: int
    seq: int
    timestamp_ns: int
    writer_pid: int

    @property
    def fmt(self) -> Optional[FmtCode]:
        try:
            return FmtCode(int(self.fmt_code))
        except ValueError:
            return None

    @property
    def geometry_valid(self) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and self.active_slot in (0, 1)
            and self.slot_size > 0
            and self.data_len > 0
            and self.data_len <= self.slot_size
            and self.data_len == expected_data_len(self.fmt_code, self.width, self.height)
        )


def unpack_header(raw: bytes) -> FrameHeader:
    """Unpack the fixed 64-byte header (raises ``struct.error`` on short input)."""
    if len(raw) < HEADER_SIZE:
        raise struct.error(f"short header: {len(raw)} < {HEADER_SIZE}")
    return FrameHeader(*HEADER_STRUCT.unpack_from(raw, 0))


@dataclass(frozen=True)
class RawFrame:
    """One accepted raw frame: header plus an immutable copy of the payload."""

    header: FrameHeader
    payload: bytes
    received_at: float


@dataclass
class CaptureStats:
    frames: int = 0
    duplicates: int = 0
    tears: int = 0
    invalid: int = 0
    restarts: int = 0
    read_errors: int = 0

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "duplicates": self.duplicates,
            "tears": self.tears,
            "invalid": self.invalid,
            "restarts": self.restarts,
            "read_errors": self.read_errors,
        }


def normalize_shm_name(name: str) -> str:
    """POSIX requires a leading slash; Windows names must stay untouched."""
    if os.name == "nt" or not name:
        return name
    return name if name.startswith("/") else "/" + name


class ShmFrameClient:
    """Attach-once, read-many, never-write shared memory client."""

    def __init__(
        self,
        name: str,
        *,
        attach_timeout_sec: float = 5.0,
        retry_interval_sec: float = 0.05,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.name = normalize_shm_name(name)
        self.attach_timeout_sec = float(attach_timeout_sec)
        self.retry_interval_sec = float(retry_interval_sec)
        self.stats = CaptureStats()
        self._shm: Optional[shared_memory.SharedMemory] = None
        self._last_seq = 0
        self._lock = threading.RLock()
        self._external_cancel = cancel_event

    # -- lifecycle ---------------------------------------------------------
    def attach(self, timeout: Optional[float] = None) -> bool:
        """Attach to the producer segment; retry until timeout (never create)."""
        deadline = time.monotonic() + (self.attach_timeout_sec if timeout is None else timeout)
        with self._lock:
            while True:
                if self._shm is not None:
                    return True
                if self._cancelled():
                    return False
                try:
                    # create=False: we are a guest, the producer owns the segment
                    self._shm = shared_memory.SharedMemory(name=self.name, create=False)
                    return True
                except FileNotFoundError:
                    if time.monotonic() >= deadline:
                        return False
                    time.sleep(self.retry_interval_sec)
                except OSError:
                    if time.monotonic() >= deadline:
                        return False
                    time.sleep(self.retry_interval_sec)

    def close(self) -> None:
        """Close the local handle only — the segment stays alive for the producer."""
        with self._lock:
            shm, self._shm = self._shm, None
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass

    def __enter__(self) -> "ShmFrameClient":
        self.attach()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @property
    def attached(self) -> bool:
        return self._shm is not None

    @property
    def buffer_size(self) -> int:
        shm = self._shm
        return 0 if shm is None else shm.size

    def _cancelled(self) -> bool:
        return self._external_cancel is not None and self._external_cancel.is_set()

    # -- reading -----------------------------------------------------------
    def read_raw(self, cancel_event: Optional[threading.Event] = None) -> Optional[RawFrame]:
        """Read one *new* intact frame, or ``None`` (duplicate / tear / invalid)."""
        cancel = cancel_event or self._external_cancel
        if cancel is not None and cancel.is_set():
            return None
        with self._lock:
            shm = self._shm
            if shm is None:
                return None
            try:
                return self._read_locked(shm)
            except (BufferError, ValueError):
                self.stats.read_errors += 1
                return None
            except Exception:
                self.stats.read_errors += 1
                return None

    def _read_locked(self, shm: shared_memory.SharedMemory) -> Optional[RawFrame]:
        buf = shm.buf
        if len(buf) < HEADER_SIZE:
            self.stats.invalid += 1
            return None
        raw1 = bytes(buf[:HEADER_SIZE])
        header = unpack_header(raw1)
        if header.magic != HEADER_MAGIC or header.version != HEADER_VERSION:
            self.stats.invalid += 1
            return None
        if not header.geometry_valid:
            self.stats.invalid += 1
            return None
        if len(buf) < HEADER_SIZE + SLOT_COUNT * header.slot_size:
            self.stats.invalid += 1
            return None

        # Producer restart: a lower sequence means it re-opened the segment.
        if header.seq < self._last_seq:
            self._last_seq = 0
            self.stats.restarts += 1
        if header.seq == self._last_seq:
            self.stats.duplicates += 1
            return None

        offset = HEADER_SIZE + header.active_slot * header.slot_size
        payload = bytes(buf[offset : offset + header.data_len])

        raw2 = bytes(buf[:HEADER_SIZE])
        if raw2[:STABLE_PREFIX_SIZE] != raw1[:STABLE_PREFIX_SIZE]:
            header2 = unpack_header(raw2)
            case_b = (
                header2.seq == header.seq + 1
                and header2.active_slot == 1 - header.active_slot
                and header2.width == header.width
                and header2.height == header.height
                and header2.fmt_code == header.fmt_code
                and header2.data_len == header.data_len
            )
            if not case_b:
                self.stats.tears += 1
                return None
            # Geometry identical: the copied payload is still a valid frame.
            header = header2

        self._last_seq = header.seq
        self.stats.frames += 1
        return RawFrame(header=header, payload=payload, received_at=time.monotonic())


def decode_payload(payload: bytes, header: FrameHeader) -> Optional[np.ndarray]:
    """Convert a slot payload into a BGR ``uint8`` array (owning its memory)."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required to decode KVM frames")
    fmt = header.fmt
    h, w = header.height, header.width
    if fmt is FmtCode.BGR:
        return np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 3).copy()
    if fmt is FmtCode.YUY2:
        yuy2 = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 2)
        return cv2.cvtColor(yuy2, cv2.COLOR_YUV2BGR_YUY2)
    if fmt is FmtCode.NV12:
        nv12 = np.frombuffer(payload, dtype=np.uint8).reshape(h * 3 // 2, w)
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    return None


class KvmFrameGrabber:
    """60 Hz BGR frame source with pause/resume and stall accounting.

    ``set_paused(True)`` stops polling/decoding/resizing the segment immediately
    (used by the high-priority minigame override) while keeping the shared memory
    handle open. While paused ``stalled`` reports ``False`` and ``capture_fps`` 0.
    """

    def __init__(
        self,
        name: str,
        *,
        target_fps: float = 60.0,
        attach_timeout_sec: float = 5.0,
        stall_timeout_sec: float = 0.75,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        if cv2 is not None:
            cv2.setNumThreads(1)
        self._client = ShmFrameClient(
            name,
            attach_timeout_sec=attach_timeout_sec,
            cancel_event=cancel_event,
        )
        self.target_fps = float(target_fps)
        self.stall_timeout_sec = float(stall_timeout_sec)
        self._paused = threading.Event()
        self._frame_times: list[float] = []
        self._capture_fps = 0.0
        self._last_frame_at = 0.0
        self._last_frame: Optional[np.ndarray] = None
        self._size = (0, 0)

    # -- lifecycle ---------------------------------------------------------
    def start(self, timeout: Optional[float] = None) -> bool:
        return self._client.attach(timeout)

    def close(self) -> None:
        self._client.close()

    @property
    def attached(self) -> bool:
        return self._client.attached

    @property
    def stats(self) -> CaptureStats:
        return self._client.stats

    # -- pause / resume ----------------------------------------------------
    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
            self._capture_fps = 0.0
            self._frame_times.clear()
        else:
            self._paused.clear()
            self._last_frame_at = time.monotonic()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # -- observation -------------------------------------------------------
    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def stalled(self) -> bool:
        if self._paused.is_set() or self._last_frame_at <= 0.0:
            return False
        return (time.monotonic() - self._last_frame_at) > self.stall_timeout_sec

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def last_frame(self) -> Optional[np.ndarray]:
        return self._last_frame

    def read(self) -> Optional[np.ndarray]:
        """Return the newest BGR frame, or ``None`` when paused / no new frame."""
        if self._paused.is_set():
            return None
        frame = self.read_raw()
        if frame is None:
            return None
        decoded = decode_payload(frame.payload, frame.header)
        if decoded is None:
            return None
        self._size = (decoded.shape[1], decoded.shape[0])
        self._last_frame = decoded
        self._last_frame_at = time.monotonic()
        self._note_frame_time(self._last_frame_at)
        return decoded

    def read_raw(self) -> Optional[RawFrame]:
        if self._paused.is_set():
            return None
        return self._client.read_raw()

    def _note_frame_time(self, now: float) -> None:
        times = self._frame_times
        times.append(now)
        horizon = now - 1.0
        while times and times[0] < horizon:
            times.pop(0)
        if len(times) >= 2:
            span = max(times[-1] - times[0], 1e-6)
            self._capture_fps = (len(times) - 1) / span

    def wait_interval(self) -> float:
        """Sleep helper for a 60 Hz loop (returns the configured interval)."""
        interval = 1.0 / max(self.target_fps, 1.0)
        time.sleep(interval)
        return interval


def header_bytes(
    *,
    slot_size: int,
    active_slot: int,
    width: int,
    height: int,
    fmt_code: int,
    data_len: int,
    seq: int,
    timestamp_ns: int = 0,
    writer_pid: int = 0,
    version: int = HEADER_VERSION,
    magic: bytes = HEADER_MAGIC,
) -> bytes:
    """Pack a header (used by the synthetic producer in tests/demo only)."""
    return HEADER_STRUCT.pack(
        magic,
        version,
        slot_size,
        active_slot,
        width,
        height,
        fmt_code,
        data_len,
        seq,
        timestamp_ns,
        writer_pid,
    )


def half_up(value: float) -> int:
    """Shared half-up rounding (kept here so no caller falls back to round())."""
    return int(math.floor(value + 0.5))
