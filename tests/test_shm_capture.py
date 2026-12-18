"""Synthetic-SHM tests for the read-only capture client (no game required)."""

from __future__ import annotations

import struct
import time
import unittest

import numpy as np

from kvm.shm_capture import (
    HEADER_STRUCT,
    FmtCode,
    KvmFrameGrabber,
    ShmFrameClient,
    expected_data_len,
    header_bytes,
    unpack_header,
)
from support import SyntheticShmWriter


class FakeBuf:
    """Buffer that answers the first header read with H1 and later reads with H2."""

    def __init__(self, size: int, h1: bytes, h2: bytes, payload_map: dict) -> None:
        self._size = size
        self._h1 = h1
        self._h2 = h2
        self._payloads = payload_map
        self._reads = 0

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, key):
        start, stop, _ = key.indices(self._size)
        if start == 0 and stop <= 64:
            self._reads += 1
            return self._h1 if self._reads == 1 else self._h2
        return self._payloads.get((start, stop), b"\x00" * (stop - start))


class FakeShm:
    def __init__(self, buf: FakeBuf) -> None:
        self.buf = buf


def make_header(seq: int, slot: int, *, width: int = 4, height: int = 4, data_len: int = 48, slot_size: int = 128) -> bytes:
    return header_bytes(
        slot_size=slot_size,
        active_slot=slot,
        width=width,
        height=height,
        fmt_code=int(FmtCode.BGR),
        data_len=data_len,
        seq=seq,
        timestamp_ns=time.time_ns(),
        writer_pid=99,
    )


class ShmCaptureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = SyntheticShmWriter(width=32, height=24)
        self.frame = np.zeros((24, 32, 3), np.uint8)
        self.frame[:, :, 1] = 128
        self.client = ShmFrameClient(self.writer.name, attach_timeout_sec=1.0)

    def tearDown(self) -> None:
        self.client.close()
        self.writer.close()

    # -- attach / read -----------------------------------------------------
    def test_attach_and_read_payload(self) -> None:
        self.assertTrue(self.client.attach())
        seq = self.writer.write(self.frame)
        raw = self.client.read_raw()
        self.assertIsNotNone(raw)
        assert raw is not None
        self.assertEqual(raw.header.seq, seq)
        self.assertEqual(raw.header.width, 32)
        self.assertEqual(len(raw.payload), expected_data_len(int(FmtCode.BGR), 32, 24))

    def test_duplicate_frame_is_not_returned_twice(self) -> None:
        self.assertTrue(self.client.attach())
        self.writer.write(self.frame, seq=7)
        self.assertIsNotNone(self.client.read_raw())
        self.assertIsNone(self.client.read_raw())
        self.assertGreaterEqual(self.client.stats.duplicates, 1)

    def test_producer_restart_resets_sequence(self) -> None:
        self.assertTrue(self.client.attach())
        self.writer.write(self.frame, seq=500)
        self.assertIsNotNone(self.client.read_raw())
        self.writer.write(self.frame, seq=1)
        self.assertIsNotNone(self.client.read_raw())
        self.assertEqual(self.client.stats.restarts, 1)

    def test_close_never_unlinks_the_segment(self) -> None:
        self.assertTrue(self.client.attach())
        self.writer.write(self.frame)
        self.client.read_raw()
        self.client.close()
        # The producer keeps ownership: writing after our close must still work.
        self.writer.write(self.frame)
        self.assertEqual(self.writer.shm.buf[0:4], b"LKVM")

    # -- anti-tear ---------------------------------------------------------
    def test_accepts_case_a_unchanged_header(self) -> None:
        header = make_header(seq=10, slot=0)
        payload = bytes(range(48))
        buf = FakeBuf(64 + 2 * 128, header, header, {(64, 112): payload})
        client = ShmFrameClient("/unused", attach_timeout_sec=0.1)
        raw = client._read_locked(FakeShm(buf))
        self.assertIsNotNone(raw)
        assert raw is not None
        self.assertEqual(raw.payload, payload)

    def test_accepts_case_b_next_slot_sequence(self) -> None:
        h1 = make_header(seq=10, slot=0)
        h2 = make_header(seq=11, slot=1)
        payload = bytes(range(48))
        buf = FakeBuf(64 + 2 * 128, h1, h2, {(64, 112): payload})
        client = ShmFrameClient("/unused", attach_timeout_sec=0.1)
        raw = client._read_locked(FakeShm(buf))
        self.assertIsNotNone(raw)
        assert raw is not None
        self.assertEqual(raw.header.seq, 11)

    def test_rejects_torn_header(self) -> None:
        h1 = make_header(seq=10, slot=0)
        h2 = make_header(seq=40, slot=0)
        buf = FakeBuf(64 + 2 * 128, h1, h2, {(64, 112): b"\x01" * 48})
        client = ShmFrameClient("/unused", attach_timeout_sec=0.1)
        self.assertIsNone(client._read_locked(FakeShm(buf)))
        self.assertEqual(client.stats.tears, 1)

    def test_rejects_mismatched_data_len(self) -> None:
        self.assertTrue(self.client.attach())
        self.writer.write_header_only(seq=1, slot=0, data_len=17)
        self.assertIsNone(self.client.read_raw())
        self.assertGreaterEqual(self.client.stats.invalid, 1)

    def test_rejects_bad_magic(self) -> None:
        self.assertTrue(self.client.attach())
        bad = HEADER_STRUCT.pack(b"NOPE", 1, 128, 0, 32, 24, 1, 32 * 24 * 3, 1, 0, 1)
        self.writer.shm.buf[:64] = bad
        self.assertIsNone(self.client.read_raw())
        self.assertGreaterEqual(self.client.stats.invalid, 1)

    # -- pause / resume ----------------------------------------------------
    def test_pause_stops_polling_without_closing(self) -> None:
        grabber = KvmFrameGrabber(self.writer.name, attach_timeout_sec=1.0)
        self.assertTrue(grabber.start())
        self.writer.write(self.frame)
        self.assertIsNotNone(grabber.read())
        grabber.set_paused(True)
        self.assertTrue(grabber.paused)
        self.assertIsNone(grabber.read())
        self.assertEqual(grabber.capture_fps, 0.0)
        self.assertFalse(grabber.stalled)
        self.assertTrue(grabber.attached)
        grabber.set_paused(False)
        self.writer.write(self.frame)
        self.assertIsNotNone(grabber.read())
        grabber.close()

    def test_header_roundtrip(self) -> None:
        header = unpack_header(make_header(seq=3, slot=1))
        self.assertEqual(header.magic, b"LKVM")
        self.assertEqual(header.version, 1)
        self.assertTrue(header.geometry_valid)


if __name__ == "__main__":
    unittest.main()
