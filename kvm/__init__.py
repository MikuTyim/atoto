"""KVM transport layer: read-only shared-memory capture and loopback TCP HID.

Safety invariants enforced in this package (see SKILL.md Step 1):
  * the frame segment is always attached with ``SharedMemory(create=False)``;
    clients never create, write or unlink it;
  * no local Win32 / OS synthetic input API is used anywhere;
  * all bot input leaves the process as NDJSON over a loopback TCP socket.
"""

from .shm_capture import (  # noqa: F401
    HEADER_SIZE,
    HEADER_STRUCT,
    FmtCode,
    FrameHeader,
    KvmFrameGrabber,
    RawFrame,
    ShmFrameClient,
    expected_data_len,
    unpack_header,
)
from .hid_client import HidClient  # noqa: F401
from .character_actions import CharacterActions  # noqa: F401
from .override_server import OverrideServer, map_axis_to_hid  # noqa: F401

__all__ = [
    "HEADER_SIZE",
    "HEADER_STRUCT",
    "FmtCode",
    "FrameHeader",
    "KvmFrameGrabber",
    "RawFrame",
    "ShmFrameClient",
    "expected_data_len",
    "unpack_header",
    "HidClient",
    "CharacterActions",
    "OverrideServer",
    "map_axis_to_hid",
]
