"""Wire protocol shared by the helper process.

Framing
-------
Every message (both directions) is:

    u32 big-endian  header_len
    u8[header_len]  header JSON (utf-8)
    u8[payload_len] optional binary payload, payload_len is in the header

Frames are sent as a header with ``type="frame"`` plus a raw pixel payload
(RGBA8 or BGRA8, straight or premultiplied alpha as declared).  Raw bytes are
used instead of PNG so the docker can hand them straight to a QImage.

The docker deliberately re-implements the 20-line framing locally
(``krita_plugin/mannequin3d/client.py``) so that Krita's interpreter never has
to import this package (which pulls in numpy).
"""

from __future__ import annotations

import json
import struct
from typing import Any

PROTOCOL_VERSION = 1
MAX_HEADER = 1 << 20  # 1 MiB of JSON is plenty; refuse anything larger
MAX_PAYLOAD = 512 * 1024 * 1024  # 512 MiB, guards against corrupt lengths

CMD = {
    "hello",
    "ping",
    "load_model",
    "set_pose",
    "set_joint",
    "set_camera",
    "set_light",
    "set_model",
    "orbit",
    "pan",
    "zoom",
    "finger_preset",
    "mirror",
    "reset",
    "render_preview",
    "render_final",
    "save_pose",
    "load_pose",
    "set_ik",
    "set_ik_screen",
    "set_ik_pole",
    "pick_ik",
    "shutdown",
}

TYPES_OK = "ok"
TYPES_ERROR = "error"
TYPES_FRAME = "frame"
TYPES_STATUS = "status"
TYPES_PONG = "pong"

FORMATS = {"RGBA8", "BGRA8"}


class ProtocolError(Exception):
    """Raised for malformed or unsupported messages (never leaks a crash)."""


def pack(header: dict, payload: bytes = b"") -> bytes:
    """Serialise one message."""
    if payload:
        header = dict(header)
        header["payload_len"] = len(payload)
    else:
        header = {k: v for k, v in header.items() if k != "payload_len"}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_HEADER:
        raise ProtocolError("header too large")
    return struct.pack(">I", len(raw)) + raw + payload


def read_exact(fh, n: int) -> bytes:
    """Read exactly n bytes from a socket/file object or raise EOFError."""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = fh.recv(remaining) if hasattr(fh, "recv") else fh.read(remaining)
        if not chunk:
            raise EOFError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def unpack(fh) -> tuple[dict, bytes]:
    """Read one message. Returns (header, payload). Raises ProtocolError/EOFError."""
    len_bytes = read_exact(fh, 4)
    (header_len,) = struct.unpack(">I", len_bytes)
    if header_len == 0 or header_len > MAX_HEADER:
        raise ProtocolError(f"bad header length {header_len}")
    try:
        header = json.loads(read_exact(fh, header_len).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header must be a JSON object")
    payload_len = header.get("payload_len", 0)
    if not isinstance(payload_len, int) or payload_len < 0 or payload_len > MAX_PAYLOAD:
        raise ProtocolError(f"bad payload_len {payload_len!r}")
    payload = read_exact(fh, payload_len) if payload_len else b""
    return header, payload


def ok(**fields: Any) -> dict:
    return {"type": TYPES_OK, **fields}


def error(message: str, code: str = "error", **fields: Any) -> dict:
    return {"type": TYPES_ERROR, "code": code, "message": message, **fields}


def frame_header(width: int, height: int, fmt: str, payload_len: int, **fields: Any) -> dict:
    if fmt not in FORMATS:
        raise ProtocolError(f"unsupported pixel format {fmt}")
    return {
        "type": TYPES_FRAME,
        "width": width,
        "height": height,
        "format": fmt,
        "payload_len": payload_len,
        **fields,
    }
