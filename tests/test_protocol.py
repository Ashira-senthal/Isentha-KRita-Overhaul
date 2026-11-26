import socket
import struct

import pytest

from helper.protocol import ProtocolError, error, frame_header, ok, pack, unpack


def roundtrip(header, payload=b""):
    a, b = socket.socketpair()
    try:
        a.sendall(pack(header, payload))
        return unpack(b)
    finally:
        a.close()
        b.close()


def test_roundtrip_no_payload():
    h, p = roundtrip({"type": "hello", "protocol": 1})
    assert h["type"] == "hello" and p == b""


def test_roundtrip_binary_payload():
    blob = bytes(range(256)) * 4
    h, p = roundtrip({"type": "frame", "width": 2, "height": 2}, blob)
    assert p == blob
    assert h["payload_len"] == len(blob)


def test_large_header_rejected():
    with pytest.raises(ProtocolError):
        pack({"type": "x", "junk": "a" * (1 << 21)})


def test_bad_header_length_rejected():
    a, b = socket.socketpair()
    try:
        a.sendall(struct.pack(">I", 0))
        with pytest.raises(ProtocolError):
            unpack(b)
    finally:
        a.close()
        b.close()


def test_non_json_header_rejected():
    a, b = socket.socketpair()
    try:
        raw = b"not json"
        a.sendall(struct.pack(">I", len(raw)) + raw)
        with pytest.raises(ProtocolError):
            unpack(b)
    finally:
        a.close()
        b.close()


def test_negative_payload_len_rejected():
    a, b = socket.socketpair()
    try:
        raw = b'{"type":"x","payload_len":-5}'
        a.sendall(struct.pack(">I", len(raw)) + raw)
        with pytest.raises(ProtocolError):
            unpack(b)
    finally:
        a.close()
        b.close()


def test_truncated_message_raises_eof():
    a, b = socket.socketpair()
    try:
        a.sendall(struct.pack(">I", 100) + b"{")
        a.close()
        with pytest.raises(EOFError):
            unpack(b)
    finally:
        b.close()


def test_frame_header_rejects_unknown_format():
    with pytest.raises(ProtocolError):
        frame_header(4, 4, "RGB565", 32)


def test_error_helper():
    e = error("boom", code="PoseError")
    assert e["type"] == "error" and e["message"] == "boom" and e["code"] == "PoseError"
    assert ok(a=1)["type"] == "ok"
