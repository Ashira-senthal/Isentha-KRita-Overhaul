#!/usr/bin/env python3
"""S2/S4 spike: drive the helper over the Unix socket and measure latency.

Starts nothing itself: point it at a running helper socket.

    .venv-helper/bin/python tools/spikes/s2_socket_frame.py /run/user/1000/poseify.sock

Prints handshake info, renders a rest frame and a posed frame to
build/spikes/, and reports round-trip latency for N preview renders.
"""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from helper.protocol import PROTOCOL_VERSION, pack, unpack  # noqa: E402

OUT = ROOT / "build" / "spikes"


class Client:
    def __init__(self, path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.sock.settimeout(30)

    def call(self, header: dict, payload: bytes = b""):
        self.sock.sendall(pack(header, payload))
        return unpack(self.sock)

    def close(self):
        self.sock.close()


def main(socket_path: str):
    OUT.mkdir(parents=True, exist_ok=True)
    c = Client(socket_path)
    t0 = time.perf_counter()
    hdr, _ = c.call({
        "type": "hello",
        "protocol": PROTOCOL_VERSION,
        "client_version": "spike",
        "platform": "spike",
        "pid": 0,
    })
    print(f"handshake {1000 * (time.perf_counter() - t0):.1f} ms, type={hdr.get('type')}")
    if hdr.get("type") != "ok":
        print("HANDSHAKE FAILED:", hdr)
        return 1
    print("renderer:", hdr["renderer"])
    print("joints:", len(hdr["joints"]), "software:", hdr["software_rendering"])

    gen = 0
    gen += 1
    t0 = time.perf_counter()
    hdr, blob = c.call({"type": "render_preview", "gen": gen})
    dt = (time.perf_counter() - t0) * 1000
    print(f"rest render: {dt:.1f} ms socket round trip, header={ {k: hdr[k] for k in ('width','height','format','render_ms') if k in hdr} }")
    img = np.frombuffer(blob, dtype=np.uint8).reshape(hdr["height"], hdr["width"], 4)
    Image.fromarray(img, "RGBA").save(OUT / "s2_rest.png")
    print(f"saved {OUT/'s2_rest.png'} coverage={(img[...,3]>0).mean():.3f}")

    hdr, _ = c.call({"type": "set_pose", "joints": {
        "upperarm_l": [0, 0, -55], "forearm_l": [0, 0, 90],
        "upperarm_r": [0, 0, 55], "forearm_r": [0, 0, -90],
        "thigh_l": [25, 0, 0], "calf_l": [-60, 0, 0],
        "thigh_r": [-15, 0, 0], "calf_r": [-15, 0, 0],
        "spine_02": [8, 0, 0], "head": [8, 10, 0],
    }})
    print("set_pose:", hdr.get("type"))
    hdr, _ = c.call({"type": "finger_preset", "name": "fist"})
    print("finger_preset:", hdr.get("type"))
    gen += 1
    hdr, blob = c.call({"type": "render_preview", "gen": gen})
    img = np.frombuffer(blob, dtype=np.uint8).reshape(hdr["height"], hdr["width"], 4)
    Image.fromarray(img, "RGBA").save(OUT / "s2_posed.png")
    print(f"saved {OUT/'s2_posed.png'}")

    # orbit/zoom work
    for cmd in ({"type": "orbit", "dyaw": 25, "dpitch": 5}, {"type": "zoom", "factor": 0.9},
                {"type": "set_light", "light": {"azimuth_deg": -60, "elevation_deg": 20, "intensity": 1.3}}):
        hdr, _ = c.call(cmd)
        print(cmd["type"], "->", hdr.get("type"), hdr.get("message", ""))

    # S4: latency of preview updates, one in flight at a time (what the docker does)
    times = []
    for i in range(30):
        gen += 1
        t0 = time.perf_counter()
        hdr, blob = c.call({"type": "render_preview", "gen": gen})
        times.append((time.perf_counter() - t0) * 1000)
        # simulate a drag between frames
        c.call({"type": "orbit", "dyaw": 2, "dpitch": 0})
    arr = np.array(times)
    print(f"S4 latency over 30 frames: min {arr.min():.1f} ms, median {np.median(arr):.1f} ms, "
          f"p95 {np.percentile(arr, 95):.1f} ms, max {arr.max():.1f} ms")
    print(f"   => {1000 / np.median(arr):.0f} fps sustained (512x512, 4x MSAA, GPU render + socket)")

    # stale-frame coalescing: two renders with the same gen, second must be skipped
    h1, _ = c.call({"type": "render_preview", "gen": gen})
    h2, _ = c.call({"type": "render_preview", "gen": gen})
    print(f"stale gen test: first={h1.get('type')} second_skipped={bool(h2.get('skipped'))}")

    # invalid input must return an error, not crash
    for bad in (
        {"type": "set_pose", "joints": {"nope": [0, 0, 0]}},
        {"type": "set_joint", "name": "head", "rotation": [float("nan"), 0, 0]},
        {"type": "render_preview", "gen": gen + 1, "width": 99999, "height": 99999},
        {"type": "set_camera", "camera": {"distance": 1e9}},
        {"type": "dance"},
    ):
        hdr, _ = c.call(bad)
        print(f"invalid {bad['type']:16s} -> {hdr.get('type')}: {str(hdr.get('message'))[:70]}")
        if hdr.get("type") == "ok":
            print("   !! expected an error")

    hdr, _ = c.call({"type": "shutdown"})
    print("shutdown ->", hdr.get("type"))
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/poseify_test.sock"))
