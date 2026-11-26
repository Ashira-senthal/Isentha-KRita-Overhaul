#!/usr/bin/env python3
"""Krita Overhaul 3D helper process.

Listens on a Unix domain socket, owns the GLB, the rig and the offscreen
renderer. Krita only sends commands and receives RGBA frames; none of the 3D
work happens inside Krita.

Run (the docker does this for you):
    .venv-helper/bin/python -m helper.server --socket /run/user/1000/poseify.sock

Exit conditions: ``shutdown`` command, no client for --idle-timeout seconds,
or SIGTERM. It never leaves orphan processes.
"""

from __future__ import annotations

# Must happen before moderngl/glcontext import: with DISPLAY set, libGLX aborts
# the whole process with an X error on this machine (verified).
import os

for _var in ("DISPLAY", "WAYLAND_DISPLAY"):
    os.environ.pop(_var, None)

import argparse
import math
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from helper.glb import GLBError, load_glb                # noqa: E402
from helper.protocol import (                            # noqa: E402
    PROTOCOL_VERSION, ProtocolError, error, frame_header, ok, pack, unpack,
)
from helper.rig import PoseError, Rig, load_json, save_pose  # noqa: E402
from helper.renderer import RenderError, Renderer        # noqa: E402
from helper.ik import CHAIN_DEFS, FINGERS, solve_ik      # noqa: E402

HELPER_VERSION = "1.0.0"
MAX_CLIENTS = 1


class _Log:
    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        if self.path:
            with self._lock:
                try:
                    with open(self.path, "a") as fh:
                        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
                except OSError:
                    pass


class Helper:
    def __init__(self, args, log):
        self.args = args
        self.log = log
        self.root = Path(args.root).resolve()
        self.settings = load_json(self.root / "config" / "settings.json")
        self.joint_map = load_json(self.root / self.settings.get("joint_map", "config/joint_map.json"))
        self.limits = load_json(self.root / self.settings.get("joint_limits", "config/joint_limits.json"))
        self.presets = load_json(
            self.root / self.settings.get("finger_presets", "config/finger_presets.json")
        ).get("presets", {})

        self.preview = self.settings.get("preview", {})
        self.final_cfg = self.settings.get("final", {})
        self.model_path = self.root / args.model if args.model else self.root / self.settings["model"]

        self.camera = dict(self.settings.get("camera", {}))
        self.light = dict(self.settings.get("light", {}))
        self.model_transform = dict(self.settings.get("model_transform", {}))
        self.proportion_bounds = self.settings.get("proportions", {})
        self.mode = "shaded"

        self.model = None
        self.rig = None
        self.renderer = None
        self._rendered_gen = -1
        self._render_times: list[float] = []

    # ------------------------------------------------------------------ setup
    def start_engine(self):
        if self.renderer is None:
            self.renderer = Renderer(
                int(self.preview.get("width", 512)),
                int(self.preview.get("height", 512)),
                int(self.preview.get("samples", 4)),
                log=self.log,
            )
        if self.model is None:
            t0 = time.perf_counter()
            self.model = load_glb(self.model_path)
            self.log(
                f"model loaded in {1000 * (time.perf_counter() - t0):.1f} ms: "
                f"{self.model.vertex_count} verts, {self.model.triangle_count} tris, "
                f"{self.model.joint_count} joints"
            )
            self.rig = Rig(self.model, self.joint_map, self.limits)
            self.renderer.set_model(self.model)
            self.log(f"rig ready: {len(self.rig.canonical)} posable joints")

    def info(self) -> dict:
        groups = self.joint_map.get("groups", {})
        limits = {
            name: {"min": lo.tolist(), "max": hi.tolist()}
            for name, (lo, hi) in (self.rig.limits.items() if self.rig else [])
        }
        return {
            "protocol": PROTOCOL_VERSION,
            "helper_version": HELPER_VERSION,
            "model": str(self.model_path),
            "vertices": self.model.vertex_count if self.model else 0,
            "triangles": self.model.triangle_count if self.model else 0,
            "joints": list(self.rig.canonical) if self.rig else [],
            "groups": groups,
            "limits": limits,
            "presets": sorted(self.presets),
            "renderer": self.renderer.gl_info if self.renderer else {},
            "software_rendering": self.renderer.software if self.renderer else False,
            "preview": self.preview,
            "final": self.final_cfg,
            "proportion_bounds": self.proportion_bounds,
            "ik_chains": sorted(CHAIN_DEFS),
            "ik_anchors": self._ik_anchors(),
        }

    def _ik_anchors(self) -> dict:
        if self.rig is None:
            return {}
        positions = self.rig.joint_world_positions()
        out = {}
        for chain, (root, mid, tip) in CHAIN_DEFS.items():
            if all(name in positions for name in (root, mid, tip)):
                out[chain] = {"tip": [float(v) for v in positions[tip]],
                              "mid": [float(v) for v in positions[mid]],
                              "root": [float(v) for v in positions[root]]}
        return out

    def state(self) -> dict:
        pose = self.rig.pose_dict()["joints"] if self.rig else {}
        return {
            "pose": pose,
            "camera": self.camera,
            "light": self.light,
            "model_transform": self.model_transform,
            "proportions": self.rig.proportions if self.rig else {},
            "mode": self.mode,
        }

    # --------------------------------------------------------------- commands
    def handle(self, header: dict, payload: bytes) -> tuple[dict, bytes]:
        cmd = header.get("type")
        if not isinstance(cmd, str):
            raise ProtocolError("message has no 'type'")
        if cmd == "hello":
            result = self.cmd_hello(header)
        elif cmd == "ping":
            result = {"type": "pong", "t": time.time()}
        elif cmd == "shutdown":
            self.log("shutdown requested")
            result = ok(message="shutting down")
        else:
            # everything below needs a loaded engine
            self.start_engine()
            handler = getattr(self, f"cmd_{cmd}", None)
            if handler is None:
                raise ProtocolError(f"unknown command {cmd!r}")
            result = handler(header, payload)
        # handlers may return a bare header or a (header, payload) pair
        if isinstance(result, tuple):
            return result
        return result, b""

    def cmd_hello(self, header):
        client_protocol = header.get("protocol")
        if client_protocol != PROTOCOL_VERSION:
            raise ProtocolError(
                f"protocol mismatch: helper speaks v{PROTOCOL_VERSION}, docker sent "
                f"v{client_protocol!r}. Reinstall the plugin and helper from the same checkout."
            )
        self.start_engine()
        self.log(
            f"client connected: docker {header.get('client_version', '?')} "
            f"pid {header.get('pid', '?')} on {header.get('platform', '?')}"
        )
        return ok(**self.info(), **self.state())

    def cmd_load_model(self, header, payload):
        path = header.get("path")
        if path:
            candidate = (self.root / path).resolve()
            if not str(candidate).startswith(str(self.root)):
                raise PoseError("model path must stay inside the project folder")
            self.model_path = candidate
        self.model = None
        self.rig = None
        self.start_engine()
        return ok(**self.info(), **self.state())

    def cmd_set_pose(self, header, payload):
        self.rig.set_pose(header.get("joints", {}))
        return ok(pose=self.rig.pose_dict()["joints"])

    def cmd_set_joint(self, header, payload):
        name = header.get("name")
        if not isinstance(name, str) or not name:
            raise PoseError("set_joint needs a 'name'")
        if "rotation" in header:
            self.rig.set_rotation(name, header["rotation"])
        if "translation" in header:
            self.rig.set_translation(name, header["translation"])
        return ok(
            name=name,
            rotation=self.rig.rotations[name].tolist(),
            translation=self.rig.translations[name].tolist(),
        )

    def _merged_validated(self, current: dict, update, name: str, validator):
        """Apply an update only if the merged result validates; otherwise reject it.

        Without this, a wild value (distance 1e9) would be accepted here and only
        surface as an error on the next render, which is confusing in the UI.
        """
        if not isinstance(update, dict):
            raise PoseError(f"{name} needs a '{name}' object")
        candidate = dict(current)
        candidate.update(update)
        validator(candidate)  # raises RenderError with a readable message
        return candidate

    def cmd_set_camera(self, header, payload):
        self.camera = self._merged_validated(
            self.camera, header.get("camera"), "camera", self.renderer._validate_camera
        )
        return ok(camera=self.camera)

    def cmd_set_light(self, header, payload):
        self.light = self._merged_validated(
            self.light, header.get("light"), "light", self.renderer._validate_light
        )
        return ok(light=self.light)

    def cmd_set_proportions(self, header, payload):
        update = header.get("proportions")
        if not isinstance(update, dict):
            raise PoseError("set_proportions needs a 'proportions' object")
        self.rig.set_proportions(update, self.proportion_bounds)
        return ok(proportions=self.rig.proportions)

    def cmd_set_model(self, header, payload):
        self.model_transform = self._merged_validated(
            self.model_transform,
            header.get("model_transform"),
            "model_transform",
            self.renderer._validate_model_transform,
        )
        return ok(model_transform=self.model_transform)

    def cmd_orbit(self, header, payload):
        self.camera["yaw_deg"] = float(self.camera.get("yaw_deg", 0.0)) + float(header.get("dyaw", 0.0))
        pitch = float(self.camera.get("pitch_deg", 0.0)) + float(header.get("dpitch", 0.0))
        self.camera["pitch_deg"] = max(-88.5, min(88.5, pitch))
        return ok(camera=self.camera)

    def cmd_pan(self, header, payload):
        dx = float(header.get("dx", 0.0))
        dy = float(header.get("dy", 0.0))
        for name, value in (("dx", dx), ("dy", dy)):
            if not math.isfinite(value) or abs(value) > 10000:
                raise PoseError(f"pan {name} must be a sane finite number")
        yaw = math.radians(float(self.camera.get("yaw_deg", 0.0)))
        pitch = math.radians(float(self.camera.get("pitch_deg", 0.0)))
        dist = float(self.camera.get("distance", 3.5))
        # camera basis: dir points from target to eye
        dirv = np.array([
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
            math.cos(pitch) * math.cos(yaw),
        ])
        forward = -dirv
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        nr = np.linalg.norm(right)
        right = right / nr if nr > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, forward)
        scale = dist * 0.0015
        target = np.asarray(self.camera.get("target", [0.0, 0.9, 0.0]), dtype=float)
        target = target + right * (-dx * scale) + up * (dy * scale)
        if np.max(np.abs(target)) > 20.0:
            raise PoseError("pan would move the camera target too far away")
        self.camera["target"] = target.tolist()
        return ok(camera=self.camera)

    def cmd_zoom(self, header, payload):
        factor = float(header.get("factor", 1.0))
        if not math.isfinite(factor) or factor <= 0:
            raise PoseError("zoom factor must be a positive number")
        dist = float(self.camera.get("distance", 3.5)) * factor
        self.camera["distance"] = max(0.3, min(30.0, dist))
        return ok(camera=self.camera)

    def cmd_finger_preset(self, header, payload):
        name = header.get("name")
        preset = self.presets.get(name)
        if preset is None:
            raise PoseError(
                f"unknown finger preset {name!r}; available: {', '.join(sorted(self.presets))}"
            )
        touched = self.rig.apply_preset(preset)
        return ok(name=name, joints={j: self.rig.pose_dict()["joints"][j] for j in touched})

    def cmd_mirror(self, header, payload):
        self.rig.mirror(header.get("from_side"))
        return ok(pose=self.rig.pose_dict()["joints"])

    def cmd_reset(self, header, payload):
        self.rig.reset()
        return ok(pose=self.rig.pose_dict()["joints"])

    # --------------------------------------------------------------------- IK
    def _ik_payload(self, result: dict) -> dict:
        if self.renderer is not None:
            points = [result["wrist"]] + ([result["mid"]] if "mid" in result else [])
            ndc = self.renderer.project_points(points, self.camera)
            result["wrist_ndc"] = list(ndc[0]) if ndc and ndc[0] else None
            result["mid_ndc"] = list(ndc[1]) if len(ndc) > 1 and ndc[1] else None
        return result

    def cmd_set_ik(self, header, payload):
        result = solve_ik(self.rig, header.get("chain"), header.get("target"), header.get("pole"))
        return ok(ik=self._ik_payload(result), joints=result["rotations"])

    def cmd_set_ik_screen(self, header, payload):
        chain = header.get("chain")
        if chain not in CHAIN_DEFS:
            raise PoseError(f"unknown IK chain {chain!r}")
        tip = CHAIN_DEFS[chain][2]
        anchor = self.rig.joint_world_positions()[tip]
        _cam, forward = self.renderer.camera_forward(self.camera)
        # depth slides the drag plane towards/away from the camera, so a drag can
        # move the limb in Z without orbiting first
        depth = 0.0
        if header.get("depth"):
            try:
                depth = float(header["depth"])
            except (TypeError, ValueError) as exc:
                raise PoseError("depth must be a number") from exc
            if not np.isfinite(depth) or abs(depth) > 2.0:
                raise PoseError("depth must be within +/-2 metres")
            anchor = anchor + forward * depth
        try:
            u = float(header.get("u", 0.0))
            v = float(header.get("v", 0.0))
        except (TypeError, ValueError) as exc:
            raise PoseError("screen position must be numbers") from exc
        if not np.isfinite(u) or not np.isfinite(v):
            raise PoseError("screen position must be finite")
        origin, direction = self.renderer.screen_ray(u, v, self.camera)
        denominator = float(np.dot(direction, forward))
        if abs(denominator) < 1e-6:
            raise PoseError("could not project the drag into the scene")
        along = float(np.dot(anchor - origin, forward) / denominator)
        if along <= 0:
            raise PoseError("drag target is behind the camera")
        target = origin + direction * along
        result = solve_ik(self.rig, chain, target, header.get("pole"))
        result["screen"] = [u, v]
        result["depth"] = depth
        return ok(ik=self._ik_payload(result), joints=result["rotations"])

    # How close the cursor must be (NDC) to grab a joint. Fingers are tiny, so
    # they get a smaller radius or they would steal every click near the palm.
    PICK_RADIUS = {"tip": 0.10, "mid": 0.075, "finger": 0.045}

    def _pick_radius(self, chain: str, joint: str) -> float:
        kind = "finger" if chain.split("_")[0] in FINGERS else joint
        return self.PICK_RADIUS.get(kind, 0.08)

    def cmd_pick_ik(self, header, payload):
        try:
            u = float(header.get("u", 0.0))
            v = float(header.get("v", 0.0))
        except (TypeError, ValueError) as exc:
            raise PoseError("screen position must be numbers") from exc
        if not (np.isfinite(u) and np.isfinite(v)):
            raise PoseError("screen position must be finite")
        positions = self.rig.joint_world_positions()
        entries = [(chain, joint, CHAIN_DEFS[chain][index])
                   for chain in CHAIN_DEFS
                   for joint, index in (("tip", 2), ("mid", 1))
                   if CHAIN_DEFS[chain][index] in positions]
        projected = self.renderer.project_points(
            [positions[name] for _chain, _joint, name in entries], self.camera)
        best = None  # (score, chain, joint, distance); score = distance / radius
        for (chain, joint, _name), ndc in zip(entries, projected):
            if ndc is None or not (-1.3 <= ndc[0] <= 1.3 and -1.3 <= ndc[1] <= 1.3):
                continue
            distance = math.hypot(ndc[0] - u, ndc[1] - v)
            radius = self._pick_radius(chain, joint)
            if distance > radius:
                continue
            score = distance / radius
            if best is None or score < best[0]:
                best = (score, chain, joint, distance)
        if best is None:
            return ok(ik_pick={"chain": None, "joint": None, "distance": None})
        return ok(ik_pick={"chain": best[1], "joint": best[2],
                           "distance": round(best[3], 4)})

    def cmd_set_ik_pole(self, header, payload):
        """Drag the middle joint (elbow/knee/knuckle) to steer the bend direction.

        The tip stays where it is; the pole is the point under the cursor, and the
        solver twists the upper bone about the root->tip axis to point the bend at it.
        """
        chain = header.get("chain")
        if chain not in CHAIN_DEFS:
            raise PoseError(f"unknown IK chain {chain!r}")
        root_name, mid_name, tip_name = CHAIN_DEFS[chain]
        positions = self.rig.joint_world_positions()
        if not all(name in positions for name in (root_name, mid_name, tip_name)):
            raise PoseError(f"IK chain {chain!r} needs joints this rig does not have")
        _cam, forward = self.renderer.camera_forward(self.camera)
        try:
            u = float(header.get("u", 0.0))
            v = float(header.get("v", 0.0))
        except (TypeError, ValueError) as exc:
            raise PoseError("screen position must be numbers") from exc
        if not np.isfinite(u) or not np.isfinite(v):
            raise PoseError("screen position must be finite")
        origin, direction = self.renderer.screen_ray(u, v, self.camera)
        denominator = float(np.dot(direction, forward))
        if abs(denominator) < 1e-6:
            raise PoseError("could not project the drag into the scene")
        along = float(np.dot(positions[mid_name] - origin, forward) / denominator)
        if along <= 0:
            raise PoseError("drag target is behind the camera")
        pole = origin + direction * along
        result = solve_ik(self.rig, chain, positions[tip_name], pole)
        result["pole"] = [float(v) for v in pole]
        result["screen"] = [u, v]
        return ok(ik=self._ik_payload(result), joints=result["rotations"])

    def cmd_save_pose(self, header, payload):
        path = header.get("path")
        if not isinstance(path, str) or not path:
            raise PoseError("save_pose needs a 'path'")
        target = Path(path).expanduser()
        if target.suffix.lower() != ".json":
            raise PoseError("pose files must end in .json")
        target.parent.mkdir(parents=True, exist_ok=True)
        save_pose(self.rig, target)
        self.log(f"pose saved to {target}")
        return ok(path=str(target))

    def cmd_load_pose(self, header, payload):
        path = header.get("path")
        if not isinstance(path, str) or not path:
            raise PoseError("load_pose needs a 'path'")
        data = load_json(Path(path).expanduser())
        self.rig.load_pose_dict(data)
        self.log(f"pose loaded from {path}")
        return ok(pose=self.rig.pose_dict()["joints"])

    def cmd_render_preview(self, header, payload):
        gen = header.get("gen")
        if isinstance(gen, int) and gen <= self._rendered_gen:
            return ok(skipped=True, gen=gen)
        return self._render(header, preview=True)

    def cmd_render_final(self, header, payload):
        return self._render(header, preview=False)

    def _render(self, header, preview: bool):
        cfg = self.preview if preview else self.final_cfg
        width = int(header.get("width") or cfg.get("width", 512))
        height = int(header.get("height") or cfg.get("height", 512))
        samples = header.get("samples")
        samples = int(samples) if samples is not None else int(cfg.get("samples", 4))
        max_side = int(self.final_cfg.get("max_side", 4096))
        if max(width, height) > max_side:
            raise RenderError(f"resolution {width}x{height} exceeds the {max_side} px limit")
        mode = header.get("mode", self.mode)
        if mode not in ("shaded", "silhouette", "depth", "normal"):
            raise RenderError(f"unknown render mode {mode!r}")
        premultiplied = bool(header.get("premultiplied", self.settings.get("alpha", {}).get("premultiplied", False)))

        self.renderer.resize(width, height, samples)
        t0 = time.perf_counter()
        img = self.renderer.render(
            self.rig.skin_matrices(),
            self.camera,
            self.light,
            self.model_transform,
            mode=mode,
            premultiplied=premultiplied,
        )
        ms = (time.perf_counter() - t0) * 1000
        self._render_times = (self._render_times + [ms])[-60:]
        gen = header.get("gen")
        if isinstance(gen, int):
            self._rendered_gen = gen
        payload = img.tobytes()
        hdr = frame_header(
            width,
            height,
            "RGBA8",
            len(payload),
            preview=preview,
            mode=mode,
            premultiplied=premultiplied,
            gen=gen,
            render_ms=round(ms, 2),
        )
        return hdr, payload


def serve(args):
    log = _Log(Path(args.log) if args.log else None)
    log(f"helper {HELPER_VERSION} starting (protocol {PROTOCOL_VERSION})")
    log(f"python {sys.version.split()[0]} on {sys.platform}")
    helper = Helper(args, log)

    sock_path = Path(args.socket)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        try:
            sock_path.unlink()
        except OSError as exc:
            raise SystemExit(f"cannot remove stale socket {sock_path}: {exc}")

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    server.listen(MAX_CLIENTS)
    server.settimeout(1.0)
    log(f"listening on {sock_path}")

    stop = threading.Event()

    def on_signal(signum, _frame):
        log(f"received signal {signum}, shutting down")
        stop.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    last_client = time.time()
    idle = float(args.idle_timeout)
    conn = None
    try:
        while not stop.is_set():
            if conn is None:
                try:
                    conn, _ = server.accept()
                    conn.settimeout(None)
                    last_client = time.time()
                except socket.timeout:
                    if idle > 0 and time.time() - last_client > idle:
                        log(f"idle for {idle:.0f}s, exiting")
                        break
                    continue
                except OSError:
                    break
            try:
                header, payload = unpack(conn)
            except EOFError:
                log("client disconnected")
                conn.close()
                conn = None
                last_client = time.time()
                continue
            except ProtocolError as exc:
                log(f"protocol error: {exc}")
                try:
                    conn.sendall(pack(error(str(exc), code="protocol")))
                except OSError:
                    pass
                conn.close()
                conn = None
                continue

            last_client = time.time()
            if header.get("type") == "shutdown":
                try:
                    conn.sendall(pack(ok(message="shutting down")))
                except OSError:
                    pass
                log("shutdown command received")
                break

            t0 = time.perf_counter()
            try:
                response, blob = helper.handle(header, payload)
            except (PoseError, RenderError, GLBError, ProtocolError) as exc:
                log(f"{header.get('type')}: {type(exc).__name__}: {exc}")
                response, blob = error(str(exc), code=type(exc).__name__), b""
            except Exception as exc:  # never let a bug kill the session silently
                log("UNEXPECTED:\n" + traceback.format_exc())
                response, blob = error(f"internal helper error: {exc}", code="internal"), b""
            try:
                conn.sendall(pack(response, blob))
            except OSError:
                log("send failed, dropping client")
                conn.close()
                conn = None
                continue
            if header.get("type") != "render_preview":
                log(f"{header.get('type')} -> {response.get('type')} "
                    f"{(time.perf_counter() - t0) * 1000:.1f} ms")
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        server.close()
        sock_path.unlink(missing_ok=True)
        if helper.renderer is not None:
            helper.renderer.close()
        log("helper stopped")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Krita Overhaul 3D helper (socket server)")
    ap.add_argument("--socket", required=True, help="Unix socket path")
    ap.add_argument("--root", default=str(ROOT), help="project root (holds config/ and assets/)")
    ap.add_argument("--model", default=None, help="override model path relative to root")
    ap.add_argument("--log", default=None, help="log file path")
    ap.add_argument("--idle-timeout", type=float, default=900.0,
                    help="exit after this many seconds without a client (0 = never)")
    args = ap.parse_args(argv)
    return serve(args)


if __name__ == "__main__":
    sys.exit(main())
