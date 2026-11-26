"""Offscreen (EGL) renderer with GPU skinning.

Verified on this machine (docs/VERIFIED.md):
* moderngl 5.13 + EGL standalone context on Mesa/Intel HD 630, GL 4.6 core.
* The context is only creatable with ``DISPLAY``/``WAYLAND_DISPLAY`` unset;
  with ``DISPLAY`` set, libGLX aborts the process with an X error.
* ``Framebuffer.read()`` on a **multisampled** attachment returns garbage on
  this driver, so the render path always blits (``ctx.copy_framebuffer``) into
  a single-sampled resolve target before reading.

All heavy work happens here, in a separate process. Nothing in this module is
imported by Krita.
"""

from __future__ import annotations

import math

import moderngl
import numpy as np

from .glb import Model

MAX_SIDE = 4096
SUPPORTED_SAMPLES = (0, 2, 4, 8, 16)
MODES = ("shaded", "silhouette", "depth", "normal")

VERTEX = """
#version 330
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_bones[{max_bones}];

in vec3 in_position;
in vec3 in_normal;
in vec4 in_joints;
in vec4 in_weights;

out vec3 v_normal;
out vec3 v_world;

void main() {
    ivec4 j = ivec4(in_joints + 0.5);
    vec4 p = vec4(0.0);
    vec3 n = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        float w = in_weights[i];
        if (w == 0.0) continue;
        mat4 b = u_bones[j[i]];
        p += (b * vec4(in_position, 1.0)) * w;
        n += (mat3(b) * in_normal) * w;
    }
    vec4 world = u_model * p;
    v_world = world.xyz;
    v_normal = normalize(mat3(u_model) * n);
    gl_Position = u_proj * u_view * world;
}
"""

FRAGMENT = """
#version 330
uniform int u_mode;            // 0 shaded, 1 silhouette, 2 depth, 3 normal
uniform vec3 u_light_dir;      // direction TO the light, already normalised
uniform vec3 u_light_color;
uniform float u_intensity;
uniform float u_ambient;
uniform vec3 u_object_color;
uniform vec3 u_camera_pos;
uniform float u_near;
uniform float u_far;

in vec3 v_normal;
in vec3 v_world;
out vec4 f_color;

void main() {
    if (u_mode == 1) {
        f_color = vec4(u_object_color * 0.15, 1.0);
        return;
    }
    if (u_mode == 2) {
        float d = clamp((length(v_world - u_camera_pos) - u_near) / (u_far - u_near), 0.0, 1.0);
        f_color = vec4(vec3(1.0 - d), 1.0);
        return;
    }
    if (u_mode == 3) {
        f_color = vec4(normalize(v_normal) * 0.5 + 0.5, 1.0);
        return;
    }
    vec3 n = normalize(v_normal);
    float ndl = max(dot(n, normalize(u_light_dir)), 0.0);
    // tiny hemispheric fill so the dark side is not pure black, like a studio setup
    float fill = 0.5 + 0.5 * n.y;
    vec3 rgb = u_object_color * (
        u_ambient * (0.6 + 0.4 * fill)
        + ndl * u_intensity * u_light_color
    );
    f_color = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
"""


class RenderError(Exception):
    """Bad render input; the message is safe to show to the artist."""


def _check_finite(name: str, values, dim: int | None = None):
    arr = np.asarray(values, dtype=np.float64)
    if dim is not None and arr.shape != (dim,):
        raise RenderError(f"{name} must have {dim} numbers")
    if not np.all(np.isfinite(arr)):
        raise RenderError(f"{name} contains NaN or infinity")


def look_at(eye, target, up) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    nf = np.linalg.norm(f)
    if nf < 1e-9:
        raise RenderError("camera target coincides with the camera position")
    f = f / nf
    s = np.cross(f, up)
    ns = np.linalg.norm(s)
    if ns < 1e-9:
        # camera looking straight up/down: pick a stable up
        s = np.cross(f, np.array([0.0, 0.0, 1.0]))
        ns = np.linalg.norm(s)
        if ns < 1e-9:
            raise RenderError("camera orientation is degenerate")
    s = s / ns
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ eye, -u @ eye, f @ eye
    return m


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def rodrigues(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def euler_matrix_xyz(deg) -> np.ndarray:
    x, y, z = (math.radians(float(v)) for v in deg)
    rx, ry, rz = rodrigues((1, 0, 0), x), rodrigues((0, 1, 0), y), rodrigues((0, 0, 1), z)
    m = np.eye(4)
    m[:3, :3] = rz @ ry @ rx
    return m


class Renderer:
    def __init__(self, width: int = 512, height: int = 512, samples: int = 4, log=None):
        self.log = log or (lambda msg: None)
        self._ctx = None
        self._model: Model | None = None
        self._prog = None
        self._vao = None
        self._vbo = None
        self._ibo = None
        self.software = False
        self.gl_info = {}
        self.width = 0
        self.height = 0
        self.samples = 0
        self._make_context()
        self.resize(width, height, samples)

    # ------------------------------------------------------------- context
    def _make_context(self):
        last_error = None
        for require in (330, None):
            try:
                kwargs = {"backend": "egl"}
                if require:
                    kwargs["require"] = require
                ctx = moderngl.create_standalone_context(**kwargs)
                self._ctx = ctx
                info = ctx.info
                self.gl_info = {
                    "renderer": info.get("GL_RENDERER"),
                    "version": info.get("GL_VERSION"),
                    "vendor": info.get("GL_VENDOR"),
                    "max_samples": getattr(ctx, "max_samples", 0),
                }
                renderer = (info.get("GL_RENDERER") or "").lower()
                self.software = any(tag in renderer for tag in ("llvmpipe", "softpipe", "swrast"))
                self.log(
                    f"GL context: {self.gl_info['renderer']} | {self.gl_info['version']} | "
                    f"max_samples={self.gl_info['max_samples']}"
                    + (" (SOFTWARE: expect low frame rates)" if self.software else "")
                )
                return
            except Exception as exc:  # pragma: no cover - depends on drivers
                last_error = exc
        raise RenderError(
            "could not create an offscreen OpenGL context via EGL: "
            f"{last_error}. On Arch install mesa and make sure DISPLAY/WAYLAND_DISPLAY are "
            "not set for the helper process."
        )

    @property
    def ctx(self):
        if self._ctx is None:
            raise RenderError("renderer has been closed")
        return self._ctx

    # ---------------------------------------------------------------- setup
    def resize(self, width: int, height: int, samples: int | None = None):
        for name, value in (("width", width), ("height", height)):
            if not isinstance(value, (int, np.integer)):
                raise RenderError(f"{name} must be an integer")
            if not 16 <= int(value) <= MAX_SIDE:
                raise RenderError(f"{name} must be between 16 and {MAX_SIDE} (got {value})")
        if samples is None:
            samples = self.samples or 4
        if samples not in SUPPORTED_SAMPLES:
            raise RenderError(f"samples must be one of {SUPPORTED_SAMPLES}")
        if samples and self.gl_info.get("max_samples", 0) and samples > self.gl_info["max_samples"]:
            samples = self.gl_info["max_samples"]
        width, height, samples = int(width), int(height), int(samples)
        if (width, height, samples) == (self.width, self.height, self.samples):
            return
        ctx = self.ctx
        self._free_targets()
        self.width, self.height, self.samples = width, height, samples
        if samples:
            self._draw_tex = ctx.texture((width, height), 4, samples=samples)
            self._draw_depth = ctx.depth_texture((width, height), samples=samples)
            self._draw_fbo = ctx.framebuffer(
                color_attachments=[self._draw_tex], depth_attachment=self._draw_depth
            )
        else:
            self._draw_tex = ctx.texture((width, height), 4)
            self._draw_depth = ctx.depth_texture((width, height))
            self._draw_fbo = ctx.framebuffer(
                color_attachments=[self._draw_tex], depth_attachment=self._draw_depth
            )
        self._resolve_tex = ctx.texture((width, height), 4)
        self._resolve_fbo = ctx.framebuffer(color_attachments=[self._resolve_tex])
        self.log(f"render target {width}x{height}, {samples}x MSAA")

    def _free_targets(self):
        for name in ("_draw_tex", "_draw_depth", "_draw_fbo", "_resolve_tex", "_resolve_fbo"):
            obj = getattr(self, name, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                setattr(self, name, None)

    def set_model(self, model: Model):
        ctx = self.ctx
        if self._vao is not None:
            self._vao.release()
            self._vbo.release()
            self._ibo.release()
            self._prog = None
        self._model = model
        n = model.joint_count
        self._prog = ctx.program(
            vertex_shader=VERTEX.replace("{max_bones}", str(n)),
            fragment_shader=FRAGMENT,
        )
        # interleaved: pos3 normal3 joints4 weights4
        data = np.hstack([
            model.positions.astype("f4"),
            model.normals.astype("f4"),
            model.joints.astype("f4"),
            model.weights.astype("f4"),
        ]).astype("f4")
        self._vbo = ctx.buffer(data.tobytes())
        self._ibo = ctx.buffer(model.indices.astype("u4").tobytes())
        self._vao = ctx.vertex_array(
            self._prog,
            [(self._vbo, "3f 3f 4f 4f",
              "in_position", "in_normal", "in_joints", "in_weights")],
            index_buffer=self._ibo,
            index_element_size=4,
        )
        self.log(
            f"model uploaded: {model.vertex_count} verts, {model.triangle_count} tris, "
            f"{n} bones"
        )

    # --------------------------------------------------------------- render
    def render(
        self,
        skin_matrices: np.ndarray,
        camera: dict,
        light: dict,
        model_transform: dict | None = None,
        mode: str = "shaded",
        premultiplied: bool = False,
    ) -> np.ndarray:
        if self._model is None or self._vao is None:
            raise RenderError("no model loaded")
        if mode not in MODES:
            raise RenderError(f"unknown render mode {mode!r} (choose from {', '.join(MODES)})")

        cam = self._validate_camera(camera)
        lit = self._validate_light(light)
        mtx = self._validate_model_transform(model_transform)

        skin = np.asarray(skin_matrices, dtype=np.float64)
        if skin.shape != (self._model.joint_count, 4, 4):
            raise RenderError(
                f"skin_matrices has shape {skin.shape}, expected "
                f"({self._model.joint_count}, 4, 4)"
            )
        if not np.all(np.isfinite(skin)):
            raise RenderError("skin matrices contain NaN/inf")

        proj = perspective(cam["fov"], self.width / self.height, cam["near"], cam["far"])
        view = self._view_matrix(cam)
        model_mat = mtx @ self._model.mesh_world

        prog = self._prog
        prog["u_view"].write(view.T.astype("f4").tobytes())
        prog["u_proj"].write(proj.T.astype("f4").tobytes())
        prog["u_model"].write(model_mat.T.astype("f4").tobytes())
        bones = np.ascontiguousarray(skin.transpose(0, 2, 1).astype("f4"))
        prog["u_bones"].write(bones.tobytes())
        prog["u_mode"].value = MODES.index(mode)
        prog["u_light_dir"].value = tuple(float(v) for v in lit["direction"])
        prog["u_light_color"].value = tuple(float(v) for v in lit["color"])
        prog["u_intensity"].value = float(lit["intensity"])
        prog["u_ambient"].value = float(lit["ambient"])
        prog["u_object_color"].value = tuple(float(v) for v in lit["object_color"])
        prog["u_camera_pos"].value = tuple(float(v) for v in cam["eye"])
        prog["u_near"].value = cam["near"]
        prog["u_far"].value = cam["far"]

        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        # the mannequin material is double-sided, so no back-face culling
        ctx.disable(moderngl.CULL_FACE)
        self._draw_fbo.use()
        self._draw_fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._vao.render(moderngl.TRIANGLES)
        # required: reading a multisampled attachment directly gives garbage
        ctx.copy_framebuffer(self._resolve_fbo, self._draw_fbo)
        raw = self._resolve_fbo.read(components=4)
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1].copy()
        if premultiplied:
            a = img[..., 3:4].astype(np.float32) / 255.0
            img[..., :3] = np.clip(img[..., :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
        return img

    # ----------------------------------------------------------- projection
    def project_points(self, points, camera):
        """World points -> NDC (x right, y up, z depth) or None when behind."""
        cam = self._validate_camera(dict(camera))
        proj = perspective(cam["fov"], self.width / max(1, self.height), cam["near"], cam["far"])
        view_proj = proj @ self._view_matrix(cam)
        out = []
        for point in points:
            clip = view_proj @ np.array([float(point[0]), float(point[1]), float(point[2]), 1.0])
            if clip[3] <= 1e-6:
                out.append(None)
                continue
            ndc = clip[:3] / clip[3]
            out.append((float(ndc[0]), float(ndc[1]), float(ndc[2])))
        return out

    def screen_ray(self, u, v, camera):
        """NDC position -> (origin, unit direction) of the ray through it."""
        cam = self._validate_camera(dict(camera))
        proj = perspective(cam["fov"], self.width / max(1, self.height), cam["near"], cam["far"])
        inverse = np.linalg.inv(proj @ self._view_matrix(cam))

        def unproject(depth):
            p = inverse @ np.array([float(u), float(v), float(depth), 1.0])
            return p[:3] / p[3]

        near, far = unproject(-1.0), unproject(1.0)
        direction = far - near
        direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
        return np.asarray(cam["eye"], dtype=np.float64).copy(), direction

    def camera_forward(self, camera):
        """Validated camera (with eye filled in) and its unit forward vector."""
        cam = self._validate_camera(dict(camera))
        self._view_matrix(cam)  # fills cam["eye"]
        target = np.asarray(cam["target"], dtype=np.float64).copy()
        target[1] += cam["height"]
        forward = target - np.asarray(cam["eye"], dtype=np.float64)
        return cam, forward / max(float(np.linalg.norm(forward)), 1e-9)

    def _view_matrix(self, cam) -> np.ndarray:
        target = np.asarray(cam["target"], dtype=np.float64).copy()
        target[1] += cam["height"]
        yaw, pitch = math.radians(cam["yaw"]), math.radians(cam["pitch"])
        d = cam["distance"]
        offset = np.array([
            d * math.cos(pitch) * math.sin(yaw),
            d * math.sin(pitch),
            d * math.cos(pitch) * math.cos(yaw),
        ])
        eye = target + offset
        up = np.array([0.0, 1.0, 0.0])
        if abs(cam["roll"]) > 1e-9:
            forward = (target - eye)
            forward /= np.linalg.norm(forward)
            up = rodrigues(forward, math.radians(cam["roll"])) @ up
        view = look_at(eye, target, up)
        cam["eye"] = eye
        return view

    def _validate_camera(self, camera: dict) -> dict:
        if not isinstance(camera, dict):
            raise RenderError("camera must be an object")
        out = {}
        out["yaw"] = float(camera.get("yaw_deg", 0.0))
        out["pitch"] = float(camera.get("pitch_deg", 0.0))
        out["roll"] = float(camera.get("roll_deg", 0.0))
        out["distance"] = float(camera.get("distance", 3.5))
        out["fov"] = float(camera.get("fov_deg", 35.0))
        out["height"] = float(camera.get("height", 0.0))
        out["target"] = camera.get("target", [0.0, 0.9, 0.0])
        _check_finite("camera yaw", out["yaw"])
        _check_finite("camera pitch", out["pitch"])
        _check_finite("camera roll", out["roll"])
        _check_finite("camera distance", out["distance"])
        _check_finite("camera fov", out["fov"])
        _check_finite("camera height", out["height"])
        _check_finite("camera target", out["target"], 3)
        if not -89.0 <= out["pitch"] <= 89.0:
            raise RenderError("camera pitch must be between -89 and 89 degrees")
        if abs(out["pitch"]) > 88.5:
            out["pitch"] = math.copysign(88.5, out["pitch"])
        if not 0.3 <= out["distance"] <= 30.0:
            raise RenderError("camera distance must be between 0.3 and 30 metres")
        if not 5.0 <= out["fov"] <= 120.0:
            raise RenderError("camera fov must be between 5 and 120 degrees")
        if abs(out["height"]) > 10.0:
            raise RenderError("camera height must be within +/-10 metres")
        out["target"] = [float(v) for v in out["target"]]
        # near/far chosen for a ~2 m model; far covers orbit distances up to 30 m
        out["near"] = 0.05
        out["far"] = 100.0
        out["eye"] = np.zeros(3)
        return out

    def _validate_light(self, light: dict) -> dict:
        if not isinstance(light, dict):
            raise RenderError("light must be an object")
        az = float(light.get("azimuth_deg", 35.0))
        el = float(light.get("elevation_deg", 40.0))
        intensity = float(light.get("intensity", 1.0))
        ambient = float(light.get("ambient", 0.2))
        color = light.get("color", [1.0, 1.0, 1.0])
        obj = light.get("object_color", [0.72, 0.72, 0.75])
        _check_finite("light azimuth", az)
        _check_finite("light elevation", el)
        _check_finite("light intensity", intensity)
        _check_finite("light ambient", ambient)
        _check_finite("light color", color, 3)
        _check_finite("object color", obj, 3)
        if not -89.0 <= el <= 89.0:
            raise RenderError("light elevation must be between -89 and 89 degrees")
        if not 0.0 <= intensity <= 5.0:
            raise RenderError("light intensity must be between 0 and 5")
        if not 0.0 <= ambient <= 2.0:
            raise RenderError("ambient must be between 0 and 2")
        if any(not 0.0 <= float(c) <= 1.0 for c in color):
            raise RenderError("light colour channels must be between 0 and 1")
        if any(not 0.0 <= float(c) <= 1.0 for c in obj):
            raise RenderError("model colour channels must be between 0 and 1")
        a, e = math.radians(az), math.radians(el)
        direction = np.array([
            math.cos(e) * math.sin(a),
            math.sin(e),
            math.cos(e) * math.cos(a),
        ])
        return {
            "direction": direction / np.linalg.norm(direction),
            "intensity": intensity,
            "ambient": ambient,
            "color": [float(c) for c in color],
            "object_color": [float(c) for c in obj],
        }

    def _validate_model_transform(self, transform: dict | None) -> np.ndarray:
        if not transform:
            return np.eye(4)
        rot = transform.get("rotation_deg", [0.0, 0.0, 0.0])
        offset = transform.get("offset", [0.0, 0.0, 0.0])
        scale = transform.get("scale", 1.0)
        _check_finite("model rotation", rot, 3)
        _check_finite("model offset", offset, 3)
        _check_finite("model scale", scale)
        scale = float(scale)
        if not 0.1 <= scale <= 10.0:
            raise RenderError("model scale must be between 0.1 and 10")
        if max(abs(float(v)) for v in offset) > 10.0:
            raise RenderError("model offset must be within +/-10 metres")
        m = euler_matrix_xyz(rot)
        m[:3, :3] *= scale
        m[:3, 3] = offset
        return m

    # --------------------------------------------------------------- teardown
    def close(self):
        try:
            self._free_targets()
            for obj in (self._vao, self._vbo, self._ibo):
                if obj is not None:
                    try:
                        obj.release()
                    except Exception:
                        pass
            if self._ctx is not None:
                self._ctx.release()
        finally:
            self._ctx = None
