#!/usr/bin/env python3
"""S1 spike: prove offscreen GL rendering works headless on this machine.

Renders a lit, textured triangle plus a lit cube into an RGBA framebuffer with
MSAA, writes build/spikes/s1_offscreen.png, and prints timings.

Run with the display variables scrubbed:
    env -u DISPLAY -u WAYLAND_DISPLAY .venv-helper/bin/python tools/spikes/s1_offscreen_render.py
"""

import struct
import sys
import time

import moderngl
import numpy as np
from PIL import Image

W = H = 512
SAMPLES = 4


def make_texture_array(ctx):
    """1-D texture used as a colour ramp so we exercise sampling, not just attributes."""
    xs = np.linspace(0, 1, 64)
    rgba = np.dstack([xs, 1 - xs, np.full_like(xs, 0.4), np.ones_like(xs)]).astype("f4")
    tex = ctx.texture((64, 1), 4, rgba.tobytes(), dtype="f4")
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.use(0)
    return tex


TRI_VS = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

TRI_FS = """
#version 330
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(u_tex, v_uv);
}
"""

CUBE_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat3 u_normal_matrix;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_normal;
void main() {
    v_normal = normalize(u_normal_matrix * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

CUBE_FS = """
#version 330
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_base_color;
uniform float u_ambient;
in vec3 v_normal;
out vec4 f_color;
void main() {
    float ndl = max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0);
    vec3 rgb = u_base_color * (u_ambient + ndl * u_light_color);
    f_color = vec4(rgb, 1.0);
}
"""


def cube_geometry():
    # 8 corners, 12 triangles, flat normals duplicated per face
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
        ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
        ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    verts = []
    for normal, quad in faces:
        for i in (0, 1, 2, 0, 2, 3):
            verts.append((*quad[i], *normal))
    return np.array(verts, dtype="f4")


def perspective(fovy_rad, aspect, near, far):
    f = 1.0 / np.tan(fovy_rad / 2)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    eye = np.array(eye, dtype="f4")
    target = np.array(target, dtype="f4")
    up = np.array(up, dtype="f4")
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype="f4")
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ eye, -u @ eye, f @ eye
    return m


def main():
    t_ctx = time.perf_counter()
    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    ctx_ms = (time.perf_counter() - t_ctx) * 1000
    print(f"GL_RENDERER : {ctx.info['GL_RENDERER']}")
    print(f"GL_VERSION  : {ctx.info['GL_VERSION']}")
    print(f"context     : {ctx_ms:.1f} ms, max_samples={ctx.max_samples}")

    # Multisampled draw target + a single-sampled resolve target.
    # NOTE (verified): fbo.read() directly on the multisampled attachment returns
    # garbage on this Mesa/EGL driver, so a blit is mandatory.
    fbo = ctx.framebuffer(
        color_attachments=[ctx.texture((W, H), 4, samples=SAMPLES)],
        depth_attachment=ctx.depth_texture((W, H), samples=SAMPLES),
    )
    resolve_tex = ctx.texture((W, H), 4)
    resolve = ctx.framebuffer(color_attachments=[resolve_tex])
    fbo.use()
    fbo.clear(0.0, 0.0, 0.0, 0.0)

    ctx.enable(moderngl.DEPTH_TEST)

    # --- textured triangle in the lower-left, drawn first (behind cube) ---
    tri_data = np.array([
        -0.95, -0.95, 0.0, 0.0,
        -0.35, -0.95, 1.0, 0.0,
        -0.65, -0.45, 0.5, 1.0,
    ], dtype="f4")
    tri_vbo = ctx.buffer(tri_data.tobytes())
    tri = ctx.vertex_array(
        ctx.program(vertex_shader=TRI_VS, fragment_shader=TRI_FS),
        [(tri_vbo, "2f 2f", "in_pos", "in_uv")],
    )
    tex = make_texture_array(ctx)

    # --- lit cube ---
    cube_data = cube_geometry()
    cube_vbo = ctx.buffer(cube_data.tobytes())
    cube_prog = ctx.program(vertex_shader=CUBE_VS, fragment_shader=CUBE_FS)
    cube = ctx.vertex_array(cube_prog, [(cube_vbo, "3f 3f", "in_pos", "in_normal")])

    proj = perspective(np.radians(45), W / H, 0.05, 50.0)
    view = look_at((2.4, 1.8, 3.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    rot = np.eye(4, dtype="f4")
    c, s = np.cos(0.6), np.sin(0.6)
    rot[0, 0], rot[0, 2], rot[2, 0], rot[2, 2] = c, s, -s, c
    mvp = (proj @ view @ rot).astype("f4")
    normal_matrix = np.linalg.inv(rot[:3, :3]).T.astype("f4")

    cube_prog["u_mvp"].write(mvp.T.tobytes())
    cube_prog["u_normal_matrix"].write(normal_matrix.T.tobytes())
    cube_prog["u_light_dir"].value = (0.6, 0.8, 0.5)
    cube_prog["u_light_color"].value = (1.0, 0.96, 0.9)
    cube_prog["u_base_color"].value = (0.75, 0.75, 0.78)
    cube_prog["u_ambient"].value = 0.18

    # warm-up, then timed frames
    for _ in range(3):
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        tri.render()
        cube.render()
    ctx.finish()

    n = 10
    t0 = time.perf_counter()
    for _ in range(n):
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        tri.render()
        cube.render()
        ctx.copy_framebuffer(resolve, fbo)
        raw = resolve.read(components=4)  # forces a sync; honest frame cost
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"frame time  : {dt:.2f} ms ({n} frames, {W}x{H}, {SAMPLES}x MSAA, resolve + readback)")

    fbo.use()
    fbo.clear(0.0, 0.0, 0.0, 0.0)
    tri.render()
    cube.render()
    ctx.copy_framebuffer(resolve, fbo)
    raw = resolve.read(components=4)
    img = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 4)[::-1]
    out = "build/spikes/s1_offscreen.png"
    import os
    os.makedirs("build/spikes", exist_ok=True)
    Image.fromarray(img, "RGBA").save(out)

    # sanity checks on the pixels
    alpha = img[..., 3]
    covered = int((alpha > 0).sum())
    bg_transparent = bool(np.all(img[0, 0] == 0))
    print(f"saved       : {out}")
    print(f"coverage    : {covered}/{W * H} pixels non-transparent ({100 * covered / (W * H):.1f}%)")
    print(f"corner alpha 0 (transparent background): {bg_transparent}")
    print(f"distinct colours in covered area: {len(np.unique(img[alpha > 0][:, :3].reshape(-1, 3), axis=0))}")
    ok = covered > 10000 and bg_transparent
    print(f"S1 RESULT   : {'PASS' if ok else 'FAIL'}")
    ctx.release()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
