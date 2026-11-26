# Verified on this machine

Everything below was run here. Numbers are measured, not estimated. Anything not
tested is listed as unverified at the bottom.

Machine: Arch Linux, Wayland, Intel i7-7700HQ + Intel HD 630 (i915, Mesa 26.2.6;
the NVIDIA Quadro M620 has **no driver installed** and is not used), Krita
6.0.4.1-3 (Qt 6.12.0), Python 3.14.8.

## Qt binding in Krita — VERIFIED

* Krita 6.0.4.1 links Qt 6.12 and `PyKrita/krita.so` links `libpython3.14.so.1.0`,
  so the docker runs on the **system Python 3.14**.
* A probe plugin printed from inside Krita:
  `PyQt6 OK qt=6.12.0 pyqt=6.12.0`, and `sys.path` includes
  `/home/ashira/.local/lib/python3.14/site-packages`.
* Krita's own `krita/__init__.py` tries PyQt6 first on Qt6 builds; `qt_major_version()`
  lives on `pykrita`, **not** on `krita` (my first probe assumed wrong).
* `python-pyqt6` is an *optional* pacman dependency of krita and was **not installed**.
  Because `sudo` needs a password that was unavailable, PyQt6 6.12.0 was installed at
  **user level** instead:
  `pip install --user --no-deps --break-system-packages PyQt6==6.12.0 PyQt6-sip`.
  `--no-deps` omits PyQt6-Qt6, so PyQt6 binds to the **system Qt 6.12.0** — the same
  version pacman would install. Verified by importing and running in Krita.

## Plugin loading configuration — VERIFIED

Krita enables Python plugins from `kritarc`, key `enable_<module-name>` **directly
under `[python]`** (not a `[python][plugins]` subgroup — that was tried and does
nothing). `install.sh` writes exactly that key. The `.desktop` file must be
`mannequin3d.desktop` next to a `mannequin3d/` package folder.

## S1 — offscreen rendering (helper venv) — PASS

`tools/spikes/s1_offscreen_render.py` → `build/spikes/s1_offscreen.png`:
lit cube + textured triangle, transparent background, 512×512, 4× MSAA.

* Context: EGL standalone, `Mesa Intel(R) HD Graphics 630 (KBL GT2)`,
  `4.6 (Core Profile) Mesa 26.2.6-arch1.1`, `max_samples=16`, creation **42–53 ms**.
* Frame: **3.01 ms** average over 10 frames including MSAA resolve and readback.
* Two driver traps found and handled in the real renderer:
  1. **With `DISPLAY=:0` set, libGLX aborts the whole process** with
     `X Error of failed request: BadAccess (X_GLXMakeCurrent)`. The helper therefore
     unsets `DISPLAY`/`WAYLAND_DISPLAY` at import, and the docker also scrubs those
     variables from the QProcess environment.
  2. **`Framebuffer.read()` on a multisampled attachment returns garbage** on this
     driver (first run produced a 16×16 noise blob). A `ctx.copy_framebuffer()` blit
     into a single-sampled resolve target is mandatory and is what the renderer does.

## S2 — docker shows a frame from the helper — PASS

* Socket-level: `tools/spikes/s2_socket_frame.py` — handshake **61 ms**,
  first rest render **11.2 ms** round trip (9.6 ms render), frames arrive as
  RGBA8 and decode to a correct image (12 % coverage).
* Inside Krita (unattended selftest): `preview_frames: 3`,
  `viewport_has_pixmap: true` — the QLabel really displays helper frames.

## S3 — Krita layer pixels: channel order + alpha — PASS (BGRA, premultiplied)

Unattended test paints a known 64×32 frame into a paint layer, reads it back with
`node.pixelData()`, and records raw bytes. Input was RGBA straight alpha:

| Quadrant | Input RGBA | Bytes read back | Meaning |
|---|---|---|---|
| red opaque | 255,0,0,255 | `[0, 0, 255, 255]` | **BGRA** order |
| green opaque | 0,255,0,255 | `[0, 255, 0, 255]` | BGRA |
| blue 50 % | 0,0,255,128 | `[128, 0, 0, 128]` | **premultiplied** (255×128/255 = 128) |
| empty | 0,0,0,0 | `[0, 0, 0, 0]` | transparent |

So `krita_plugin/mannequin3d/canvas.py` converts with
`QImage::Format_RGBA8888 → Format_ARGB32_Premultiplied` (one Qt call; no Python loop,
no numpy in Krita).

## S4 — drag latency — PASS

* Helper/socket level, 30 preview renders at 512² with a drag command between each:
  min **3.8 ms**, median **4.0 ms**, p95 **7.3 ms**, max **14.1 ms** → **248 fps**
  sustained, one render in flight (no queueing).
* Inside Krita, measured from `orbit` command to frame delivered to the docker
  (15 samples, 512², 4× MSAA, includes the Qt event loop and QPixmap display).
  Two full runs: median **4.98 ms** / p95 **18.26 ms**, then median **7.3 ms** /
  p95 **22.48 ms**. The tail is the first frame after a render-target resize, not
  steady-state cost. Run-to-run spread on this laptop is real; treat ~5–8 ms as
  typical and ~25 ms as the worst observed.
* The whole S3/S4 sequence is scripted: `tools/spikes/s34_krita_selftest.sh`
  prints 12 PASS/FAIL checks and exits non-zero on any failure (last run: 12/12
  after fixing two measurement bugs in the harness itself).
* **Proportions, measured on the real canvas**: with the camera pulled back so the
  taller figure is not clipped, the silhouette at height 1.25 is **1.257×** the
  default height and the feet move **0 px**. First attempt read 1.105× because the
  figure grew out of the 600×900 frame — the harness now zooms out first, which is
  exactly the kind of silent-wrong-number this document exists to catch.
* A duplicate key in `hello` (`proportions` returned by both `info()` and `state()`)
  crashed the handshake (`TypeError: got multiple values for keyword argument`).
  Caught by this harness, fixed by keeping it in `state()` only.

## Phase 2 rig/renderer correctness — 68 tests pass

`env -u DISPLAY -u WAYLAND_DISPLAY .venv-helper/bin/python -m pytest tests/ -q`
→ `68 passed`. Highlights:

| Check | Result |
|---|---|
| Rest pose reproduces the original mesh (CPU skinning, all 21,012 verts) | max deviation **7.42e-4 m** (float32 inverse bind matrices) |
| `world(rest)` vs `inverse(IBM)` | max **7.70e-4** |
| Known 90° knee bend | measured **90.0000°**, bone length change **2.4e-9 m** |
| Knee behaves as a hinge (twist axis) | foot moves < 5e-4 m on the twist axis |
| Joint limits clamp from JSON | knee +40° → 0°, −500° → −150°, elbow 200° → 145° |
| Limits are configurable (custom JSON) | ±1° limits applied |
| Left/right not swapped | moving `upperarm_l` moves only `hand_l`, `hand_l.x > 0 > hand_r.x` |
| Mirror | worst joint error **2.29e-3 m** (rig's own asymmetry) |
| Proportions at 1.00/1.00/1.00 | bit-identical skin matrices (no-op) |
| Height 1.20 | figure **1.203×** taller, lowest vertex moves **< 5 mm** (feet planted) |
| Height 0.80 | **0.800×** |
| Limb length 1.30 | hip→ankle **1.300×**, shoulder→hand **1.300×** |
| Bulk 1.25 | width **1.250×**, height unchanged (< 5 mm) |
| Proportions vs pose | rotations/translations untouched; survive `reset()` |
| Bad proportions (0.1, 5.0, NaN, "wide", unknown key, non-object) | `PoseError`; a rejected multi-key update never half-applies |
| Finger presets | 30 joints touched; fist curls, point leaves the index straight |
| Pose save/load round trip | rotations, translations and world positions identical |
| Invalid input (NaN, inf, unknown joint, short list, huge translation, bad JSON) | `PoseError`, no crash, no half-applied pose |
| Renderer invalid input (camera/light/scale/mode/skin matrices/resolution) | `RenderError` with readable message |
| Rest render vs stored reference | MAE < 2/255 |
| MSAA edges present | partial-alpha pixels > 1e-4 |
| Premultiplied conversion | matches `rgb × alpha` within 1.5/255 |

## Phase 3/4 gates inside Krita — PASS (unattended)

`POSEIFY_SELFTEST=1 krita` drives the real docker and writes
`build/krita_selftest.json`:

* helper started by the docker, handshake OK, 52 posable joints, GPU renderer.
* docker UI constructed with PyQt6; `Settings ▸ Dockers ▸ 3D Mannequin` registered.
* Final render 256×256 → layer "3D Mannequin": **7,311** pixels with non-zero alpha and
  **9 distinct alpha values** (anti-aliased edges), i.e. a real render, not a solid block.
* Second final render (200×200) **reused the same layer** (`layer_count before/after = 1/1`).
* `undo_action_text` after two renders: **"Undo Add Layer"** — the only undo step is the
  layer creation. Re-rendering does **not** flood the undo stack.
* Document built at 1000×1400 (the selftest creates one), layer placement and clipping OK.
* Krita exited by itself, helper stopped, **no orphan helper processes** (`pgrep` empty).

Bug found by this test and fixed: rendering a smaller frame left stale pixels from the
previous larger render. `canvas.write_frame` now clears the layer area first.

## Anti-bug checklist

- [x] Helper starts and stops cleanly; no orphan processes after closing Krita
      (`pgrep -f helper.server` empty after every run).
- [x] Docker works with the Qt binding Krita actually ships (PyQt6 6.12.0, verified in-process).
- [x] No pip packages required inside Krita's Python (docker imports only `krita`, PyQt, stdlib).
- [x] Rest pose render matches the original GLB (7.42e-4 m max, reference-render MAE test).
- [x] Left/right are not swapped; mirror works (2.29e-3 m).
- [x] Documented Euler order (extrinsic XYZ, quaternion internally); no gimbal artefacts in skinning.
- [x] Joint limits loaded from `config/joint_limits.json` and enforced (also custom-file test).
- [x] Transparent background composites correctly (straight RGBA from GL, premultiplied for Krita;
      verified byte-exactly and visually).
- [x] Channel order in the Krita layer is correct (BGRA — measured).
- [x] UI never blocks: all socket I/O on a QThread, rendering in another process
      (median 4.98 ms inside Krita).
- [x] Rapid dragging does not queue stale frames (single preview in flight + generation
      counter; stale-gen test returns `skipped=True`).
- [x] Helper crash is detected (`QProcess.finished`, reader EOF) and the docker shows the
      error with a Restart button.
- [x] Invalid values (NaN, extreme angles, huge resolutions, bad light/camera) are rejected
      with a message, never a crash.
- [x] Works on this machine's Wayland session (helper is display-free; Krita runs native Wayland).
- [x] Undo history is not flooded ("Undo Add Layer" only, after two canvas updates).
- [x] Original GLB untouched (`md5sum` identical; work happens on `assets/` copy and `build/`).

## IK (dragging hands and feet) — PASS

`helper/ik.py` solves a two-bone chain analytically in world space and converts back
into the rig's per-bone Euler rotations, so sliders, limits, pose files and rendering
all stay consistent. Chains: both arms and legs, the lower back (`hips → spine_01 →
spine_02`), the head (`spine_03 → neck → head`) and all ten fingers (proximal + middle,
tip at the distal joint). The bend plane comes from the mid bone's real **hinge axis**
(the local X/Z axis with the widest limits — never the bone's own Y twist axis), and
the elbow side and humerus roll are each tried both ways so the combination the joint
limits allow wins.

Measured inside a real Krita run (`tools/spikes/s34_krita_selftest.sh`, 22/22):

| Check | Result |
|---|---|
| World-space target: wrist vs requested target | error **0.0 m** |
| Target 72 % of arm length (reachable) | `clamped=False` |
| Bones rotated by one solve | exactly **2** (upperarm + forearm) |
| Picking at the hand's own NDC | **arm_l**, distance 0.0 |
| Screen-space drag toward the body | wrist moved **0.0666 m**, error **0.0 m** |
| Dragging the elbow (pole) | elbow moved **0.2679 m**, wrist error **0.0 m** |
| Head chain target | error **0.0 m**, `clamped=False` |
| IK pose rendered to the canvas | **83,912** alpha pixels |
| Drag latency with IK in the loop | median **9.92 ms**, p95 **20.94 ms** |

Unit tests (14 in `tests/test_ik.py`): Euler extraction is the inverse of the rig's
convention (300 random triples); a target on the current hand is a no-op (<5 mm); arm
and leg reach targets to <8 mm; an unreachable target clamps at exactly L1+L2 and leaves
finite rotations; joint limits hold; only the chain bones change; bad chains/NaN/2-number
targets/a target on the joint raise `PoseError`; the picked point lies on its own camera
ray (<5 mm); a pole drag swings the elbow >3 cm while the wrist stays put; spine and
head chains reach <2 cm; finger chains move only that finger; the hinge axis never
comes out parallel to the bone; ball joints accept ±179° while the knee still clamps
at 0 and the elbow at its flexion limit.

Five real bugs were found and fixed while building this, all caught by measurement:

1. **Wrong bend plane.** Choosing the elbow direction from an arbitrary pole asked for
   `X=-79°` on a forearm whose X limit is `±30°`, so every drag got clamped into a
   different pose. The plane is now derived from the hinge axis.
2. **Mirror solution.** The knee was asked for `+62°` when its limits only allow
   `0…-170°`; only the other side of the circle is legal. Both sides are now solved and
   the reachable one is kept.
3. **Euler branch.** Equivalent Euler triples exist; clamping the far branch produced a
   visibly different rotation. The solver now picks the branch nearest the current
   angles before clamping.
4. **Humerus roll vs elbow side.** Matching only the shoulder→elbow direction leaves the
   arm's roll free, and the wrong roll needs `−91°` of flexion on a joint that only
   flexes `0…170°`; the hand missed by 0.29 m. The solver now matches both bone
   direction and hinge frame, and tries the two elbow sides × two rolls, keeping the
   combination whose limits allow it (0.0 m error afterwards).
5. **Hinge axis after widening the limits.** Once shoulders/spine/neck reached ±180, the
   "widest-limit axis" heuristic could pick the bone's own Y (twist) as a hinge, so the
   bend direction collapsed to an arbitrary fallback. Y is now ignored when picking a
   hinge axis.

Limits policy (v2 of `config/joint_limits.json`): ball joints travel −180…180 so a pose
is never blocked halfway (measured: `upperarm_l` accepts `[179, −179, 180]`), while
elbows, knees and fingers keep hinge ranges (knee `−170…0`, elbow flexion `0…170`).

Still not done: no IK on the clavicle/shoulder girdle (the arm chain starts at the
upperarm), finger IK solves the two inner joints so the distal joint is not aimed, and
depth is a slider offset rather than a free 3D cursor. IK writes ordinary pose angles,
so poses made with it save/load/mirror like any other.

## S5 — software rendering (llvmpipe) vs the GPU — PASS

`tools/spikes/s5_software_gl.py` runs the **same** `Renderer` in two child processes,
one forced onto Mesa software GL (`LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe`),
and compares output and speed. Raw data: `build/spikes/s5_software.json`.

| | Intel HD 630 (hardware) | llvmpipe (software) |
|---|---|---|
| GL renderer string | `Mesa Intel(R) HD Graphics 630 (KBL GT2)` | `llvmpipe (LLVM 23.1.4, 256 bits)` |
| GL version | 4.6 core, Mesa 26.2.6 | 4.6 core, Mesa 26.2.6 |
| max samples reported | 16 | **8** |
| preview 512² median / p95 / max | 3.27 / 6.68 / 6.68 ms | **19.95 / 24.11 / 24.11 ms** |
| final 1400×1800 median / max | 16.27 / 16.81 ms | **48.95 / 53.07 ms** |
| MAE vs the GPU reference PNG | 0.0/255 | **0.014/255** |
| self-reported `software` flag | `False` | `True` |

So software GL is **~6× slower** at preview size (~50 fps, still interactive) and
**~3× slower** at 1400×1800, and the image is pixel-identical for practical purposes
(worst average difference 0.014/255). The renderer's llvmpipe detection works from
the driver string, and the helper logs
`GL context: llvmpipe (...) (SOFTWARE: expect low frame rates)`.

The full docker + helper stack was then run in software mode:
`LIBGL_ALWAYS_SOFTWARE=1 POSEIFY_KRITA_TIMEOUT=300 POSEIFY_MAX_MEDIAN_MS=500 ./tools/spikes/s34_krita_selftest.sh`
→ **12/12 PASS**, helper advertised llvmpipe, canvas render identical (7,311 alpha
pixels, 9 alpha levels), layer reuse/undo unchanged, and drag latency inside Krita
**median 22.32 ms, p95 42.78 ms** (budget was deliberately relaxed for software;
hardware measures ~5 ms). No orphan helper.

Note: llvmpipe reports only 8× max samples, but the renderer's 4× MSAA request is
well within that, so no fallback path was needed.

## NVIDIA GPU — BLOCKED (no driver), not a Krita Overhaul failure

The laptop has both GPUs:

```
00:02.0 VGA  Intel Corporation Kaby Lake-H GT2 [HD Graphics 630]  kernel driver in use: i915
01:00.0 VGA  NVIDIA Corporation GM107GLM [Quadro M620 Mobile]      kernel modules: nouveau   <- no driver in use
```

The NVIDIA device has **no driver bound and no userspace stack**:
`lsmod | grep nvidia` → nothing, `/dev/nvidia*` → absent, `nvidia-smi` → not installed,
`pacman -Qq | grep nvidia` → no packages. Nothing in this project can create an EGL
context on it in that state, so it could not be tested here.

To test it, all of the following are needed (**requires sudo + a reboot + a password,
so it was not attempted**):

1. `sudo pacman -S nvidia nvidia-utils` (or `nvidia-open`), or intentionally test the
   open-source `nouveau`+`mesa` path instead.
2. Reboot so the module binds and `/dev/nvidia*` appears.
3. `nvidia-smi` must list the M620, and the helper must pick it as the EGL device.
   On hybrid laptops that may need `__EGL_VENDOR_LIBRARY_FILENAMES` or
   `DRI_PRIME`/`__NV_PRIME_RENDER_OFFLOAD=1` — untested here.
4. Re-run `.venv-helper/bin/python tools/spikes/s5_software_gl.py` (the hardware
   column would then be the NVIDIA renderer) and the Krita selftest.

Expected risks when that is done: the helper unsetting `DISPLAY` is already required
and in place (GLX aborts the process otherwise), and NVIDIA's EGL implementation
reports different `max_samples`; the renderer falls back gracefully for `require`d
GL versions but its EGL device selection is currently implicit.

## Not verified / limitations

* **Only tested on this one machine** (Intel iGPU + Mesa + Wayland). The llvmpipe
  software path is now measured (see S5), but **AMD and the NVIDIA M620 were not
  exercised** — the M620 has no driver installed at all (see the NVIDIA section).
  X11-only sessions were not tested either; the helper is display-free, so that risk
  is limited to the docker itself.
* **Mouse-drag latency was measured with synthetic `orbit` commands**, not real mouse
  events from a human. The Qt event handlers themselves were exercised only indirectly.
  IK dragging is likewise driven through the same protocol commands the mouse emits
  (`pick_ik` + `set_ik_screen`), not by a physical drag: the NDC maths and painting
  were exercised, the cursor itself was not.
* The **PyQt5 fallback path is untested** — this machine only has Krita 6/PyQt6.
* **Sliders' visual feel** (range vs. useful range) has not been reviewed by a human artist.
* **Undo of a canvas update**: Krita's `setPixelData` does not create an undo step, so an
  accidental render cannot be undone with Ctrl+Z. Mitigation documented in USAGE.md.
* **No IK, no proportions, no animation** — out of scope for v1 by design.
* The supplied asset is the **female** mannequin (user decision); the pipeline is
  body-agnostic and reads bone names from `config/joint_map.json`, so a male GLB with the
  same Mixamo-style bone names works by dropping it in and regenerating the map.
