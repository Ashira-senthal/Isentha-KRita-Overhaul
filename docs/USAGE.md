# Krita Overhaul — 3D posing mannequin for Krita

A docker that shows a rigged 3D mannequin, lets you pose it, and renders it onto a
Krita layer. All 3D work happens in a separate helper process, so painting stays
responsive.

Tested with Krita 6.0.4.1 (Qt 6, PyQt6) on Arch Linux / Wayland.

## Install

```bash
cd /path/to/Krita-Overhaul
./setup.sh      # checks system packages, builds .venv-helper, verifies offscreen GL
./install.sh    # symlinks the plugin into ~/.local/share/krita/pykrita and enables it
```

Both scripts are safe to re-run.

`setup.sh` never uses `sudo`. If something is missing it prints the exact
`pacman` command and stops being useful until you run it yourself.

If Krita was running during `install.sh`, the script refuses to write the enable
flag (Krita overwrites `kritarc` on exit). Close Krita and re-run it, or enable the
plugin by hand.

### Enable and open

1. Start Krita.
2. **Settings ▸ Dockers ▸ 3D Mannequin**.
3. The docker starts the helper by itself. First frame takes a few seconds
   (venv import + model load + GL context). The status line shows the renderer name.

If nothing appears, check **Settings ▸ Configure Krita ▸ Python Plugin Manager**
that “3D Mannequin” is ticked, and look at `build/helper.log`.

## Using it

### Viewport
| Input | Action |
|---|---|
| Left drag | orbit |
| Right/middle drag | pan |
| Wheel | zoom |
| Double-click | reset camera |

Preview renders at 512×512 by default and updates while you drag. Canvas renders
happen at the resolution you set, and only when a slider is **released** or you press
a button — never on every tick.

### Pose tab
* Joint tree grouped by body part (spine, arms, legs, fingers).
* X/Y/Z sliders in **bone-local degrees**, clamped to `config/joint_limits.json`.
  Ball joints (shoulders, hips, spine, neck, head, wrists) travel the full −180…180;
  elbows, knees and fingers keep anatomical hinge ranges so they cannot bend backwards.
* Hips also has translation (root move, in metres).
* Hand presets: Open, Relax, Fist, Point.
* **Mirror L→R / R→L** copies one side onto the other.
* **Save pose… / Load pose…** writes/reads a small JSON file
  (`format: poseify-pose`, Euler degrees, order XYZ).

Euler angles are converted to quaternions internally, so dragging never produces
the flipped/gimbal behaviour you get from naively composing Euler rotations.

### Dragging joints (IK)

Pose tab → tick **Drag joints (IK)**, then left-drag in the viewport. Whatever joint is
under the cursor is grabbed and follows the pointer. Orbit and pan come back when you
untick the box.

| Grab | What happens |
|---|---|
| hand / foot | the arm or leg follows the cursor; elbow/knee bends to keep it there |
| head / chest | neck + head, or the lower back, bend so the joint reaches the cursor |
| fingertip | that finger's inner two joints bend towards the cursor |
| elbow / knee / knuckle | only the bend direction swings around; the hand/foot stays put |

* Only the chain's two bones change — the wrist/ankle and all other fingers keep
  their angles.
* Joint limits always apply. Pull past the limb's reach and it straightens to its
  maximum and the status line says the target is out of reach.
* **Drag depth** (the slider in the IK group) slides the drag plane towards or away
  from the camera, so a limb can be moved in depth without orbiting first.
* The elbow/knee keeps its current bend direction until you drag it somewhere else;
  that direction is kept for the rest of the session.
* Release to send the pose to the canvas (same rule as the sliders).

### Camera tab
Orbit yaw/pitch, distance, field of view, roll (tilt) and height.

### Light tab
Directional light azimuth/elevation/intensity, ambient, light colour, model colour.

### Model tab
Rotate / move / scale the whole mannequin.

**Body proportions** (1.00 = the original model, all live while you drag):

| Slider | Range | Effect |
|---|---|---|
| Height | 0.75–1.30 | vertical scale of the whole figure; the feet stay planted on the ground |
| Limb length | 0.70–1.35 | lengthens arms and legs linearly, torso unchanged |
| Bulk | 0.70–1.40 | widens the body (torso, pelvis, and everything hanging off it) |

Height and limb length combine: 1.20 height with 1.10 limb length gives legs
1.32× their original length. Proportions are independent of the pose, so posing
then re-proportioning keeps your joint angles; **Reset proportions** returns all
three to 1.00. Ranges come from `config/settings.json` (`proportions`).

Because a bone scale propagates to its children, each factor is applied at a
single joint so the result stays linear — otherwise the figure grows
geometrically (measured: 3.02 m instead of 2.10 m when scaling every segment).

### Canvas tab
* **Render size** (up to 4096 px per side; “Use canvas size” copies the document size).
* Render mode: shaded, silhouette, depth, normal.
* Layer name (default `3D Mannequin`).
* **Update when a slider is released** (on by default).
* **Send to canvas**, **Clear layer**, **New document**.

The mannequin lives on its own layer. Every render replaces that layer’s pixels, so
paint on a layer *above* it.

## Things that will surprise you

* **Ctrl+Z will not undo a render.** Krita’s `setPixelData` writes the layer
  directly and does not create an undo step. Use “Clear layer” to remove the render
  instead. (This is also why hundreds of renders do not flood the undo history.)
* **Renders are premultiplied BGRA internally.** The docker converts for you; if you
  copy this code, keep the conversion. Verified in `docs/VERIFIED.md`.
* If the render is larger than the canvas it is **cropped** to the canvas and the
  status bar says so.
* If the helper dies (driver hiccup, OOM), the docker shows the error and a
  **Restart helper** button. `build/helper.log` has the details.
* Software rendering (llvmpipe) works and is visually identical: measured ~50 fps
  preview and ~49 ms for a 1400×1800 render, i.e. roughly 6× and 3× slower than the
  Intel GPU on this machine. The docker shows a warning when it happens; final
  renders stay usable, dragging is merely less smooth.
* The NVIDIA GPU in this laptop is **not usable** until a driver is installed
  (`nvidia`/`nvidia-open` + reboot); see `docs/VERIFIED.md` for what was found.

## Configuration

| File | What it controls |
|---|---|
| `config/settings.json` | model path, preview/final sizes, camera & light defaults, layer name, idle timeout |
| `config/joint_map.json` | canonical joint name → GLB bone name, mirror pairs, groups |
| `config/joint_limits.json` | per-joint min/max in bone-local degrees |
| `config/finger_presets.json` | finger preset angles |

Restart the helper (Restart button) after editing files; the helper re-reads them
on start.

### Using a different mannequin

The pipeline is not tied to the supplied asset. To swap in another rigged humanoid:

1. Put the `.glb` in `assets/` (the original file is never modified).
2. `python3 tools/inspect_glb.py assets/your_model.glb --positions` and read the bone names.
3. Update `config/joint_map.json` so each canonical name points at the matching bone,
   and set `"model"` in `config/settings.json`.
4. Restart Krita (or press Restart helper).

A male mannequin with the same Mixamo-style bone names needs only the bone-name map.
Different rest orientations may need new limits in `config/joint_limits.json`; the
axis conventions currently encoded were measured for this asset (knee flexion is −X,
left elbow +Z, finger curl +X).

## Troubleshooting

| Symptom | Check |
|---|---|
| “Helper virtual environment not found” | run `./setup.sh` |
| “Helper started but did not answer” | `build/helper.log`, usually a GL/EGL problem |
| Docker missing from the Dockers menu | plugin not enabled in `kritarc`; `./install.sh` with Krita closed |
| Frames stutter badly | status shows software rendering? lower preview size in `config/settings.json` (llvmpipe: ~50 fps at 512²) |
| Layer looks dark/fringed at the edges | alpha conversion was bypassed — see `canvas.py` notes |

## Uninstall

```bash
rm -rf ~/.local/share/krita/pykrita/mannequin3d \
       ~/.local/share/krita/pykrita/mannequin3d.desktop
# optional: remove the enable flag from ~/.config/kritarc ([python] enable_mannequin3d)
rm -rf .venv-helper
```

## Tests

```bash
env -u DISPLAY -u WAYLAND_DISPLAY .venv-helper/bin/python -m pytest tests/ -q
```

`DISPLAY` must be unset for the renderer tests: with it set, libGLX aborts the process
on this machine.

Unattended end-to-end test against the real Krita docker:

```bash
POSEIFY_SELFTEST=1 krita
# writes build/krita_selftest.json and build/krita_projection_bgra.raw
```
