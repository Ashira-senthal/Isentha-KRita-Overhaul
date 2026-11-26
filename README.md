# Krita Overhaul

A Krita 6 Python plugin that puts a rigged 3D posing mannequin in a docker. Pose it,
drag limbs with inverse kinematics, and render it straight onto a Krita layer — all 3D
work happens in a separate helper process so painting stays responsive.

Tested with Krita 6.0.4.1 (Qt 6, PyQt6) on Arch Linux / Wayland.

## What it is

**Krita Overhaul** brings a 3D reference mannequin into Krita as a dockable panel
(Settings ▸ Dockers ▸ 3D Mannequin). You can:

* Pose a rigged humanoid with per-joint angle sliders clamped to anatomical limits.
* Drag joints directly in the viewport with IK (arms, legs, spine, neck, fingers).
* Adjust body proportions (height, limb length, bulk) live while you drag.
* Control camera (orbit, FOV, roll, height) and directional lighting.
* Render shaded / silhouette / depth / normal passes onto a dedicated Krita layer,
  up to 4096 px per side.

Because the renderer runs in its own process (its own virtualenv, its own EGL/OpenGL
context), a driver hiccup won't take down Krita, and there's a **Restart helper**
button if it ever dies.

## Install

```bash
cd /path/to/Krita-Overhaul
./setup.sh   # checks system packages, builds .venv-helper, verifies offscreen GL
./install.sh # symlinks the plugin into ~/.local/share/krita/pykrita and enables it
```

Both scripts are safe to re-run. `setup.sh` never uses `sudo`; if something is missing
it prints the exact command to run yourself.

### Enable and open

1. Start Krita.
2. **Settings ▸ Dockers ▸ 3D Mannequin**.
3. The docker starts the helper itself. The first frame takes a few seconds
   (venv import + model load + GL context).

If the docker doesn't appear, make sure "3D Mannequin" is ticked in
**Settings ▸ Configure Krita ▸ Python Plugin Manager**, then check `build/helper.log`.

## Using it

| Input | Action |
|---|---|
| Left drag | Orbit the camera |
| Right / middle drag | Pan |
| Wheel | Zoom |
| Double-click | Reset camera |

* **Pose tab** — joint tree grouped by body part; X/Y/Z sliders in bone-local degrees;
  hand presets (Open, Relax, Fist, Point); mirror L↔R; save/load pose as JSON.
* **Drag joints (IK)** — left-drag a joint under the cursor and the chain follows;
  grab depth slider moves the drag plane in depth.
* **Camera tab** — orbit yaw/pitch, distance, FOV, roll, height.
* **Light tab** — directional light, ambient, colours.
* **Model tab** — rotate/move/scale the whole figure and body proportions.
* **Canvas tab** — render size (up to 4096 px), render mode, layer name, send to /
  clear / new document.

The mannequin lives on its own layer. Every render replaces that layer's pixels, so
paint on a layer *above* it.

## Configuration

| File | Controls |
|---|---|
| `config/settings.json` | model path, preview/final sizes, camera & light defaults, layer name |
| `config/joint_map.json` | canonical joint name → GLB bone name, mirror pairs, groups |
| `config/joint_limits.json` | per-joint min/max in bone-local degrees |
| `config/finger_presets.json` | finger preset angles |

Restart the helper after editing these; it re-reads them on start.

### Swap the mannequin

The pipeline isn't tied to the supplied asset. To use another rigged humanoid:

1. Put the `.glb` in `assets/` (the original file is never modified).
2. `python3 tools/inspect_glb.py assets/your_model.glb --positions` to read bone names.
3. Update `config/joint_map.json` and set `"model"` in `config/settings.json`.
4. Restart Krita (or press Restart helper).

## Tests

```bash
env -u DISPLAY -u WAYLAND_DISPLAY .venv-helper/bin/python -m pytest tests/ -q
```

`DISPLAY` must be unset for the renderer tests (libGLX aborts with it set on this
machine).

Unattended end-to-end test against the real Krita docker:

```bash
POSEIFY_SELFTEST=1 krita
# writes build/krita_selftest.json and build/krita_projection_bgra.raw
```

## Uninstall

```bash
rm -rf ~/.local/share/krita/pykrita/mannequin3d \
       ~/.local/share/krita/pykrita/mannequin3d.desktop
# optional: remove the enable flag from ~/.config/kritarc ([python] enable_mannequin3d)
rm -rf .venv-helper
```

## Requirements

* Krita 6 (Qt 6 / PyQt6) — also works on Krita 5 (PyQt5 fallback)
* Mesa (offscreen EGL/GL rendering)
* Python 3 + the packages in `requirements.txt` (installed into `.venv-helper` by `./setup.sh`)

Built and verified on Arch Linux, Wayland, Intel HD 630. Software rendering (llvmpipe)
works too and is visibly identical, just slower.
