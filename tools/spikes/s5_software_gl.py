#!/usr/bin/env python3
"""S5: software OpenGL (llvmpipe) vs the real GPU, same renderer, same scene.

Runs the helper's Renderer in two child processes — one forced onto Mesa's llvmpipe
(LIBGL_ALWAYS_SOFTWARE=1, GALLIUM_DRIVER=llvmpipe), one on the installed driver —
then compares frame times at preview and final resolution and the rendered image
against the GPU-produced reference PNG (tests/data/rest_reference.png).

Writes build/spikes/s5_software.json and prints a summary.

    .venv-helper/bin/python tools/spikes/s5_software_gl.py
"""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "spikes" / "s5_software.json"
MARKER = "RESULT:"


def measure():
    """Child process: measure one GL backend and print JSON."""
    for var in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        os.environ.pop(var, None)
    sys.path.insert(0, str(ROOT))

    import numpy as np
    from PIL import Image

    from helper.glb import load_glb
    from helper.renderer import Renderer
    from helper.rig import Rig, load_json

    log = []
    renderer = Renderer(512, 512, 4, log=log.append)
    model = load_glb(ROOT / "assets" / "mannequin_female.glb")
    rig = Rig(model, load_json(ROOT / "config" / "joint_map.json"),
              load_json(ROOT / "config" / "joint_limits.json"))
    settings = load_json(ROOT / "config" / "settings.json")
    renderer.set_model(model)

    bones = rig.skin_matrices()
    cam = settings["camera"]
    light = settings["light"]
    mtx = settings["model_transform"]

    def stats(samples):
        samples = sorted(samples)
        return {
            "n": len(samples),
            "min": round(samples[0], 2),
            "median": round(statistics.median(samples), 2),
            "p95": round(samples[min(len(samples) - 1, int(len(samples) * 0.95))], 2),
            "max": round(samples[-1], 2),
            "fps": round(1000.0 / statistics.median(samples), 1),
        }

    # preview resolution, warm up first so shader compile is not in the numbers
    for _ in range(2):
        renderer.render(bones, cam, light, mtx)
    preview = []
    for _ in range(20):
        t = time.perf_counter()
        renderer.render(bones, cam, light, mtx)
        preview.append((time.perf_counter() - t) * 1000)

    # image correctness against the reference rendered on the Intel GPU
    renderer.resize(256, 256)
    img = renderer.render(bones, cam, light, mtx)
    ref = np.asarray(Image.open(ROOT / "tests" / "data" / "rest_reference.png").convert("RGBA"))
    mae = float(np.abs(img.astype(int) - ref.astype(int)).mean())
    alpha = (img[..., 3] > 0).mean()
    partial = ((img[..., 3] > 0) & (img[..., 3] < 255)).mean()

    # final (canvas) resolution
    renderer.resize(1400, 1800)
    for _ in range(1):
        renderer.render(bones, cam, light, mtx)
    final = []
    for _ in range(3):
        t = time.perf_counter()
        renderer.render(bones, cam, light, mtx)
        final.append((time.perf_counter() - t) * 1000)

    renderer.close()
    result = {
        "gl_renderer": renderer.gl_info.get("renderer"),
        "gl_version": renderer.gl_info.get("version"),
        "gl_vendor": renderer.gl_info.get("vendor"),
        "max_samples": renderer.gl_info.get("max_samples"),
        "software_flag": bool(renderer.software),
        "preview_ms": stats(preview),
        "final_1400x1800_ms": stats(final),
        "mae_vs_gpu_reference_256": round(mae, 3),
        "coverage_256": round(float(alpha), 3),
        "partial_alpha_fraction": round(float(partial), 3),
        "log": log,
    }
    print(MARKER + json.dumps(result))


def run_child(software: bool, tag: str):
    env = dict(os.environ)
    if software:
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["GALLIUM_DRIVER"] = "llvmpipe"
    else:
        env.pop("LIBGL_ALWAYS_SOFTWARE", None)
        env.pop("GALLIUM_DRIVER", None)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--measure"],
        env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=600,
    )
    for line in proc.stdout.splitlines():
        if line.startswith(MARKER):
            data = json.loads(line[len(MARKER):])
            data["tag"] = tag
            return data
    raise SystemExit(
        f"{tag}: measurement failed (exit {proc.returncode})\n"
        f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
    )


def main():
    if "--measure" in sys.argv:
        measure()
        return

    print("Measuring the same renderer on both GL backends...")
    hardware = run_child(False, "hardware")
    software = run_child(True, "llvmpipe")

    rows = [
        ("GL renderer", hardware["gl_renderer"], software["gl_renderer"]),
        ("GL version", hardware["gl_version"], software["gl_version"]),
        ("reports software mode", hardware["software_flag"], software["software_flag"]),
        ("preview 512² median", f"{hardware['preview_ms']['median']} ms", f"{software['preview_ms']['median']} ms"),
        ("preview 512² p95", f"{hardware['preview_ms']['p95']} ms", f"{software['preview_ms']['p95']} ms"),
        ("preview 512² max", f"{hardware['preview_ms']['max']} ms", f"{software['preview_ms']['max']} ms"),
        ("final 1400×1800 median", f"{hardware['final_1400x1800_ms']['median']} ms",
         f"{software['final_1400x1800_ms']['median']} ms"),
        ("final 1400×1800 max", f"{hardware['final_1400x1800_ms']['max']} ms",
         f"{software['final_1400x1800_ms']['max']} ms"),
        ("MAE vs GPU reference", f"{hardware['mae_vs_gpu_reference_256']}/255",
         f"{software['mae_vs_gpu_reference_256']}/255"),
    ]
    width = max(len(r[0]) for r in rows)
    print(f"\n  {'':{width}}  {'hardware':>26}  {'llvmpipe':>26}")
    for label, hw, sw in rows:
        print(f"  {label:{width}}  {str(hw):>26}  {str(sw):>26}")
    print()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "hardware": hardware,
        "software": software,
        "speed_ratio_preview": round(software["preview_ms"]["median"] /
                                     max(hardware["preview_ms"]["median"], 0.01), 2),
        "speed_ratio_final": round(software["final_1400x1800_ms"]["median"] /
                                   max(hardware["final_1400x1800_ms"]["median"], 0.01), 2),
    }, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
