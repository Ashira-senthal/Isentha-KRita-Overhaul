#!/usr/bin/env bash
# S3 + S4 end-to-end spike inside a real Krita: layer channel/alpha order,
# canvas updates, layer reuse, undo history, drag latency, helper shutdown.
#
# Runs Krita unattended (POSEIFY_SELFTEST=1), then judges the JSON it leaves
# behind. No window interaction is needed. Exit code 0 means everything passed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT="build/krita_selftest.json"

if [ ! -e "$HOME/.local/share/krita/pykrita/mannequin3d" ]; then
    echo "Plugin is not installed. Run ./install.sh first." >&2
    exit 1
fi
if pgrep -x krita >/dev/null 2>&1; then
    echo "Krita is already running. Close it first." >&2
    exit 1
fi

TIMEOUT="${POSEIFY_KRITA_TIMEOUT:-120}"
rm -f "$OUT" build/krita_projection_bgra.raw build/helper.log
echo "Launching Krita with the selftest enabled (timeout ${TIMEOUT}s)..."
if [ -n "${LIBGL_ALWAYS_SOFTWARE:-}" ]; then
    echo "  LIBGL_ALWAYS_SOFTWARE=$LIBGL_ALWAYS_SOFTWARE — helper and Krita will be software rendered"
fi
POSEIFY_SELFTEST=1 timeout "$TIMEOUT" krita >/tmp/poseify_selftest_krita.log 2>&1 || true

if [ ! -f "$OUT" ]; then
    echo "FAIL: Krita produced no $OUT. Check /tmp/poseify_selftest_krita.log" >&2
    exit 1
fi

"$ROOT/.venv-helper/bin/python" - "$OUT" <<'PY'
import json, os, sys

data = json.load(open(sys.argv[1]))
print(f"  renderer: {data.get('gl_renderer')}" +
      ("  [SOFTWARE]" if data.get("software_rendering") else "  [hardware]"))
checks = []

def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

q = data.get("quadrants_bgra", {})
check("BGRA channel order (red)", q.get("red_opaque") == [0, 0, 255, 255], str(q.get("red_opaque")))
check("BGRA channel order (green)", q.get("green_opaque") == [0, 255, 0, 255], str(q.get("green_opaque")))
check("premultiplied alpha (50% blue)", q.get("blue_half") == [128, 0, 0, 128], str(q.get("blue_half")))
check("transparent pixels stay transparent", q.get("transparent") == [0, 0, 0, 0], str(q.get("transparent")))
check("real render reached the canvas layer", (data.get("mannequin_nonzero_alpha") or 0) > 1000,
      f"{data.get('mannequin_nonzero_alpha')} px")
check("anti-aliased edges present", (data.get("alpha_values_seen") or 0) > 2,
      f"{data.get('alpha_values_seen')} alpha levels")
check("re-render reused the same layer",
      data.get("layer_count_before") == 1 and data.get("layer_count_after") == 1,
      f"{data.get('layer_count_before')} -> {data.get('layer_count_after')}")
check("undo history not flooded", "Add Layer" in str(data.get("undo_action_text")),
      str(data.get("undo_action_text")))
check("docker displayed helper frames", bool(data.get("viewport_has_pixmap")) and (data.get("preview_frames") or 0) > 0,
      f"{data.get('preview_frames')} frames, pixmap={data.get('viewport_has_pixmap')}")
prop = data.get("proportions", {})
ratio = prop.get("height_ratio")
feet = prop.get("feet_shift_px")
check("height slider scales the render (~1.25x)", ratio is not None and 1.17 <= ratio <= 1.33,
      f"ratio {ratio}x")
check("feet stay planted when growing", feet is not None and abs(feet) <= 12,
      f"feet moved {feet} px")
ik = data.get("ik", {})
world_err = ik.get("world_error_m")
check("IK puts the hand on the requested target", world_err is not None and world_err < 0.02,
      f"error {world_err} m")
check("nearby IK target is not out of reach", ik.get("clamped") is not True,
      f"clamped={ik.get('clamped')}")
moved = ik.get("wrist_change_m")
check("screen drag actually moved the hand", moved is not None and moved > 0.02,
      f"moved {moved} m")
check("IK rotates exactly the two chain bones", ik.get("rotation_count") == 2,
      f"{ik.get('rotation_count')} bones")
check("picking finds the left hand", ik.get("pick_chain") == "arm_l", str(ik.get("pick_chain")))
screen_err = ik.get("screen_error_m")
check("screen-space IK drag reaches the cursor", screen_err is not None and screen_err < 0.05,
      f"error {screen_err} m")
steer = ik.get("steer_error_m")
check("dragging the elbow steers the bend", steer is not None and steer < 0.05,
      f"error {steer} m")
elbow_moved = ik.get("elbow_change_m")
check("elbow steering actually moved the elbow", elbow_moved is not None and elbow_moved > 0.03,
      f"moved {elbow_moved} m")
head_err = ik.get("head_error_m")
check("head chain IK reaches its target", head_err is not None and head_err < 0.02,
      f"error {head_err} m")
check("IK-posed figure renders to the canvas", (ik.get("silhouette_px") or 0) > 1000,
      f"{ik.get('silhouette_px')} px")
max_median = float(os.environ.get("POSEIFY_MAX_MEDIAN_MS", "60"))
lat = data.get("latency_ms", {})
check("drag latency within budget", bool(lat) and lat.get("median", 9999) < max_median,
      f"median {lat.get('median')} ms, p95 {lat.get('p95')} ms (budget {max_median:g} ms)"
      if lat else "not measured")

failed = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
if data.get("error"):
    print("  selftest error:", data["error"])
print()
print(f"S3/S4 RESULT: {'PASS' if not failed else 'FAIL'} ({len(checks) - len(failed)}/{len(checks)})")
sys.exit(1 if failed or data.get("error") else 0)
PY
rc=$?
# the helper may still be shutting down right after Krita exits: give it 3 s
for _ in 1 2 3 4 5 6; do
    pgrep -f "helper.server" >/dev/null 2>&1 || break
    sleep 0.5
done
if pgrep -f "helper.server" >/dev/null 2>&1; then
    echo "FAIL: an orphan helper process is still running" >&2
    exit 1
fi
echo "no orphan helper process"
exit $rc
