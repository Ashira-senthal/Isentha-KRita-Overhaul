"""Skeleton, FK, joint limits, mirroring and finger presets.

Pose convention (documented in docs/USAGE.md)
---------------------------------------------
* A pose stores **Euler angles in degrees** per canonical joint, as
  ``[x, y, z]``, plus an optional ``translation`` for the hips.
* Internally every joint is a quaternion. The Euler triple is converted with
  the order **XYZ extrinsic**: ``q = qz * qy * qx``. This is fixed and it is
  what the UI sliders show; the quaternion is what actually drives FK, so
  interpolated or dragged values never hit gimbal lock in the maths. (Euler
  display can still be ambiguous near +/-90 deg on Y; that is a display
  property, not a skinning artefact.)
* The rotation is applied **in the bone's own rest frame**:
  ``local = T(rest_t + pose_t) * R_rest * R_pose * S_rest``.
  So ``x`` rotates about the bone's local X axis, etc. For this Mixamo-style
  rig the bone Y axis runs along the bone, which makes local X the natural
  hinge for knees/elbows (verified numerically in tests/test_rig.py).
* glTF quaternions are (x, y, z, w); pyglm's are (w, x, y, z). Conversion
  happens only at this boundary.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pyglm import glm

from .glb import Model


class PoseError(Exception):
    """Invalid pose input; message is safe to show to the user."""


def euler_to_quat(deg, order: str = "XYZ") -> np.ndarray:
    """Euler degrees -> quaternion (w, x, y, z). Extrinsic order XYZ by default."""
    e = as_vec3(deg, "euler rotation")
    x, y, z = (math.radians(float(v)) for v in e)
    if order != "XYZ":
        raise PoseError(f"unsupported euler order {order!r}")
    qx = glm.angleAxis(x, glm.vec3(1, 0, 0))
    qy = glm.angleAxis(y, glm.vec3(0, 1, 0))
    qz = glm.angleAxis(z, glm.vec3(0, 0, 1))
    q = qz * qy * qx
    q = glm.normalize(q)
    return np.array([q.w, q.x, q.y, q.z], dtype=np.float64)


def as_vec3(value, label: str) -> np.ndarray:
    """Convert to a finite (3,) float array or raise PoseError (never ValueError)."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PoseError(f"{label} must be 3 numbers, got {value!r}") from exc
    if arr.shape != (3,):
        raise PoseError(f"{label} must be 3 numbers, got {value!r}")
    if not np.all(np.isfinite(arr)):
        raise PoseError(f"{label} contains NaN or infinity: {value!r}")
    return arr


def quat_mul(a, b):
    return glm.normalize(glm.quat(a[0], a[1], a[2], a[3]) * glm.quat(b[0], b[1], b[2], b[3]))


def quat_to_matrix(q) -> np.ndarray:
    m = glm.mat4_cast(glm.quat(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    return np.array([[m[c][r] for c in range(4)] for r in range(4)], dtype=np.float64)


def trs_matrix(translation, quat_wxyz, scale=None) -> np.ndarray:
    m = quat_to_matrix(quat_wxyz)
    if scale is not None:
        m[:3, :3] = m[:3, :3] * np.asarray(scale, dtype=np.float64)
    m[:3, 3] = np.asarray(translation, dtype=np.float64)
    return m


def decompose(m: np.ndarray):
    """4x4 -> (translation, quat wxyz, scale). Scale is positive and uniform-ish."""
    t = m[:3, 3].copy()
    basis = m[:3, :3]
    sx = np.linalg.norm(basis[:, 0])
    sy = np.linalg.norm(basis[:, 1])
    sz = np.linalg.norm(basis[:, 2])
    scale = np.array([sx, sy, sz])
    rot = basis / np.where(scale == 0, 1, scale)
    mat = glm.mat3(*[float(v) for v in rot.flatten("F")])
    q = glm.quat_cast(mat)
    q = glm.normalize(q)
    return t, np.array([q.w, q.x, q.y, q.z]), scale


# Body-proportion drivers.
#
# A bone's local scale propagates to every descendant, so scaling the same axis at
# several bones in one chain compounds geometrically (measured: scaling hips+spine+
# legs by 1.2 produced a 3.02 m figure instead of 2.10 m). Each factor is therefore
# applied at exactly ONE joint per chain:
#   height      -> hips Y   (vertical scale of the whole figure)
#   limb_length -> thigh and upperarm Y (legs and arms lengthen linearly)
#   bulk        -> hips X/Z (wider body; everything hangs off the hips)
# Bone local Y is the bone axis for every limb and spine bone on this rig.
PROPORTION_LIMB_Y = {"thigh_l", "thigh_r", "upperarm_l", "upperarm_r"}
PROPORTION_HEIGHT_Y = {"hips"}
PROPORTION_BULK_XZ = {"hips"}
DEFAULT_PROPORTIONS = {"height": 1.0, "limb_length": 1.0, "bulk": 1.0}


class Rig:
    """FK over one loaded Model plus a canonical joint map."""

    def __init__(self, model: Model, joint_map: dict, limits: dict | None = None):
        self.model = model
        self.rest_t: list[np.ndarray] = []
        self.rest_q: list[np.ndarray] = []
        self.rest_s: list[np.ndarray] = []
        for m in model.local_rest:
            t, q, s = decompose(m)
            self.rest_t.append(t)
            self.rest_q.append(q)
            self.rest_s.append(s)
        self.parent = list(model.parent)

        self.canonical: dict[str, int] = {}
        glb_names = {name: i for i, name in enumerate(model.joint_names)}
        bones = joint_map.get("bones", {})
        if not bones:
            raise PoseError("joint map has no 'bones' entries")
        for canon, glb_name in bones.items():
            if glb_name not in glb_names:
                raise PoseError(
                    f"joint map maps '{canon}' to '{glb_name}', which is not a bone in the model. "
                    f"Available bones: {', '.join(model.joint_names)}"
                )
            self.canonical[canon] = glb_names[glb_name]
        if len(set(self.canonical.values())) != len(self.canonical):
            raise PoseError("joint map maps two canonical joints to the same bone")

        self.order = [(joint_map.get("euler_order") or "XYZ")]
        self.limits = self._parse_limits(limits or {})
        self.mirror_pairs = [tuple(p) for p in joint_map.get("mirror_pairs", [])]
        self.finger_chains: dict[str, list[str]] = joint_map.get("finger_chains", {})

        self.rotations: dict[str, np.ndarray] = {c: np.zeros(3) for c in self.canonical}
        self.translations: dict[str, np.ndarray] = {c: np.zeros(3) for c in self.canonical}
        self.proportions: dict[str, float] = dict(DEFAULT_PROPORTIONS)
        self._ground_fix = 0.0

        # topological order: parents before children
        self._topo: list[int] = []
        seen = set()

        def visit(i: int):
            if i in seen:
                return
            p = self.parent[i]
            if p >= 0:
                visit(p)
            seen.add(i)
            self._topo.append(i)

        for i in range(model.joint_count):
            visit(i)

        self._world_cache: np.ndarray | None = None
        # toe height in the default rest pose; proportions keep the feet planted here
        self._base_toe_y = self._lowest_toe_y()

    # ------------------------------------------------------------ proportions
    def _proportion_scale(self, canon: str | None) -> np.ndarray:
        if canon is None:
            return np.ones(3)
        p = self.proportions
        y = 1.0
        if canon in PROPORTION_HEIGHT_Y:
            y *= p["height"]
        if canon in PROPORTION_LIMB_Y:
            y *= p["limb_length"]
        xz = p["bulk"] if canon in PROPORTION_BULK_XZ else 1.0
        return np.array([xz, y, xz])

    def _lowest_toe_y(self) -> float:
        """Lowest toe-base height for the current proportions (pose ignored)."""
        saved_rot = {k: v.copy() for k, v in self.rotations.items()}
        saved_tra = {k: v.copy() for k, v in self.translations.items()}
        saved_fix = self._ground_fix
        try:
            for k in self.rotations:
                self.rotations[k] = np.zeros(3)
                self.translations[k] = np.zeros(3)
            self._ground_fix = 0.0
            self._world_cache = None
            world = self.world_matrices()
            toes = [world[self.canonical[n]][1, 3]
                    for n in ("toe_l", "toe_r") if n in self.canonical]
            return float(min(toes)) if toes else 0.0
        finally:
            self.rotations = saved_rot
            self.translations = saved_tra
            self._ground_fix = saved_fix
            self._world_cache = None

    def set_proportions(self, update: dict, bounds: dict | None = None) -> None:
        """Set proportion factors (1.0 = original model).

        Lengthening the legs would push the feet through the floor, so the hips are
        lifted by the amount the rest-pose toes dropped. That offset is NOT stored in
        the hips translation, so the hips sliders keep their own meaning.
        """
        if not isinstance(update, dict):
            raise PoseError("proportions must be an object")
        unknown = set(update) - set(DEFAULT_PROPORTIONS)
        if unknown:
            raise PoseError(
                f"unknown proportion(s): {', '.join(sorted(unknown))}; "
                f"known: {', '.join(sorted(DEFAULT_PROPORTIONS))}"
            )
        candidate = dict(self.proportions)
        for name, value in update.items():
            try:
                v = float(value)
            except (TypeError, ValueError) as exc:
                raise PoseError(f"proportion '{name}' must be a number") from exc
            if not np.isfinite(v):
                raise PoseError(f"proportion '{name}' contains NaN/inf")
            lo, hi = 0.5, 2.0
            if bounds and name in bounds:
                lo = float(bounds[name].get("min", lo))
                hi = float(bounds[name].get("max", hi))
            if not lo <= v <= hi:
                raise PoseError(f"proportion '{name}' must be between {lo} and {hi} (got {v})")
            candidate[name] = v
        self.proportions = candidate
        self._world_cache = None
        self._ground_fix = self._base_toe_y - self._lowest_toe_y()
        self._world_cache = None

    # ------------------------------------------------------------------ limits
    def _parse_limits(self, limits: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        default = limits.get("default", {"min": [-180, -180, -180], "max": [180, 180, 180]})
        out = {}
        for canon in self.canonical:
            spec = limits.get("joints", {}).get(canon, default)
            lo = np.array(spec.get("min", default["min"]), dtype=np.float64)
            hi = np.array(spec.get("max", default["max"]), dtype=np.float64)
            if lo.shape != (3,) or hi.shape != (3,):
                raise PoseError(f"limits for '{canon}' must be 3 numbers for min and max")
            if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                raise PoseError(f"limits for '{canon}' contain NaN/inf")
            if np.any(lo > hi):
                raise PoseError(f"limits for '{canon}' have min > max on some axis")
            out[canon] = (lo, hi)
        return out

    def clamp(self, name: str, euler) -> np.ndarray:
        if name not in self.limits:
            raise PoseError(f"unknown joint '{name}'")
        lo, hi = self.limits[name]
        e = as_vec3(euler, f"rotation for '{name}'")
        return np.clip(e, lo, hi)

    # ------------------------------------------------------------------- state
    def set_rotation(self, name: str, euler) -> None:
        self.rotations[name] = self.clamp(name, euler)
        self._world_cache = None

    def set_translation(self, name: str, vec) -> None:
        if name not in self.canonical:
            raise PoseError(f"unknown joint '{name}'")
        v = as_vec3(vec, f"translation for '{name}'")
        if np.max(np.abs(v)) > 5.0:
            raise PoseError(
                f"translation for '{name}' is unreasonably large ({np.max(np.abs(v)):.2f} m)"
            )
        self.translations[name] = v
        self._world_cache = None

    def set_pose(self, joints: dict) -> None:
        """Apply a {canonical: {rotation:[x,y,z], translation:[x,y,z]}} mapping."""
        if not isinstance(joints, dict):
            raise PoseError("'joints' must be an object")
        # validate everything first so a bad entry cannot leave a half-applied pose
        staged_rot, staged_tra = {}, {}
        for name, spec in joints.items():
            if name not in self.canonical:
                raise PoseError(f"unknown joint '{name}'")
            if isinstance(spec, (list, tuple)):
                spec = {"rotation": list(spec)}
            if not isinstance(spec, dict):
                raise PoseError(f"pose entry for '{name}' must be an object or a 3-list")
            if "rotation" in spec:
                staged_rot[name] = self.clamp(name, spec["rotation"])
            if "translation" in spec:
                v = as_vec3(spec["translation"], f"translation for '{name}'")
                if np.max(np.abs(v)) > 5.0:
                    raise PoseError(f"translation for '{name}' is too large")
                staged_tra[name] = v
        for name, e in staged_rot.items():
            self.rotations[name] = e
        for name, v in staged_tra.items():
            self.translations[name] = v
        self._world_cache = None

    def reset(self) -> None:
        for k in self.rotations:
            self.rotations[k] = np.zeros(3)
            self.translations[k] = np.zeros(3)
        self._world_cache = None

    def apply_preset(self, preset: dict) -> list[str]:
        """Apply a finger preset (see config/finger_presets.json) to both hands.

        Preset values are canonical local Euler triples; the same numbers are used
        for both hands because the curl axis (+X) is not mirrored by the rig.
        Returns the list of joints that were set, so the UI can refresh them.
        """
        fingers = preset.get("fingers")
        if not isinstance(fingers, dict):
            raise PoseError("finger preset has no 'fingers' object")
        touched: list[str] = []
        for chain, values in fingers.items():
            if len(values) != 3:
                raise PoseError(f"finger preset chain '{chain}' must list 3 joints")
            for idx, euler in enumerate(values):
                for side in ("l", "r"):
                    name = f"{chain}_{idx + 1:02d}_{side}"
                    if name in self.canonical:
                        self.set_rotation(name, euler)
                        touched.append(name)
        return touched

    # --------------------------------------------------------------------- FK
    def world_matrices(self) -> np.ndarray:
        if self._world_cache is not None:
            return self._world_cache
        n = self.model.joint_count
        world = np.zeros((n, 4, 4), dtype=np.float64)
        canon_by_index = {v: k for k, v in self.canonical.items()}
        for i in self._topo:
            canon = canon_by_index.get(i)
            t = self.rest_t[i].copy()
            q = self.rest_q[i]
            scale = self.rest_s[i]
            if canon is not None:
                t = t + self.translations[canon]
                # pose rotation is applied inside the bone's own rest frame
                q = quat_mul(q, euler_to_quat(self.rotations[canon], self.order[0]))
                factor = self._proportion_scale(canon)
                if not np.allclose(factor, 1.0):
                    scale = scale * factor
            if canon == "hips" and self._ground_fix:
                t = t + np.array([0.0, self._ground_fix, 0.0])
            local = trs_matrix(t, q, scale)
            p = self.parent[i]
            world[i] = local if p < 0 else world[p] @ local
        self._world_cache = world
        return world

    def skin_matrices(self) -> np.ndarray:
        """Matrices for GLSL: inverse(mesh_world) * world * inverseBind."""
        world = self.world_matrices()
        inv_mesh = np.linalg.inv(self.model.mesh_world)
        return inv_mesh[None, :, :] @ world @ self.model.ibm

    def joint_world_positions(self) -> dict[str, np.ndarray]:
        world = self.world_matrices()
        out = {}
        for canon, idx in self.canonical.items():
            out[canon] = world[idx][:3, 3].copy()
        return out

    # ------------------------------------------------------------------ mirror
    def mirror(self, from_side: str | None = None) -> None:
        """Mirror a pose across the model's sagittal plane.

        Bone names decide sides (never the sign of X, that flips per model).
        A rotation in local bone space mirrors as q=(w,x,y,z) -> (w,x,-y,-z)
        *and* the mirrored bone's rest frame is itself mirrored, which is why
        the L/R bones are not simply copies. This is validated numerically in
        tests/test_rig.py by mirroring a known pose and comparing world-space
        joint positions of the two sides.
        """
        if from_side not in ("l", "r"):
            from_side = "l"
        src, dst = from_side, ("r" if from_side == "l" else "l")
        pairs = [(a, b) for a, b in self.mirror_pairs if a.endswith(f"_{src}") or b.endswith(f"_{src}")]
        for a, b in pairs:
            if a.endswith(f"_{src}"):
                s, d = a, b
            else:
                s, d = b, a
            if s not in self.canonical or d not in self.canonical:
                continue
            e = self.rotations[s]
            self.rotations[d] = self._mirror_euler(e)
            if s in self.translations and np.any(self.translations[s]):
                t = self.translations[s].copy()
                t[0] = -t[0]
                self.translations[d] = t
        # centre-line joints are mirrored onto themselves
        for centre in ("hips", "spine_01", "spine_02", "spine_03", "neck", "head"):
            if centre in self.rotations:
                self.rotations[centre] = self._mirror_euler(self.rotations[centre])
                t = self.translations[centre]
                t[0] = -t[0]
        self._world_cache = None

    @staticmethod
    def _mirror_euler(e: np.ndarray) -> np.ndarray:
        # Reflection about the X=0 plane negates rotation about Y and Z and
        # leaves X alone (right-hand rule). Verified in tests.
        return np.array([e[0], -e[1], -e[2]], dtype=np.float64)

    # ------------------------------------------------------------- pose files
    def pose_dict(self) -> dict:
        return {
            "format": "poseify-pose",
            "version": 1,
            "euler_order": self.order[0],
            "units": "degrees",
            "joints": {
                name: {
                    "rotation": [round(float(v), 6) for v in self.rotations[name]],
                    "translation": [round(float(v), 6) for v in self.translations[name]],
                }
                for name in self.canonical
            },
        }

    def load_pose_dict(self, data: dict) -> None:
        if not isinstance(data, dict) or "joints" not in data:
            raise PoseError("pose file has no 'joints' object")
        fmt = data.get("format")
        if fmt not in (None, "poseify-pose"):
            raise PoseError(f"unrecognised pose format {fmt!r}")
        version = data.get("version", 1)
        if version != 1:
            raise PoseError(f"unsupported pose version {version}")
        order = data.get("euler_order")
        if order not in (None, "XYZ"):
            raise PoseError(f"pose uses euler order {order!r}; this build only understands XYZ")
        self.reset()
        self.set_pose(data["joints"])


def load_json(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise PoseError(f"config file not found: {p}")
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        raise PoseError(f"{p}: invalid JSON: {exc}") from exc


def save_pose(rig: Rig, path: str | Path) -> None:
    Path(path).write_text(json.dumps(rig.pose_dict(), indent=2))
