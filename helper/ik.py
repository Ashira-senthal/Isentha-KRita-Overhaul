"""Two-bone IK for arms and legs.

Analytic solve in world space, converted back into the rig's per-bone Euler pose
rotations, so the rest of the app (sliders, limits, pose files) keeps working
unchanged. Only the two chain bones rotate; the hand/foot keeps its own rotation,
so finger posing is unaffected.

The bend direction (where the elbow/knee points) is preserved during a drag if the
chain is already bent, otherwise an anatomical default is used.
"""

from __future__ import annotations

import math

import numpy as np

from .rig import PoseError, as_vec3, quat_to_matrix

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

CHAIN_DEFS = {
    "arm_l": ("upperarm_l", "forearm_l", "hand_l"),
    "arm_r": ("upperarm_r", "forearm_r", "hand_r"),
    "leg_l": ("thigh_l", "calf_l", "foot_l"),
    "leg_r": ("thigh_r", "calf_r", "foot_r"),
    # torso/head: two bones each, same solver, no special casing
    "spine": ("hips", "spine_01", "spine_02"),
    "head": ("spine_03", "neck", "head"),
}
for _finger in FINGERS:
    for _side in ("l", "r"):
        CHAIN_DEFS[f"{_finger}_{_side}"] = (
            f"{_finger}_01_{_side}", f"{_finger}_02_{_side}", f"{_finger}_03_{_side}"
        )

# where the elbow/knee should point when the chain is straight
DEFAULT_POLE = {
    "arm": np.array([0.0, -1.0, -0.4]),
    "leg": np.array([0.0, 0.0, 1.0]),
    "spine": np.array([0.0, 0.0, -1.0]),
    "head": np.array([0.0, 0.0, -1.0]),
    "finger": np.array([0.0, 0.0, 1.0]),
}


def default_pole(chain: str) -> np.ndarray:
    """Bend direction used when neither the pose nor a drag supplies one."""
    head = chain.split("_")[0]
    return DEFAULT_POLE.get(head, DEFAULT_POLE["finger"])

EPS = 1e-9


def matrix_to_euler_xyz(rotation) -> np.ndarray:
    """Inverse of rig.euler_to_quat for order XYZ (q = qz*qy*qx, R = Rz Ry Rx)."""
    r = np.asarray(rotation, dtype=np.float64)
    scale = np.linalg.norm(r, axis=0, keepdims=True)
    r = r / np.maximum(scale, EPS)
    sy = float(np.clip(-r[2, 0], -1.0, 1.0))
    y = math.asin(sy)
    if abs(sy) < 1.0 - 1e-7:
        x = math.atan2(r[2, 1], r[2, 2])
        z = math.atan2(r[1, 0], r[0, 0])
    else:
        # gimbal lock: only (x - z) is defined for y = +90 (and x + z for -90)
        x = 0.0
        z = -math.atan2(r[0, 1], r[1, 1]) if sy > 0 else math.atan2(-r[0, 1], r[1, 1])
    return np.degrees([x, y, z])


def _axis_angle(axis, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _basis(first, second) -> np.ndarray:
    """Orthonormal frame: X along `first`, Z along first x second."""
    a = np.asarray(first, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), EPS)
    b = np.asarray(second, dtype=np.float64)
    b = b - a * float(np.dot(b, a))
    b = b / max(float(np.linalg.norm(b)), EPS)
    c = np.cross(a, b)
    return np.column_stack([a, b, c])


def _rotation_between(direction_from, direction_to) -> np.ndarray:
    """Shortest rotation taking one unit vector onto another."""
    a = np.asarray(direction_from, dtype=np.float64)
    b = np.asarray(direction_to, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), EPS)
    b = b / max(float(np.linalg.norm(b)), EPS)
    cos = float(np.clip(np.dot(a, b), -1.0, 1.0))
    axis = np.cross(a, b)
    sin = float(np.linalg.norm(axis))
    if sin < 1e-8:
        if cos > 0.0:
            return np.eye(3)
        # opposite directions: rotate a half turn around any perpendicular axis
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        axis = axis / np.linalg.norm(axis)
        return _axis_angle(axis, math.pi)
    axis = axis / sin
    return _axis_angle(axis, math.atan2(sin, cos))


def _closest_euler(degrees, current) -> np.ndarray:
    """Same rotation, but the Euler triple nearest the current angles.

    A rotation has several Euler representations; picking the far branch and then
    clamping produces a completely different rotation (measured: an elbow asked for
    X=-79 deg while its allowed X range is +/-30).
    """
    x, y, z = (float(v) for v in degrees)
    cur = np.asarray(current, dtype=np.float64)
    best, best_cost = None, None
    for dx in (-360.0, 0.0, 360.0):
        for dz in (-360.0, 0.0, 360.0):
            for flip in (False, True):
                if flip:
                    cand = np.array([x + 180.0 + dx, 180.0 - y, z + 180.0 + dz])
                else:
                    cand = np.array([x + dx, y, z + dz])
                cand = ((cand + 180.0) % 360.0) - 180.0
                cost = float(np.sum(np.abs(cand - cur)))
                if best_cost is None or cost < best_cost:
                    best, best_cost = cand, cost
    return best


def _hinge_axis(rig, name: str, world):
    """World-space hinge axis of a bone: its local axis with the widest limits.

    Local Y runs along the bone on this rig, so it is never a hinge: rotating about
    a bone's own axis is a twist, not a bend. Only X and Z are considered. Without
    this, widening a joint's duplicate/twist range made the solver pick the bone
    axis as the hinge and the elbow direction collapsed to an arbitrary fallback.
    """
    low, high = rig.limits.get(name, (np.zeros(3), np.zeros(3)))
    spans = np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)
    spans[1] = -1.0
    local = np.zeros(3)
    local[int(np.argmax(spans)) if spans.max() > 1e-6 else 2] = 1.0
    return _world_rotation(world, rig.canonical[name]) @ local


def _world_rotation(world, index) -> np.ndarray:
    m = np.asarray(world[index][:3, :3], dtype=np.float64)
    return m / np.maximum(np.linalg.norm(m, axis=0, keepdims=True), EPS)


def _pose_euler(rig, name: str, world_rotation: np.ndarray, world) -> np.ndarray:
    """World bone orientation -> this bone's local pose Euler (rig's XYZ order)."""
    index = rig.canonical[name]
    parent = rig.parent[index]
    parent_rotation = np.eye(3) if parent < 0 else _world_rotation(world, parent)
    rest_rotation = quat_to_matrix(rig.rest_q[index])[:3, :3]
    pose = (parent_rotation @ rest_rotation).T @ world_rotation
    # orthonormalise: long drag chains accumulate float drift otherwise
    u, _, vt = np.linalg.svd(pose)
    return _closest_euler(matrix_to_euler_xyz(u @ vt), rig.rotations.get(name, np.zeros(3)))


def solve_ik(rig, chain: str, target, pole=None) -> dict:
    """Solve `chain` so its end lands on `target`; returns what was applied.

    The target is clamped to the chain's reach, joint limits are enforced through
    ``rig.set_rotation``, and the result reports the achieved wrist/ankle position
    so callers can tell the difference between "reached" and "stretched out".
    """
    if chain not in CHAIN_DEFS:
        raise PoseError(f"unknown IK chain {chain!r}; known: {', '.join(sorted(CHAIN_DEFS))}")
    names = CHAIN_DEFS[chain]
    for name in names:
        if name not in rig.canonical:
            raise PoseError(f"IK chain {chain!r} needs joint {name!r}, which this rig does not have")

    goal = as_vec3(target, "IK target")
    world = rig.world_matrices()
    index_a, index_b, index_c = (rig.canonical[n] for n in names)
    shoulder = world[index_a][:3, 3].copy()
    elbow_now = world[index_b][:3, 3].copy()
    end_now = world[index_c][:3, 3].copy()

    upper = float(np.linalg.norm(elbow_now - shoulder))
    lower = float(np.linalg.norm(end_now - elbow_now))
    if upper < 1e-6 or lower < 1e-6:
        raise PoseError(f"IK chain {chain!r} has a degenerate bone length")

    to_goal = goal - shoulder
    distance = float(np.linalg.norm(to_goal))
    if distance < 1e-4:
        raise PoseError("IK target is inside the joint; drag further away")
    axis = to_goal / distance

    # keep the chain slightly bent: a fully straight chain has no bend direction
    limit_low = abs(upper - lower) * 1.0001 + 1e-4
    limit_high = (upper + lower) * 0.9999 - 1e-4
    reach = min(max(distance, limit_low), limit_high)
    clamped = abs(reach - distance) > 1e-9
    wrist_goal = shoulder + axis * reach

    mid_name, tip_name = names[1], names[2]
    along = (upper * upper - lower * lower + reach * reach) / (2.0 * reach)
    height = math.sqrt(max(0.0, upper * upper - along * along))

    root_index = rig.canonical[names[0]]
    mid_index = rig.canonical[mid_name]
    mid_tip_index = rig.canonical[tip_name]

    # where the elbow/knee should point: supplied pole > current bend > default
    hint = np.asarray(as_vec3(pole, "IK pole") if pole is not None
                      else (elbow_now - shoulder) - axis * np.dot(elbow_now - shoulder, axis),
                      dtype=np.float64)
    want = hint - axis * np.dot(hint, axis)
    if np.linalg.norm(want) < 1e-6:
        fallback = default_pole(chain)
        want = fallback - axis * np.dot(fallback, axis)
    if np.linalg.norm(want) < 1e-6:
        # pole lies along the limb; any perpendicular direction will do
        alt = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        want = np.cross(alt, axis)
    want = want / np.linalg.norm(want)

    def attempt(sign: float, roll: float) -> float:
        """Place both bones for one bend side and humerus roll; returns the wrist error."""
        bend_goal = want * sign
        # The elbow/knee must be at elbow_goal AND the hinge must sit in the plane
        # containing the root->tip axis and that bend direction, otherwise the
        # forearm cannot bend towards the wrist at all. Matching just the bone
        # direction leaves the roll free and the hand lands far away (measured: a
        # 0.29 m miss before this frame matching was added).
        for _ in range(3):
            world = rig.world_matrices()
            elbow_goal = shoulder + axis * along + bend_goal * height
            joint_now = world[mid_index][:3, 3]
            hinge = np.cross(axis, bend_goal) * roll
            source = _basis(joint_now - shoulder, _hinge_axis(rig, mid_name, world))
            target = _basis(elbow_goal - shoulder, hinge)
            desired = target @ source.T @ _world_rotation(world, root_index)
            rig.set_rotation(names[0], _pose_euler(rig, names[0], desired, world))
        world = rig.world_matrices()
        joint_now = world[mid_index][:3, 3]
        tip_now = world[mid_tip_index][:3, 3]
        delta = _rotation_between(tip_now - joint_now, wrist_goal - joint_now)
        desired = delta @ _world_rotation(world, mid_index)
        rig.set_rotation(mid_name, _pose_euler(rig, mid_name, desired, world))
        world = rig.world_matrices()
        return float(np.linalg.norm(world[mid_tip_index][:3, 3] - wrist_goal))

    snapshot = {k: np.array(v, dtype=np.float64, copy=True) for k, v in rig.rotations.items()}

    def restore():
        for key, value in snapshot.items():
            rig.rotations[key] = value.copy()
        rig._world_cache = None

    # A hinge has two mirror solutions for the same wrist position, but only one
    # may be inside the joint limits (the knee allows 0..-170 deg on X, so the
    # "wrong" side is straight-up forbidden). Solve both and keep the reachable one;
    # sign +1 puts the elbow/knee on the pole side, so it wins a tie.
    # The elbow can sit on either side of the root->wrist axis, and for each side
    # the humerus can be rolled 180 deg, which flips whether the elbow bends with
    # positive or negative flexion. Only one of the four combinations is inside
    # the joint limits (measured: an elbow side that needs -91 deg on a joint that
    # only flexes 0..170). Try all four and keep the best; ties prefer the pole
    # side with the natural roll.
    best_error, best_choice = None, (1.0, 1.0)
    for sign, roll in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
        restore()
        error = attempt(sign, roll)
        if best_error is None or error < best_error - 1e-6:
            best_error, best_choice = error, (sign, roll)
    restore()
    attempt(*best_choice)

    applied = {names[0]: [float(v) for v in rig.rotations[names[0]]],
               mid_name: [float(v) for v in rig.rotations[mid_name]]}

    world = rig.world_matrices()
    achieved = world[index_c][:3, 3].copy()
    mid_now = world[rig.canonical[mid_name]][:3, 3].copy()
    error = float(np.linalg.norm(achieved - wrist_goal))
    return {
        "chain": chain,
        "target": [float(v) for v in goal],
        "wrist": [float(v) for v in achieved],
        "mid": [float(v) for v in mid_now],
        "root": [float(v) for v in shoulder],
        "error": round(error, 4),
        "clamped": bool(clamped),
        "reach": round(float(np.linalg.norm(achieved - shoulder)), 3),
        "rotations": applied,
    }
