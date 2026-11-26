"""IK gate: two-bone solve, limits, unreachable targets, projection/picking."""

import numpy as np
import pytest

from helper.ik import CHAIN_DEFS, matrix_to_euler_xyz, solve_ik
from helper.rig import PoseError, euler_to_quat, quat_to_matrix


def tip(rig, chain):
    return rig.joint_world_positions()[CHAIN_DEFS[chain][2]]


def test_euler_extraction_matches_the_rig_convention():
    """matrix_to_euler_xyz must be the inverse of euler_to_quat (pyglm is float32)."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        deg = rng.uniform(-175, 175, 3)
        rotation = quat_to_matrix(euler_to_quat(deg))[:3, :3]
        back = matrix_to_euler_xyz(rotation)
        rebuilt = quat_to_matrix(euler_to_quat(back))[:3, :3]
        assert np.allclose(rotation, rebuilt, atol=1e-4), f"failed for {deg}"


def test_ik_noop_when_target_is_the_current_hand(rig):
    start = tip(rig, "arm_l").copy()
    result = solve_ik(rig, "arm_l", start)
    assert result["error"] < 5e-3, result
    assert np.linalg.norm(tip(rig, "arm_l") - start) < 5e-3


def test_arm_reaches_a_nearby_target(rig):
    shoulder = rig.joint_world_positions()["upperarm_l"]
    hand = tip(rig, "arm_l")
    target = shoulder + (hand - shoulder) * 0.72 + np.array([0.0, 0.06, 0.0])
    result = solve_ik(rig, "arm_l", target)
    assert result["clamped"] is False
    assert result["error"] < 5e-3, result
    assert np.linalg.norm(tip(rig, "arm_l") - target) < 5e-3


def test_leg_reaches_a_forward_target(rig):
    hip = rig.joint_world_positions()["thigh_l"]
    foot = tip(rig, "leg_l")
    target = hip + (foot - hip) * 0.85 + np.array([0.0, 0.0, 0.12])
    result = solve_ik(rig, "leg_l", target)
    assert result["clamped"] is False
    assert result["error"] < 8e-3, result


def test_unreachable_target_straightens_instead_of_breaking(rig):
    world = rig.joint_world_positions()
    shoulder = world["upperarm_l"]
    reach = (np.linalg.norm(world["forearm_l"] - shoulder)
             + np.linalg.norm(world["hand_l"] - world["forearm_l"]))
    result = solve_ik(rig, "arm_l", shoulder + np.array([2.0, 0.0, 0.0]))
    assert result["clamped"] is True
    assert abs(result["reach"] - reach) < 0.01, result
    assert np.all(np.isfinite(result["wrist"]))
    # the arm is still intact: the hand is at full reach, no NaN rotations
    assert np.all(np.isfinite(rig.rotations["upperarm_l"]))
    assert np.all(np.isfinite(rig.rotations["forearm_l"]))


def test_ik_respects_joint_limits(rig):
    shoulder = rig.joint_world_positions()["upperarm_l"]
    solve_ik(rig, "arm_l", shoulder + (tip(rig, "arm_l") - shoulder) * 0.5)
    for name in ("upperarm_l", "forearm_l"):
        low, high = rig.limits[name]
        assert np.all(rig.rotations[name] >= low - 1e-9), f"{name} below its limit"
        assert np.all(rig.rotations[name] <= high + 1e-9), f"{name} above its limit"


def test_ik_only_touches_the_chain(rig):
    hand_before = rig.rotations["hand_l"].copy()
    other_before = rig.rotations["upperarm_r"].copy()
    solve_ik(rig, "arm_l", tip(rig, "arm_l") + np.array([0.05, 0.05, 0.05]))
    assert np.array_equal(rig.rotations["hand_l"], hand_before)
    assert np.array_equal(rig.rotations["upperarm_r"], other_before)


def test_ik_rejects_bad_input(rig):
    with pytest.raises(PoseError):
        solve_ik(rig, "tail", [0.0, 1.0, 0.0])
    with pytest.raises(PoseError):
        solve_ik(rig, "arm_l", [np.nan, 0.0, 0.0])
    with pytest.raises(PoseError):
        solve_ik(rig, "arm_l", [0.0, 0.0])          # not 3 numbers
    shoulder = rig.joint_world_positions()["upperarm_l"]
    with pytest.raises(PoseError):
        solve_ik(rig, "arm_l", shoulder)            # target on the joint


def test_pole_steers_the_elbow(rig):
    """Dragging the elbow must swing the bend plane, not just the wrist."""
    world = rig.joint_world_positions()
    shoulder = world["upperarm_l"]
    hand = world["hand_l"]
    target = shoulder + (hand - shoulder) * 0.7
    up = solve_ik(rig, "arm_l", target, pole=shoulder + np.array([0.0, 1.0, 0.0]))
    elbow_up = np.array(up["mid"])
    side = solve_ik(rig, "arm_l", target, pole=shoulder + np.array([0.0, 0.0, 1.0]))
    elbow_side = np.array(side["mid"])
    assert up["error"] < 5e-3 and side["error"] < 5e-3, (up["error"], side["error"])
    assert np.linalg.norm(elbow_up - elbow_side) > 0.03, "the pole did not move the elbow"


def test_ball_joints_travel_the_full_180(rig):
    """Shoulders/hips/spine/etc. are no longer blocked halfway; hinges stay hinges."""
    for name in ("upperarm_l", "upperarm_r", "hips", "spine_01", "spine_02",
                 "spine_03", "neck", "head", "hand_l", "thigh_l", "thigh_r"):
        low, high = rig.limits[name]
        assert np.all(low <= -179.0) and np.all(high >= 179.0), name
    rig.set_rotation("upperarm_l", [179.0, -179.0, 180.0])
    assert np.allclose(rig.rotations["upperarm_l"], [179.0, -179.0, 180.0])
    # hinges still refuse to hyperextend
    low, high = rig.limits["calf_l"]
    assert -175.0 <= low[0] <= -160.0 and high[0] <= 0.0
    low, high = rig.limits["forearm_r"]
    assert low[2] <= -165.0 and high[2] <= 5.0
    rig.set_rotation("calf_l", [40.0, 0.0, 0.0])
    assert rig.rotations["calf_l"][0] <= 0.0


def test_spine_and_head_chains_are_solvable(rig):
    positions = rig.joint_world_positions()
    spine_target = positions["hips"] + (positions["spine_02"] - positions["hips"]) * 0.8
    spine_target = spine_target + np.array([0.0, 0.0, -0.03])
    spine = solve_ik(rig, "spine", spine_target)
    assert spine["error"] < 0.02, spine
    head_target = positions["spine_03"] + (positions["head"] - positions["spine_03"]) * 0.65
    head = solve_ik(rig, "head", head_target)
    assert head["error"] < 0.02, head


def test_finger_chain_exists_and_only_moves_that_finger(rig):
    assert "index_l" in CHAIN_DEFS
    untouched = {n: rig.rotations[n].copy() for n in ("middle_01_l", "hand_l")}
    result = solve_ik(rig, "index_l", rig.joint_world_positions()["index_03_l"])
    assert result["error"] < 5e-3, result
    for name, before in untouched.items():
        assert np.array_equal(rig.rotations[name], before), name


def test_hinge_axis_never_uses_the_bone_twist_axis(rig):
    """Widened limits must not make the solver treat the bone's own Y as a hinge."""
    from helper.ik import _hinge_axis

    world = rig.world_matrices()
    for name in ("forearm_l", "forearm_r", "calf_l", "neck", "spine_01", "index_02_l"):
        axis = _hinge_axis(rig, name, world)
        bone = world[rig.canonical[name]][:3, 1]
        bone = bone / np.linalg.norm(bone)
        assert abs(float(np.dot(axis, bone))) < 0.2, name


def test_projection_and_screen_ray_agree(settings, rig):
    from helper.renderer import Renderer

    renderer = Renderer(256, 256, 4)
    try:
        renderer.set_model(rig.model)
        point = rig.joint_world_positions()["hand_l"]
        ndc = renderer.project_points([point], settings["camera"])[0]
        assert ndc is not None
        origin, direction = renderer.screen_ray(ndc[0], ndc[1], settings["camera"])
        offset = point - origin
        offset = offset - direction * np.dot(offset, direction)
        assert np.linalg.norm(offset) < 5e-3, "the picked point is not on its own ray"
    finally:
        renderer.close()
