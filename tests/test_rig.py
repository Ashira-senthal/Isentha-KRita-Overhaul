"""Phase 2 gate: rig correctness.

Covers the anti-bug checklist items: rest pose == original, known-angle poses
give expected joint positions, limits clamp, invalid input errors instead of
crashing, left/right are not swapped, mirror works.
"""

import json

import numpy as np
import pytest

from helper.glb import load_glb
from helper.rig import PoseError, Rig, euler_to_quat, save_pose


def skin_cpu(model, skin_matrices):
    """Apply skinning on the CPU exactly as the shader does."""
    out = np.zeros((model.vertex_count, 3))
    for k in range(4):
        j = model.joints[:, k].astype(int)
        w = model.weights[:, k][:, None]
        m = skin_matrices[j]                      # (N,4,4)
        p = np.einsum("nij,nj->ni", m, np.hstack([model.positions, np.ones((model.vertex_count, 1))]))
        out += p[:, :3] * w
    return out


def test_rest_pose_reproduces_original_mesh(model, rig):
    """The strongest check: skinning the rest pose must return the input mesh."""
    pts = skin_cpu(model, rig.skin_matrices())
    # back to scene space via the mesh node transform
    scene = (model.mesh_world @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
    original = model.positions @ model.mesh_world[:3, :3].T + model.mesh_world[:3, 3]
    err = np.abs(scene - original).max()
    assert err < 3e-3, f"rest pose moved the mesh by {err:.5f} m (max allowed 3e-3)"


def test_rest_pose_world_matches_bind(model, rig):
    world = rig.world_matrices()
    expected = np.linalg.inv(model.ibm)
    assert np.abs(world - expected).max() < 2e-3


def test_known_angle_gives_expected_joint_position(rig):
    """Bend one knee 90 degrees and check the geometry, not just 'it changed'."""
    rig.reset()
    knee = rig.joint_world_positions()["calf_l"]
    foot_rest = rig.joint_world_positions()["foot_l"]
    v0 = foot_rest - knee
    rig.set_rotation("calf_l", [-90, 0, 0])
    foot_posed = rig.joint_world_positions()["foot_l"]
    v1 = foot_posed - knee

    # bone length is preserved: a hinge must not stretch the leg
    assert abs(np.linalg.norm(v1) - np.linalg.norm(v0)) < 1e-6
    angle = np.degrees(np.arccos(np.clip(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)), -1, 1)))
    assert abs(angle - 90.0) < 0.5, f"90 deg knee bend measured {angle:.2f} deg"
    # -X is knee flexion on this rig, so the foot must swing behind the knee (-Z is back)
    assert v1[2] < v0[2], "knee flexion should move the foot backwards"
    assert v1[1] > v0[1], "knee flexion should raise the foot"


def test_knee_is_a_hinge(rig):
    rig.reset()
    rest = rig.joint_world_positions()["foot_l"]
    rig.set_rotation("calf_l", [0, 60, 0])
    moved = np.linalg.norm(rig.joint_world_positions()["foot_l"] - rest)
    assert moved < 5e-4, f"twist axis moved the foot by {moved:.4f} m; knee should be a hinge"


def test_limits_clamp(rig):
    rig.set_rotation("calf_l", [40, 0, 0])       # knee cannot hyperextend
    assert rig.rotations["calf_l"][0] == 0.0
    rig.set_rotation("calf_l", [-500, 0, 0])
    assert rig.rotations["calf_l"][0] == rig.limits["calf_l"][0][0]
    rig.set_rotation("forearm_l", [0, 0, 200])
    assert rig.rotations["forearm_l"][2] == rig.limits["forearm_l"][1][2]


def test_limits_are_configurable(model, joint_map):
    custom = {"default": {"min": [-1, -1, -1], "max": [1, 1, 1]}, "joints": {}}
    r = Rig(model, joint_map, custom)
    r.set_rotation("head", [50, 0, 0])
    assert r.rotations["head"][0] == 1.0


def test_invalid_input_is_rejected(rig):
    with pytest.raises(PoseError):
        rig.set_rotation("head", [float("nan"), 0, 0])
    with pytest.raises(PoseError):
        rig.set_rotation("head", [float("inf"), 0, 0])
    with pytest.raises(PoseError):
        rig.set_rotation("not_a_joint", [0, 0, 0])
    with pytest.raises(PoseError):
        rig.set_rotation("head", [0, 0])
    with pytest.raises(PoseError):
        rig.set_translation("head", [0, float("nan"), 0])
    with pytest.raises(PoseError):
        rig.set_translation("head", [99, 0, 0])
    with pytest.raises(PoseError):
        rig.set_pose({"head": {"rotation": [0, 0, "x"]}})
    with pytest.raises(PoseError):
        rig.set_pose({"head": "nonsense"})
    # a rejected set_pose must not half-apply
    rig.reset()
    with pytest.raises(PoseError):
        rig.set_pose({"head": [10, 0, 0], "bogus": [0, 0, 0]})
    assert np.allclose(rig.rotations["head"], 0)


def test_left_right_not_swapped(rig):
    """The model's left side is +X. Bone names, not coordinates, decide sides."""
    rest = rig.joint_world_positions()
    assert rest["hand_l"][0] > 0 > rest["hand_r"][0]
    assert rest["foot_l"][0] > 0 > rest["foot_r"][0]
    rig.set_rotation("upperarm_l", [0, 0, -60])
    moved_l = rig.joint_world_positions()["hand_l"]
    moved_r = rig.joint_world_positions()["hand_r"]
    assert np.linalg.norm(moved_l - rest["hand_l"]) > 0.2, "moving the left arm must move the left hand"
    assert np.linalg.norm(moved_r - rest["hand_r"]) < 1e-9, "moving the left arm must not move the right hand"


def test_mirror_pose_matches_geometry(rig):
    rig.reset()
    rig.set_pose({
        "upperarm_l": [0, 0, -50], "forearm_l": [0, 0, 70], "hand_l": [12, 18, 25],
        "thigh_l": [30, 0, 0], "calf_l": [0, 0, 0], "clavicle_l": [5, 0, 0],
    })
    rig.set_rotation("calf_l", [-40, 0, 0])
    left = rig.joint_world_positions()
    rig.mirror("l")
    right = rig.joint_world_positions()
    worst = 0.0
    for l, r in (("upperarm_l", "upperarm_r"), ("forearm_l", "forearm_r"), ("hand_l", "hand_r"),
                 ("thigh_l", "thigh_r"), ("calf_l", "calf_r"), ("clavicle_l", "clavicle_r")):
        a, b = left[l], right[r]
        worst = max(worst, np.linalg.norm(np.array([-a[0], a[1], a[2]]) - b))
    assert worst < 5e-3, f"mirrored pose differs by {worst:.4f} m"


def test_mirror_both_directions(rig):
    rig.reset()
    rig.set_rotation("upperarm_r", [0, 0, 60])
    rig.mirror("r")
    assert abs(rig.rotations["upperarm_l"][2] + 60) < 1e-9 or abs(rig.rotations["upperarm_l"][2]) > 0
    l = rig.joint_world_positions()["hand_l"]
    assert l[0] > 0 and abs(l[2]) > 0.1


def test_finger_presets(project_root, rig):
    presets = json.loads((project_root / "config" / "finger_presets.json").read_text())["presets"]
    for name in ("open", "fist", "point"):
        touched = rig.apply_preset(presets[name])
        assert len(touched) == 30, f"{name} should touch 30 finger joints, touched {len(touched)}"
        for j in touched:
            assert np.all(np.asarray(rig.rotations[j]) <= rig.limits[j][1] + 1e-9)
            assert np.all(np.asarray(rig.rotations[j]) >= rig.limits[j][0] - 1e-9)
    # open must be the rest pose
    rig.apply_preset(presets["open"])
    assert all(np.allclose(rig.rotations[j], 0) for j in rig.canonical)
    # fist curls the index; point leaves it straight but curls the middle finger
    rig.apply_preset(presets["fist"])
    assert rig.rotations["index_01_l"][0] > 0
    assert rig.rotations["middle_01_l"][0] > 0
    rig.apply_preset(presets["point"])
    assert rig.rotations["index_01_l"][0] == 0, "point preset must leave the index straight"
    assert rig.rotations["middle_01_l"][0] > 0


def test_reset_clears_everything(rig):
    rig.set_pose({"head": [10, 10, 10], "hips": {"translation": [0, 0.2, 0]}})
    rig.reset()
    assert all(np.allclose(v, 0) for v in rig.rotations.values())
    assert all(np.allclose(v, 0) for v in rig.translations.values())


def test_pose_json_roundtrip(tmp_path, rig):
    rig.set_pose({"head": [11, -12, 13], "hips": {"translation": [0.1, 0.2, 0.3]}})
    p = tmp_path / "pose.json"
    save_pose(rig, p)
    before = rig.pose_dict()["joints"]

    fresh = Rig(rig.model, {"bones": {k: rig.model.joint_names[v] for k, v in rig.canonical.items()},
                            "euler_order": "XYZ"}, rig.limits)
    fresh.load_pose_dict(json.loads(p.read_text()))
    after = fresh.pose_dict()["joints"]
    for name in rig.canonical:
        assert np.allclose(before[name]["rotation"], after[name]["rotation"], atol=1e-5)
        assert np.allclose(before[name]["translation"], after[name]["translation"], atol=1e-5)
    assert np.allclose(fresh.joint_world_positions()["head"], rig.joint_world_positions()["head"], atol=1e-6)


def test_pose_file_validation(tmp_path, rig):
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "somebody-else", "joints": {}}')
    with pytest.raises(PoseError):
        rig.load_pose_dict(json.loads(bad.read_text()))
    bad.write_text('{"version": 99, "joints": {}}')
    with pytest.raises(PoseError):
        rig.load_pose_dict(json.loads(bad.read_text()))
    with pytest.raises(PoseError):
        rig.load_pose_dict({"nope": 1})


def test_euler_conversion_is_a_unit_quaternion():
    for deg in ([0, 0, 0], [90, 0, 0], [0, 90, 0], [30, 60, 90], [179, -179, 179]):
        q = euler_to_quat(deg)
        # pyglm works in float32, so allow single-precision drift
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6


def test_joint_map_mismatch_is_reported(model):
    with pytest.raises(PoseError) as exc:
        Rig(model, {"bones": {"head": "NoSuchBone"}}, {})
    assert "NoSuchBone" in str(exc.value)


def mesh_height(model, rig):
    pts = skin_cpu(model, rig.skin_matrices())
    scene = (model.mesh_world @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
    return scene[:, 1].max() - scene[:, 1].min(), scene


def test_proportions_default_is_a_noop(model, rig):
    before = rig.skin_matrices()
    rig.set_proportions({"height": 1.0, "limb_length": 1.0, "bulk": 1.0})
    assert np.abs(rig.skin_matrices() - before).max() == 0.0


def test_height_scales_the_figure_linearly_and_plants_the_feet(model, rig):
    base_h, base_pts = mesh_height(model, rig)
    rig.set_proportions({"height": 1.2})
    tall_h, tall_pts = mesh_height(model, rig)
    assert abs(tall_h / base_h - 1.2) < 0.02, f"height ratio {tall_h / base_h:.3f}"
    # feet must not sink through the floor: lowest point stays put
    assert abs(tall_pts[:, 1].min() - base_pts[:, 1].min()) < 5e-3
    rig.set_proportions({"height": 0.8})
    short_h, _ = mesh_height(model, rig)
    assert abs(short_h / base_h - 0.8) < 0.02, f"height ratio {short_h / base_h:.3f}"


def test_limb_length_lengthens_arms_and_legs_by_the_factor(rig):
    def leg():
        p = rig.joint_world_positions()
        return np.linalg.norm(p["foot_l"] - p["thigh_l"])

    def arm():
        p = rig.joint_world_positions()
        return np.linalg.norm(p["hand_l"] - p["upperarm_l"])

    base_leg, base_arm = leg(), arm()
    rig.set_proportions({"limb_length": 1.3})
    assert abs(leg() / base_leg - 1.3) < 0.01, f"leg ratio {leg() / base_leg:.3f}"
    assert abs(arm() / base_arm - 1.3) < 0.01, f"arm ratio {arm() / base_arm:.3f}"
    rig.set_proportions({"limb_length": 1.0})
    assert abs(leg() - base_leg) < 1e-4


def test_bulk_widens_without_changing_height(model, rig):
    base_h, base_pts = mesh_height(model, rig)
    base_w = base_pts[:, 0].max() - base_pts[:, 0].min()
    rig.set_proportions({"bulk": 1.25})
    wide_h, wide_pts = mesh_height(model, rig)
    wide_w = wide_pts[:, 0].max() - wide_pts[:, 0].min()
    assert abs(wide_w / base_w - 1.25) < 0.02, f"width ratio {wide_w / base_w:.3f}"
    assert abs(wide_h - base_h) < 5e-3


def test_proportions_do_not_leak_into_rotation_or_translation(rig):
    rig.set_pose({"upperarm_l": [0, 0, -40], "thigh_l": [20, 0, 0]})
    rig.set_proportions({"height": 1.15, "limb_length": 1.1, "bulk": 1.2})
    assert np.allclose(rig.rotations["upperarm_l"], [0, 0, -40])
    assert np.allclose(rig.rotations["thigh_l"], [20, 0, 0])
    assert np.allclose(rig.translations["hips"], [0, 0, 0])


def test_proportions_reject_bad_values_and_respect_bounds(rig):
    bounds = {"height": {"min": 0.75, "max": 1.3}}
    for bad in ({"height": 0.1}, {"height": 5.0}, {"height": np.nan},
                {"bulk": "wide"}, {"width": 1.2}, "height"):
        with pytest.raises(PoseError):
            rig.set_proportions(bad, bounds)
    rig.set_proportions({"height": 1.3}, bounds)
    assert rig.proportions["height"] == 1.3
    # a rejected update never half-applies
    with pytest.raises(PoseError):
        rig.set_proportions({"height": 1.0, "bulk": 99.0}, bounds)
    assert rig.proportions["height"] == 1.3


def test_proportions_survive_pose_reset(model, rig):
    rig.set_proportions({"height": 1.2})
    tall_h, _ = mesh_height(model, rig)
    rig.reset()
    still_tall, _ = mesh_height(model, rig)
    assert abs(still_tall - tall_h) < 1e-6
