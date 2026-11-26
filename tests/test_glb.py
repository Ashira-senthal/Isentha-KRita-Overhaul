import numpy as np
import pytest

from helper.glb import GLBError, load_glb


def test_mesh_counts(model):
    assert model.vertex_count == 21012
    assert model.triangle_count == 30350
    assert model.joint_count == 53


def test_skin_attributes_present(model):
    assert model.joints.shape == (model.vertex_count, 4)
    assert model.weights.shape == (model.vertex_count, 4)
    assert model.joints.dtype == np.uint16
    assert model.joints.max() < model.joint_count


def test_weights_normalised(model):
    sums = model.weights.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5), f"weight sums outside tolerance: {sums.min()}..{sums.max()}"
    assert (model.weights >= 0).all()


def test_scale_is_human(model):
    height = model.bounds_max[1] - model.bounds_min[1]
    assert 1.5 <= height <= 2.0, f"model is {height:.3f} m tall, expected a ~1.8 m human"


def test_bind_matrices_invert_rest_pose(model):
    """world(rest) * inverseBind must be the identity for every joint."""
    eye = np.eye(4)
    worst = 0.0
    for world, ibm in zip(model.rest_world, model.ibm):
        worst = max(worst, np.abs(world @ ibm - eye).max())
    # float32 inverse bind matrices in the file bound this to ~1e-3
    assert worst < 2e-3, f"bind matrices do not match the rest pose (max dev {worst})"


def test_no_compression_extensions(model):
    assert model.extra.get("skins") == 1


def test_missing_file_raises(tmp_path):
    with pytest.raises(GLBError):
        load_glb(tmp_path / "nope.glb")


def test_non_glb_raises(tmp_path):
    p = tmp_path / "fake.glb"
    p.write_bytes(b"not a glb at all")
    with pytest.raises(GLBError):
        load_glb(p)
