"""Rendering tests. All run offscreen via EGL; DISPLAY must be unset.

pytest is invoked with the display variables scrubbed (see README/USAGE).
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from helper.renderer import RenderError, Renderer

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def renderer():
    r = Renderer(256, 256, 4)
    yield r
    r.close()


@pytest.fixture()
def renderer_with_model(renderer, model):
    renderer.set_model(model)
    return renderer


def test_rest_render_matches_reference(renderer_with_model, rig, settings):
    """Rest pose render must match a stored reference (guards exploded/twisted meshes)."""
    ref_path = DATA / "rest_reference.png"
    img = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                     settings["model_transform"])
    Image.fromarray(img, "RGBA").save(DATA / "_last_rest.png")
    assert ref_path.is_file(), f"missing reference {ref_path}"
    ref = np.asarray(Image.open(ref_path).convert("RGBA"))
    assert ref.shape == img.shape
    mae = np.abs(img.astype(int) - ref.astype(int)).mean()
    assert mae < 2.0, f"rest render differs from the reference by MAE {mae:.3f}"


def test_render_is_transparent_outside_the_model(renderer_with_model, rig, settings):
    img = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                    settings["model_transform"])
    assert tuple(img[0, 0]) == (0, 0, 0, 0), "background must be fully transparent"
    coverage = (img[..., 3] > 0).mean()
    assert 0.03 < coverage < 0.6, f"unexpected coverage {coverage:.3f}"


def test_alpha_edges_have_partial_coverage(renderer_with_model, rig, settings):
    """MSAA must produce soft edges; otherwise the layer would look jagged."""
    img = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                    settings["model_transform"])
    a = img[..., 3]
    partial = ((a > 0) & (a < 255)).mean()
    assert partial > 1e-4, "no partially covered pixels: MSAA appears to be off"


def test_premultiplied_conversion(renderer_with_model, rig, settings):
    straight = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                          settings["model_transform"])
    pre = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                     settings["model_transform"], premultiplied=True)
    edge = (straight[..., 3] > 0) & (straight[..., 3] < 255)
    assert edge.any()
    expected = straight[..., :3][edge].astype(float) * (straight[..., 3][edge, None] / 255.0)
    assert np.allclose(pre[..., :3][edge], expected, atol=1.5)
    # fully opaque pixels are unchanged
    solid = straight[..., 3] == 255
    assert np.array_equal(straight[..., :3][solid], pre[..., :3][solid])


def test_pose_changes_the_render(renderer_with_model, rig, settings):
    rest = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                      settings["model_transform"])
    rig.set_rotation("upperarm_l", [0, 0, -80])
    rig.set_rotation("thigh_r", [60, 0, 0])
    posed = renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"],
                                       settings["model_transform"])
    rig.reset()
    diff = (np.abs(posed.astype(int) - rest.astype(int)).mean())
    assert diff > 5.0, f"posing changed the image by only {diff:.2f}"


def test_modes_differ(renderer_with_model, rig, settings):
    imgs = {}
    for mode in ("shaded", "silhouette", "depth", "normal"):
        imgs[mode] = renderer_with_model.render(rig.skin_matrices(), settings["camera"],
                                                settings["light"], settings["model_transform"], mode=mode)
    assert not np.array_equal(imgs["shaded"], imgs["normal"])
    assert not np.array_equal(imgs["shaded"], imgs["depth"])
    assert (imgs["silhouette"][..., 3] == imgs["shaded"][..., 3]).all()


def test_invalid_camera_rejected(renderer_with_model, rig, settings):
    cam = dict(settings["camera"])
    for bad in ({"distance": 0.0}, {"distance": 99.0}, {"fov_deg": 180.0}, {"pitch_deg": 95.0},
                {"pitch_deg": float("nan")}, {"height": 500.0}, {"target": [0, 0]}):
        with pytest.raises(RenderError):
            renderer_with_model.render(rig.skin_matrices(), {**cam, **bad}, settings["light"])
    with pytest.raises(RenderError):
        renderer_with_model.render(rig.skin_matrices(), "not a dict", settings["light"])


def test_invalid_light_rejected(renderer_with_model, rig, settings):
    light = dict(settings["light"])
    for bad in ({"intensity": -1.0}, {"intensity": 99.0}, {"ambient": -0.5},
                {"elevation_deg": 120.0}, {"color": [2, 0, 0]}, {"color": [0, 0]}):
        with pytest.raises(RenderError):
            renderer_with_model.render(rig.skin_matrices(), settings["camera"], {**light, **bad})


def test_invalid_model_transform_rejected(renderer_with_model, rig, settings):
    for bad in ({"scale": 0.0}, {"scale": 5000.0}, {"offset": [0, 1e9, 0]},
                {"rotation_deg": [float("inf"), 0, 0]}):
        with pytest.raises(RenderError):
            renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"], bad)


def test_invalid_skin_matrices_rejected(renderer_with_model, rig, settings):
    with pytest.raises(RenderError):
        renderer_with_model.render(np.zeros((3, 4, 4)), settings["camera"], settings["light"])
    bad = rig.skin_matrices().copy()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(RenderError):
        renderer_with_model.render(bad, settings["camera"], settings["light"])


def test_invalid_mode_rejected(renderer_with_model, rig, settings):
    with pytest.raises(RenderError):
        renderer_with_model.render(rig.skin_matrices(), settings["camera"], settings["light"], mode="cartoon")


def test_resolution_limits(renderer, model):
    with pytest.raises(RenderError):
        renderer.resize(20000, 200)
    with pytest.raises(RenderError):
        renderer.resize(0, 200)
    with pytest.raises(RenderError):
        renderer.resize(256.5, 256)
    with pytest.raises(RenderError):
        renderer.resize(256, 256, samples=3)
    renderer.resize(128, 96, 0)  # no MSAA is allowed
    assert (renderer.width, renderer.height, renderer.samples) == (128, 96, 0)
    renderer.resize(256, 256, 4)


def test_render_without_model_raises():
    r = Renderer(64, 64, 0)
    try:
        with pytest.raises(RenderError):
            r.render(np.zeros((1, 4, 4)), {}, {})
    finally:
        r.close()


def test_renderer_reports_gl_info(renderer):
    assert renderer.gl_info["renderer"]
    assert "4." in renderer.gl_info["version"] or "3." in renderer.gl_info["version"]
    assert renderer.software is False, "expected hardware GL on this machine"
