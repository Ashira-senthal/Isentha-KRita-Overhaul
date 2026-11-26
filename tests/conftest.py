import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from helper.glb import load_glb  # noqa: E402
from helper.rig import Rig, load_json  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def model(project_root):
    return load_glb(project_root / "assets" / "mannequin_female.glb")


@pytest.fixture()
def joint_map(project_root):
    return load_json(project_root / "config" / "joint_map.json")


@pytest.fixture()
def limits(project_root):
    return load_json(project_root / "config" / "joint_limits.json")


@pytest.fixture()
def rig(model, joint_map, limits):
    return Rig(model, joint_map, limits)


@pytest.fixture(scope="session")
def settings(project_root):
    return load_json(project_root / "config" / "settings.json")
