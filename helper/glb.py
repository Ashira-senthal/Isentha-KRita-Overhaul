"""Minimal, strict glTF 2.0 / GLB loader for skinned meshes.

Only what this project needs: node hierarchy, one skinned mesh (any number of
primitives), JOINTS_0/WEIGHTS_0 (+ optional JOINTS_1/WEIGHTS_1), inverse bind
matrices and the material base colour. Textures are ignored on purpose: the
mannequin has none and the docker renders its own shading.

Conventions
-----------
* glTF is right-handed, Y-up, metres.
* Quaternions are stored as ``x, y, z, w`` (glTF order) and converted to
  ``w, x, y, z`` for pyglm at the boundary.
* Matrices are returned as numpy 4x4 in the usual *math* (row-major) layout;
  transpose before uploading to GLSL.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMPONENT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class GLBError(Exception):
    """Raised for anything the loader cannot handle, with a readable message."""


@dataclass
class Model:
    positions: np.ndarray            # (N,3) float32, mesh-local space
    normals: np.ndarray              # (N,3) float32
    joints: np.ndarray               # (N,4) uint16 joint indices (skin order)
    weights: np.ndarray              # (N,4) float32, normalised
    indices: np.ndarray              # (T*3,) uint32
    joint_names: list[str]
    parent: list[int]                # -1 for root joints, else index into joint list
    local_rest: list[np.ndarray]     # (J,4,4) rest local matrices
    ibm: np.ndarray                  # (J,4,4) inverse bind matrices
    mesh_world: np.ndarray           # (4,4) world matrix of the mesh node
    rest_world: list[np.ndarray]     # (J,4,4) world matrices at rest
    base_color: tuple[float, float, float, float]
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    source: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0] // 3)

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 12:
        raise GLBError(f"{path}: file is too small to be a GLB ({len(data)} bytes)")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GLBError(f"{path}: not a binary glTF (bad magic {magic:#x})")
    if version != 2:
        raise GLBError(f"{path}: unsupported GLB container version {version}")
    if length != len(data):
        raise GLBError(f"{path}: header says {length} bytes, file is {len(data)}")
    gltf, binchunk = None, b""
    off = 12
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        if off + clen > len(data):
            raise GLBError(f"{path}: chunk of {clen} bytes runs past end of file")
        chunk = data[off:off + clen]
        off += clen
        if ctype == CHUNK_JSON:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            binchunk = chunk
    if gltf is None:
        raise GLBError(f"{path}: GLB has no JSON chunk")
    return gltf, binchunk


def _numpy_dtype(component_type: int) -> np.dtype:
    try:
        fmt, _size = COMPONENT[component_type]
    except KeyError as exc:
        raise GLBError(f"unsupported accessor componentType {component_type}") from exc
    return np.dtype(f"<{fmt}")


def _read_accessor(gltf: dict, binchunk: bytes, index: int, count: int | None = None) -> np.ndarray:
    """Decode accessor into an ndarray of shape (count, ncomp) or (count,)."""
    try:
        acc = gltf["accessors"][index]
    except (KeyError, IndexError) as exc:
        raise GLBError(f"accessor {index} is missing") from exc
    if "sparse" in acc:
        raise GLBError(f"accessor {index} uses sparse storage, which this loader does not support")
    n = int(acc["count"])
    ncomp = NCOMP[acc["type"]]
    dt = _numpy_dtype(acc["componentType"])
    normalized = bool(acc.get("normalized", False))

    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or (ncomp * dt.itemsize))
        need = base + stride * (n - 1) + ncomp * dt.itemsize
        if need > len(binchunk):
            raise GLBError(f"accessor {index} reads past end of the BIN chunk")
        if stride == ncomp * dt.itemsize:
            arr = np.frombuffer(binchunk, dtype=dt, count=n * ncomp, offset=base).reshape(n, ncomp)
        else:
            raw = np.frombuffer(binchunk, dtype=np.uint8, count=stride * n, offset=base)
            arr = np.ndarray(
                shape=(n, ncomp), dtype=dt, buffer=raw, strides=(stride, dt.itemsize)
            ).copy()
    else:
        arr = np.zeros((n, ncomp), dtype=dt)

    if normalized and dt.kind in "iu":
        info = np.iinfo(dt)
        arr = arr.astype(np.float32) / max(abs(info.min), info.max)
    out = arr[:, 0] if ncomp == 1 else arr
    if count is not None and len(out) != count:
        raise GLBError(f"accessor {index} has {len(out)} elements, expected {count}")
    return out


def _trs_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        m = np.array(node["matrix"], dtype=np.float64)
        if m.shape != (16,):
            raise GLBError("node matrix must have 16 elements")
        return m.reshape(4, 4).T.copy()  # glTF stores column-major
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    rot = _quat_to_mat3(q)
    m = np.eye(4)
    m[:3, :3] = rot * s
    m[:3, 3] = t
    return m


def _quat_to_mat3(q) -> np.ndarray:
    """Quaternion (x,y,z,w), not necessarily normalised -> 3x3 rotation."""
    x, y, z, w = [float(v) for v in q]
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def _world_matrices(gltf: dict) -> tuple[list[np.ndarray], list[int]]:
    nodes = gltf.get("nodes", [])
    parent = [-1] * len(nodes)
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            if child >= len(nodes):
                raise GLBError(f"node {i} references missing child {child}")
            parent[child] = i
    world: list[np.ndarray | None] = [None] * len(nodes)

    def resolve(i: int, depth: int = 0) -> np.ndarray:
        if depth > 256:
            raise GLBError("node hierarchy is cyclic or deeper than 256 levels")
        if world[i] is not None:
            return world[i]
        local = _trs_matrix(nodes[i])
        p = parent[i]
        m = local if p < 0 else resolve(p, depth + 1) @ local
        world[i] = m
        return m

    return [resolve(i) for i in range(len(nodes))], parent


def load_glb(path: str | Path) -> Model:
    path = Path(path)
    if not path.is_file():
        raise GLBError(f"model file not found: {path}")
    gltf, binchunk = _read_glb(path)

    required = gltf.get("extensionsRequired", [])
    if required:
        raise GLBError(
            "model requires extensions this loader cannot decode: "
            + ", ".join(required)
            + " (re-export without Draco/meshopt)"
        )

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    if not meshes:
        raise GLBError("model has no meshes")
    skins = gltf.get("skins", [])
    if not skins:
        raise GLBError(
            "model has no skin (skeleton). v1 needs a rigged humanoid GLB; "
            "refusing to invent a rig silently."
        )

    world, node_parent = _world_matrices(gltf)

    # ---- find skinned mesh node -------------------------------------------------
    mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n and "skin" in n]
    if not mesh_nodes:
        raise GLBError("no mesh node references a skin; cannot skin anything")
    if len(mesh_nodes) > 1:
        raise GLBError(
            f"model has {len(mesh_nodes)} skinned mesh nodes; v1 supports exactly one. "
            "Ask the tool author to add multi-mesh support."
        )
    mesh_node = mesh_nodes[0]
    skin_index = int(nodes[mesh_node]["skin"])
    mesh_index = int(nodes[mesh_node]["mesh"])
    if skin_index >= len(skins):
        raise GLBError(f"skin index {skin_index} out of range")

    skin = skins[skin_index]
    joint_nodes = [int(j) for j in skin.get("joints", [])]
    if not joint_nodes:
        raise GLBError("skin has no joints")

    joint_names = [nodes[j].get("name") or f"joint_{j}" for j in joint_nodes]
    if len(set(joint_names)) != len(joint_names):
        raise GLBError("duplicate joint names in skin; cannot build a stable joint map")

    node_to_joint = {node: k for k, node in enumerate(joint_nodes)}
    # parent in joint space (nearest ancestor that is itself a joint)
    joint_parent: list[int] = []
    for node in joint_nodes:
        p = node_parent[node]
        while p >= 0 and p not in node_to_joint:
            p = node_parent[p]
        joint_parent.append(node_to_joint[p] if p >= 0 else -1)

    local_rest = []
    for node in joint_nodes:
        local_rest.append(_trs_matrix(nodes[node]))

    rest_world = [world[node].copy() for node in joint_nodes]

    ibm_index = skin.get("inverseBindMatrices")
    if ibm_index is None:
        raise GLBError("skin has no inverseBindMatrices; skinning would be wrong")
    raw_ibm = _read_accessor(gltf, binchunk, int(ibm_index))
    if raw_ibm.shape != (len(joint_nodes), 16):
        raise GLBError(
            f"inverseBindMatrices has shape {raw_ibm.shape}, expected "
            f"({len(joint_nodes)}, 16)"
        )
    # column-major -> row-major math matrices
    ibm = raw_ibm.reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)

    # ---- geometry ---------------------------------------------------------------
    pos_parts, nrm_parts, jnt_parts, wgt_parts, idx_parts = [], [], [], [], []
    vtx_offset = 0
    max_joint_seen = 0
    for prim in meshes[mesh_index].get("primitives", []):
        mode = prim.get("mode", 4)
        if mode != 4:
            raise GLBError(f"primitive mode {mode} is not TRIANGLES")
        attrs = prim.get("attributes", {})
        if "POSITION" not in attrs:
            raise GLBError("primitive has no POSITION attribute")
        if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
            raise GLBError(
                "primitive is missing JOINTS_0/WEIGHTS_0; the mesh is not skinned"
            )

        pos = np.asarray(_read_accessor(gltf, binchunk, int(attrs["POSITION"])), dtype=np.float64)
        nrm = (
            np.asarray(_read_accessor(gltf, binchunk, int(attrs["NORMAL"])), dtype=np.float64)
            if "NORMAL" in attrs
            else np.zeros_like(pos)
        )

        sets: list[tuple[np.ndarray, np.ndarray]] = [
            (
                np.asarray(_read_accessor(gltf, binchunk, int(attrs["JOINTS_0"])), dtype=np.float64),
                np.asarray(_read_accessor(gltf, binchunk, int(attrs["WEIGHTS_0"])), dtype=np.float64),
            )
        ]
        if "JOINTS_1" in attrs and "WEIGHTS_1" in attrs:
            sets.append((
                np.asarray(_read_accessor(gltf, binchunk, int(attrs["JOINTS_1"])), dtype=np.float64),
                np.asarray(_read_accessor(gltf, binchunk, int(attrs["WEIGHTS_1"])), dtype=np.float64),
            ))

        if len(sets) == 1:
            ji = sets[0][0]
            w = sets[0][1]
        else:
            ji = np.concatenate([s[0] for s in sets], axis=1)
            w = np.concatenate([s[1] for s in sets], axis=1)
        if ji.shape != w.shape:
            raise GLBError("JOINTS and WEIGHTS accessor shapes differ")

        # keep the 4 strongest influences, then renormalise
        if ji.shape[1] > 4:
            order = np.argsort(-w, axis=1)[:, :4]
            ji = np.take_along_axis(ji, order, axis=1)
            w = np.take_along_axis(w, order, axis=1)

        w = np.clip(w, 0.0, None)
        sums = w.sum(axis=1, keepdims=True)
        zero = sums[:, 0] <= 1e-9
        if zero.any():
            # Weightless vertices (data corruption) would collapse to the origin.
            # Bind them rigidly to joint 0 so the error is visible, not a black hole.
            w[zero] = 0.0
            w[zero, 0] = 1.0
            ji[zero] = 0
            sums = w.sum(axis=1, keepdims=True)
        w = w / sums

        if ji.max(initial=0) >= len(joint_nodes):
            raise GLBError(
                f"vertex references joint {int(ji.max())} but the skin has "
                f"{len(joint_nodes)} joints"
            )
        max_joint_seen = max(max_joint_seen, int(ji.max(initial=0)))

        if "indices" in prim:
            idx = np.asarray(_read_accessor(gltf, binchunk, int(prim["indices"])), dtype=np.uint32)
        else:
            idx = np.arange(len(pos), dtype=np.uint32)
        if idx.size % 3:
            raise GLBError("index count is not a multiple of 3")
        if idx.max(initial=0) >= len(pos):
            raise GLBError("index buffer points past the vertex buffer")

        pos_parts.append(pos)
        nrm_parts.append(nrm)
        jnt_parts.append(ji.astype(np.uint16))
        wgt_parts.append(w.astype(np.float32))
        idx_parts.append(idx + vtx_offset)
        vtx_offset += len(pos)

    positions = np.concatenate(pos_parts, axis=0).astype(np.float32)
    normals = np.concatenate(nrm_parts, axis=0).astype(np.float32)
    joints = np.concatenate(jnt_parts, axis=0)
    weights = np.concatenate(wgt_parts, axis=0)
    indices = np.concatenate(idx_parts, axis=0).astype(np.uint32)

    if not np.isfinite(positions).all():
        raise GLBError("mesh contains NaN/inf vertex positions")
    if not np.isfinite(normals).all():
        raise GLBError("mesh contains NaN/inf normals")
    if not normals.any():
        raise GLBError("mesh has no usable normals (lighting would be flat black)")

    # normalise normals defensively
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    normals = (normals / lengths).astype(np.float32)

    # ---- material ---------------------------------------------------------------
    base_color = (0.8, 0.8, 0.8, 1.0)
    prim0 = meshes[mesh_index]["primitives"][0]
    mat_index = prim0.get("material")
    if mat_index is not None and mat_index < len(gltf.get("materials", [])):
        pbr = gltf["materials"][mat_index].get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorFactor")
        if bc and len(bc) == 4:
            base_color = tuple(float(c) for c in bc)

    mesh_world = world[mesh_node].copy()
    corners = np.array([
        [positions[i, 0], positions[i, 1], positions[i, 2], 1.0]
        for i in range(0, len(positions), max(1, len(positions) // 2000))
    ])
    scene_pts = (mesh_world @ corners.T).T[:, :3]
    bounds_min = scene_pts.min(axis=0)
    bounds_max = scene_pts.max(axis=0)

    return Model(
        positions=positions,
        normals=normals,
        joints=joints,
        weights=weights,
        indices=indices,
        joint_names=joint_names,
        parent=joint_parent,
        local_rest=[m.astype(np.float64) for m in local_rest],
        ibm=ibm.astype(np.float64),
        mesh_world=mesh_world.astype(np.float64),
        rest_world=[m.astype(np.float64) for m in rest_world],
        base_color=base_color,
        bounds_min=bounds_min.astype(np.float64),
        bounds_max=bounds_max.astype(np.float64),
        source=str(path),
        extra={"max_joint_index": max_joint_seen, "skins": len(skins)},
    )
