#!/usr/bin/env python3
"""Inspect a .glb file and print a structured report.

Uses only the Python standard library so it runs before any venv exists.
Optionally enriches with trimesh if it is importable.

Usage:
    python3 tools/inspect_glb.py assets/model.glb
    python3 tools/inspect_glb.py assets/model.glb --json report.json
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMPONENT = {
    5120: ("b", 1, "BYTE"),
    5121: ("B", 1, "UNSIGNED_BYTE"),
    5122: ("h", 2, "SHORT"),
    5123: ("H", 2, "UNSIGNED_SHORT"),
    5125: ("I", 4, "UNSIGNED_INT"),
    5126: ("f", 4, "FLOAT"),
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class AccessorError(Exception):
    pass


def load_glb(path: Path):
    data = path.read_bytes()
    if len(data) < 12:
        raise SystemExit(f"file too small to be a GLB: {len(data)} bytes")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise SystemExit(f"not a GLB (bad magic {magic:#x}); .gltf is not supported here")
    if length != len(data):
        print(f"WARNING: header length {length} != file size {len(data)}")
    offset = 12
    gltf = None
    binchunk = b""
    while offset + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        payload = data[offset:offset + clen]
        offset += clen
        if ctype == CHUNK_JSON:
            gltf = json.loads(payload.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            binchunk = payload
    if gltf is None:
        raise SystemExit("GLB has no JSON chunk")
    return version, gltf, binchunk


def read_accessor(gltf, binchunk, index):
    """Decode accessor `index` into a list of tuples (or scalars for SCALAR)."""
    acc = gltf["accessors"][index]
    if "sparse" in acc:
        raise AccessorError(f"accessor {index} is sparse (unsupported in this inspector)")
    n = acc["count"]
    ncomp = NCOMP[acc["type"]]
    fmt, size, _name = COMPONENT[acc["componentType"]]
    if "bufferView" not in acc:
        return [tuple([0] * ncomp) if ncomp > 1 else 0] * n
    bv = gltf["bufferViews"][acc["bufferView"]]
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or (ncomp * size)
    out = []
    for i in range(n):
        off = base + i * stride
        vals = struct.unpack_from("<" + fmt * ncomp, binchunk, off)
        out.append(vals[0] if ncomp == 1 else vals)
    return out


def mat4_mul(a, b):
    """Column-major 4x4 multiply (glTF stores column-major)."""
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def identity():
    return [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]


def node_matrix(node):
    if "matrix" in node:
        return list(node["matrix"])
    t = node.get("translation", [0, 0, 0])
    r = node.get("rotation", [0, 0, 0, 1])  # glTF quaternion order: x y z w
    s = node.get("scale", [1, 1, 1])
    x, y, z, w = r
    rot = [
        1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
        2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
        0, 0, 0, 1,
    ]
    for c in range(3):
        for rrow in range(3):
            rot[c * 4 + rrow] *= s[c]
    rot[12], rot[13], rot[14] = t[0], t[1], t[2]
    return rot


def parents_of(gltf):
    parent = {}
    for i, node in enumerate(gltf.get("nodes", [])):
        for child in node.get("children", []):
            parent[child] = i
    return parent


def classify_pose(gltf, joint_names):
    """Very rough T-pose / A-pose guess from rest joint translations."""
    lower = {n.lower() for n in joint_names}
    has = lambda *names: all(any(n.lower() == x for x in lower) for n in names)
    if not has("leftarm") and not has("rightarm"):
        return "unknown (no arm bones recognisable by name)"
    # Compare rest orientation of upper arms via their world matrices is overkill here.
    return "not determined from names alone (inspect render)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--json", help="also write the raw summary as JSON here")
    ap.add_argument("--positions", action="store_true",
                    help="print world-space rest position of every joint")
    args = ap.parse_args(argv)

    path = Path(args.glb)
    if not path.is_file():
        raise SystemExit(f"no such file: {path}")

    version, gltf, binchunk = load_glb(path)
    asset = gltf.get("asset", {})
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    accessors = gltf.get("accessors", [])
    materials = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    skins = gltf.get("skins", [])

    tris = 0
    verts = 0
    prim_count = 0
    has_joints0 = has_weights0 = has_joints1 = False
    weights_bad = 0
    weights_checked = 0
    min_w = 9e9
    max_w = -9e9
    modes = {}

    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            prim_count += 1
            attrs = prim.get("attributes", {})
            mode = prim.get("mode", 4)
            modes[mode] = modes.get(mode, 0) + 1
            pos_idx = attrs.get("POSITION")
            if pos_idx is not None:
                verts += accessors[pos_idx]["count"]
            if "indices" in prim:
                tris += accessors[prim["indices"]]["count"] // 3
            elif pos_idx is not None:
                tris += accessors[pos_idx]["count"] // 3
            has_joints0 |= "JOINTS_0" in attrs
            has_weights0 |= "WEIGHTS_0" in attrs
            has_joints1 |= "JOINTS_1" in attrs
            if "WEIGHTS_0" in attrs:
                try:
                    w = read_accessor(gltf, binchunk, attrs["WEIGHTS_0"])
                    for row in w[:20000]:
                        t = sum(row)
                        weights_checked += 1
                        min_w = min(min_w, t)
                        max_w = max(max_w, t)
                        if abs(t - 1.0) > 1e-3:
                            weights_bad += 1
                except AccessorError as exc:
                    print(f"WARNING: {exc}")

    # Bounding box from POSITION accessor min/max, transformed by node world matrices
    # is out of scope here; report raw min/max plus a node-space union.
    bbox_min = [9e9] * 3
    bbox_max = [-9e9] * 3
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            pi = prim.get("attributes", {}).get("POSITION")
            if pi is None:
                continue
            acc = accessors[pi]
            if "min" in acc and "max" in acc:
                for k in range(3):
                    bbox_min[k] = min(bbox_min[k], acc["min"][k])
                    bbox_max[k] = max(bbox_max[k], acc["max"][k])

    print("=" * 72)
    print(f"GLB REPORT: {path}")
    print("=" * 72)
    print(f"file size          : {path.stat().st_size} bytes")
    print(f"glb version        : {version}")
    print(f"generator          : {asset.get('generator', 'unknown')}")
    print(f"glTF asset version  : {asset.get('version', '?')}")
    print(f"extensionsUsed     : {gltf.get('extensionsUsed', [])}")
    print(f"extensionsRequired : {gltf.get('extensionsRequired', [])}")
    print()
    print(f"scenes             : {len(gltf.get('scenes', []))}")
    print(f"nodes              : {len(nodes)}")
    print(f"meshes             : {len(meshes)}")
    print(f"primitives         : {prim_count}  (modes: {modes}, 4=triangles)")
    print(f"vertices           : {verts}")
    print(f"triangles          : {tris}")
    print(f"materials          : {len(materials)} -> {[m.get('name', '?') for m in materials]}")
    print(f"textures           : {len(textures)}")
    print(f"images             : {len(gltf.get('images', []))}")
    print(f"animations         : {len(gltf.get('animations', []))}")
    print()
    print("--- skinning ---")
    print(f"skins              : {len(skins)}")
    print(f"has JOINTS_0       : {has_joints0}")
    print(f"has WEIGHTS_0      : {has_weights0}")
    print(f"has JOINTS_1       : {has_joints1}")
    if weights_checked:
        print(f"weight sums        : checked {weights_checked}, outside 1+/-1e-3: {weights_bad}")
        print(f"weight sum range   : [{min_w:.6f}, {max_w:.6f}]")
    print(f"pose hint          : {classify_pose(gltf, [])}")
    print()
    for si, skin in enumerate(skins):
        joints = skin.get("joints", [])
        print(f"skin[{si}] name='{skin.get('name', '')}' joints={len(joints)} "
              f"skeleton={skin.get('skeleton')}")
        ibm = skin.get("inverseBindMatrices")
        print(f"  inverseBindMatrices accessor: {ibm} "
              f"(count={accessors[ibm]['count'] if ibm is not None else 'none'})")
        parent = parents_of(gltf)
        children = {i: nodes[i].get("children", []) for i in range(len(nodes))}

        def walk(idx, depth):
            name = nodes[idx].get("name", f"node{idx}")
            print(f"  {'  ' * depth}- [{idx}] {name}")
            for c in children.get(idx, []):
                walk(c, depth + 1)

        roots = [j for j in joints if j not in joints or parent.get(j) is None]
        # joints may hang off non-joint nodes; find top-most joint per chain
        top = [j for j in joints if parent.get(j) is None or parent.get(j) not in joints]
        for j in top:
            walk(j, 1)
        print()
        print("  joint names (in skin order):")
        for k, j in enumerate(joints):
            print(f"    {k:3d}  {nodes[j].get('name', f'node{j}')}")
        print()

    print("--- bounding box (POSITION accessor min/max, model space) ---")
    if bbox_max[0] > -8e8:
        dims = [bbox_max[i] - bbox_min[i] for i in range(3)]
        print(f"min  : {['%.4f' % v for v in bbox_min]}")
        print(f"max  : {['%.4f' % v for v in bbox_max]}")
        print(f"size : {['%.4f' % v for v in dims]}  (glTF units are metres, Y-up)")
        print(f"tallest axis: {'XYZ'[dims.index(max(dims))]} = {max(dims):.3f}")
    else:
        print("no POSITION min/max available")

    print()
    print("--- node transforms (non-identity) ---")
    for i, node in enumerate(nodes):
        if "matrix" in node:
            print(f"  [{i}] {node.get('name', '?')} has explicit matrix")
        if "mesh" in node:
            print(f"  [{i}] {node.get('name', '?')} mesh={node['mesh']} skin={node.get('skin')}")

    if args.positions and skins:
        print()
        print("--- world rest positions (metres, glTF Y-up) ---")
        parent = parents_of(gltf)
        world = {}

        def world_matrix(idx):
            if idx in world:
                return world[idx]
            m = node_matrix(nodes[idx])
            p = parent.get(idx)
            if p is not None:
                m = mat4_mul(world_matrix(p), m)
            world[idx] = m
            return m

        for skin in skins:
            for j in skin.get("joints", []):
                m = world_matrix(j)
                print(f"  {nodes[j].get('name'):26s} pos=({m[12]:+.4f}, {m[13]:+.4f}, {m[14]:+.4f})")
            if skin.get("inverseBindMatrices") is not None:
                ibms = read_accessor(gltf, binchunk, skin["inverseBindMatrices"])
                print(f"  inverseBindMatrices: {len(ibms)} matrices")
                m0 = ibms[0]
                name0 = nodes[skin["joints"][0]].get("name")
                print(f"  IBM[{name0}] translation = ({m0[12]:+.4f}, {m0[13]:+.4f}, {m0[14]:+.4f})")

    # optional trimesh enrichment
    try:
        import trimesh  # noqa: F401
    except Exception:
        trimesh = None
    if trimesh is not None:
        print()
        print("--- trimesh ---")
        scene = trimesh.load(path, force="scene")
        print(f"scene geometry count: {len(scene.geometry)}")
        print(f"scene bounds: {scene.bounds.tolist()}")
        print(f"scene extents: {scene.extents.tolist()}")

    if args.json:
        summary = {
            "file": str(path),
            "bytes": path.stat().st_size,
            "nodes": len(nodes),
            "meshes": len(meshes),
            "vertices": verts,
            "triangles": tris,
            "materials": [m.get("name") for m in materials],
            "skins": [
                {
                    "name": s.get("name"),
                    "joints": len(s.get("joints", [])),
                    "joint_names": [nodes[j].get("name") for j in s.get("joints", [])],
                }
                for s in skins
            ],
            "has_JOINTS_0": has_joints0,
            "has_WEIGHTS_0": has_weights0,
            "extensionsUsed": gltf.get("extensionsUsed", []),
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
        }
        Path(args.json).write_text(json.dumps(summary, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    sys.exit(main())
