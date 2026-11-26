# GLB Report

File: `assets/mannequin_female.glb` (identical copy of the supplied `mannequin_female.glb`; the
original in the project root was **not modified** — verified by `md5sum`, both
`5b91556d3e693ccc431e0ced9c9f9182`).

Produced by `python3 tools/inspect_glb.py assets/mannequin_female.glb --positions`
(standard library only — no venv was needed for this report).

## Summary

| Property | Value |
|---|---|
| File size | 1,560,780 bytes |
| glTF / GLB version | glTF 2.0, GLB v2 |
| Generator | `Sketchfab-12.65.0` |
| Scenes / nodes | 1 / 60 |
| Meshes / primitives | 1 / 1 (mode 4 = triangles) |
| Vertices | 21,012 |
| Triangles | 30,350 |
| Materials | 1 — `02_-_Default` (`baseColorFactor [0.8,0.8,0.8,1]`, metallic 0, roughness 0.29, `doubleSided`) |
| Textures / images | 0 / 0 |
| Animations | 0 |
| `extensionsUsed` | **none** (no Draco, no meshopt, no KHR extensions) → nothing to decode |
| Skins | **1** |
| Joints in skin | **53** |
| Vertex attributes | `POSITION`, `NORMAL`, `TEXCOORD_0`, `JOINTS_0`, `WEIGHTS_0` |
| Skinning influences | 4 per vertex (`JOINTS_0`/`WEIGHTS_0` only; no `JOINTS_1`) |
| Weight sums | 20,000 sampled vertices, **0** outside 1 ± 1e-3; range [1.000000, 1.000000] |
| Inverse bind matrices | present, accessor 4, 53 matrices |

## Verdict: **rigged, with a complete humanoid skeleton and fingers**

This satisfies section 4 Step B case "rigged with a usable humanoid skeleton". It is a
Mixamo-style hierarchy (Sketchfab export of a CMU/Mixamo-style rig) with naming
`<Bone>_<n>` where `_n` is Sketchfab's de-duplication suffix — the suffix is meaningless and
must not be parsed as a joint index.

## Space, scale, pose

- glTF right-handed, **Y-up**, metres.
- Bounding box (from POSITION accessor min/max, model space):
  `min = (-0.8187, -0.0035, -0.1667)`, `max = (0.8187, 1.7445, 0.1514)`,
  size `(1.637 × 1.748 × 0.318) m`. Height **1.748 m** — sane adult human, no unit fix needed.
- **Bind/rest pose = T-pose**: arms are horizontal (shoulder→hand at constant Y ≈ 1.44,
  X from ±0.13 to ±0.63), legs straight down, fingertips at ±0.78.
- Facing: toes sit at **+Z** (toe base z ≈ +0.089, heel z ≈ −0.040) → character faces **+Z**.
- Root chain: `Sketchfab_model` (explicit matrix = +90° about X) → `root` → `GLTF_SceneRootNode`
  (explicit matrix = −90° about X) → … The two cancel; mesh and joints are both effectively in
  Y-up model space. **However** the renderer must still honour node matrices in general — it must
  not assume identity roots.
- Node 8 (`Hips_53`) has a tiny non-zero translation `(1.04e-05, 1.01233, -0.02859)`; the rest of
  the joints are TRS with translation only. `Object_7` (the mesh node) has `mesh=0, skin=0`.

## Hierarchy (as printed by the inspector)

```
[5] GLTF_created_0_rootJoint
  [8] Hips_53
    [9] Spine_44
      [10] Spine1_43
        [11] Spine2_42
          [12] Neck_3
            [13] Head_2
          [14] LeftShoulder_22
            [15] LeftArm_21
              [16] LeftForeArm_20
                [17] LeftHand_19
                  Thumb1_6 -> Thumb2_5 -> Thumb3_4
                  Index1_9 -> Index2_8 -> Index3_7
                  Middle1_12 -> Middle2_11 -> Middle3_10
                  Ring1_15 -> Ring2_14 -> Ring3_13
                  Pinky1_18 -> Pinky2_17 -> Pinky3_16        (all LeftHand*)
          [33] RightShoulder_41
            [34] RightArm_40
              [35] RightForeArm_39
                [36] RightHand_38
                  Thumb/Index/Middle/Ring/Pinky 1->2->3      (all RightHand*)
    [52] LeftUpLeg_48 -> [53] LeftLeg_47 -> [54] LeftFoot_46 -> [55] LeftToeBase_45
    [56] RightUpLeg_52 -> [57] RightLeg_51 -> [58] RightFoot_50 -> [59] RightToeBase_49
```

## Rest-pose joint positions (metres, Y-up)

```
rootJoint                  ( 0.0000,  0.0000,  0.0000)
Hips_53                    ( 0.0000,  1.0123, -0.0286)
Spine_44                   ( 0.0000,  1.1055, -0.0383)
Spine1_43                  ( 0.0000,  1.2143, -0.0497)
Spine2_42                  ( 0.0000,  1.3385, -0.0627)
Neck_3                     ( 0.0000,  1.4783, -0.0773)
Head_2                     ( 0.0000,  1.5370, -0.0564)
LeftShoulder_22            (+0.0440,  1.4671, -0.0775)
LeftArm_21                 (+0.1315,  1.4438, -0.0780)
LeftForeArm_20             (+0.4153,  1.4367, -0.0804)
LeftHand_19                (+0.6305,  1.4371, -0.0749)
LeftHandFinger*1_*         (+0.707 … +0.716, 1.42-1.43, -0.036 … -0.094)
LeftHand*3_* (tips)        (+0.717 … +0.784, 1.42-1.43, -0.002 … -0.093)
Right* (mirror)            X negated, same Y/Z
LeftUpLeg_48               (+0.1006,  0.9605, -0.0357)
LeftLeg_47                 (+0.0844,  0.5048, -0.0350)
LeftFoot_46                (+0.0761,  0.0813, -0.0400)
LeftToeBase_45             (+0.0768,  0.0056, +0.0889)
Right* (mirror)            X negated
```

Note: **the model's left side is at +X** (LeftShoulder x = +0.044). This matters for the mirror
feature and for camera handedness. Left/right must be taken from bone names, never from the sign
of X in world space.

## Coverage against the v1 target joint set

| Target | Present in GLB | Notes |
|---|---|---|
| Pelvis/root rotation + translation | `Hips_53` (+ `GLTF_created_0_rootJoint`) | two levels available |
| Spine, 3 segments | `Spine_44`, `Spine1_43`, `Spine2_42` | yes |
| Neck, head | `Neck_3`, `Head_2` | yes |
| Clavicle | `LeftShoulder_22` / `RightShoulder_41` | Mixamo calls it Shoulder; it is the clavicle |
| Shoulder/upper arm | `LeftArm_21` / `RightArm_40` | yes |
| Elbow | `LeftForeArm_20` / `RightForeArm_39` | yes |
| Wrist | `LeftHand_19` / `RightHand_38` | yes |
| Hip / knee / ankle / toe | `*UpLeg`, `*Leg`, `*Foot`, `*ToeBase` | yes, both sides |
| Fingers, ~15 per hand | Thumb, Index, Middle, Ring, Pinky × 3 joints = **15** | yes, both hands |

**No bones are missing** relative to the v1 target. Bone count 53 = 52 body/finger joints +
1 Sketchfab `GLTF_created_0_rootJoint` wrapper. That wrapper is kept as a joint (its bind matrix is
identity, translation zero) so skinning stays faithful; it is not exposed as a posable joint.

Caveat: the file is the supplied **female** mannequin. The brief asks for a **male** mannequin in
v1. The rig topology and joint set are identical in shape regardless of body form; see the
open question in the Phase 0 status.
