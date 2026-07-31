"""VLK's G1 motion representation, and conversion to/from retargeting `qpos`.

VLK appendix A.3:

    x^g1  = [p, R, sin(q), cos(q)]     p in R^{TxJx3}, R in R^{TxJx6}, q in R^{TxD}
    x^obj = [o, R^obj]                 o in R^{Tx3},   R^obj in R^{Tx6}
    x     = [x^g1, x^obj]

Field order here mirrors the SMPL representation CoarseNet already uses --- object
first, then body, then contact --- so the trainer's slicing stays structurally the
same. Two things differ from SMPL:

  * object rotation is 6D, not a flattened 3x3 (VLK's choice);
  * joint angles are carried as (sin, cos) so the network never sees the
    wrap-around discontinuity at +-pi.

`p` and `R` are redundant --- FK of `q` determines them --- and that is deliberate.
The geometric losses want explicit global positions to act on, and `--loss_w_fk`
is what keeps the two halves consistent.

           SMPL (CoarseNet)                 G1 (this file)
  [  0: 3] object translation        [  0:  3] object translation
  [  3:12] object rotation 3x3       [  3:  9] object rotation 6D
  [ 12:84] 24 joint positions        [  9: 99] 30 body positions
  [ 84:216] 22 joint rotations 6D    [ 99:279] 30 body rotations 6D
  [216:220] contact / keypoints      [279:308] sin(q), 29 joints
                                     [308:337] cos(q), 29 joints
                                     [337:339] wrist contact labels
"""

import numpy as np
import pytorch3d.transforms as transforms
import torch

from manip.coarsenet.fk import NUM_JOINTS, BODY_NAMES

NUM_BODIES = len(BODY_NAMES)  # 30

OBJ_TRANS = slice(0, 3)
OBJ_ROT6D = slice(3, 9)
BODY_POS = slice(9, 9 + NUM_BODIES * 3)  # 9:99
BODY_ROT6D = slice(BODY_POS.stop, BODY_POS.stop + NUM_BODIES * 6)  # 99:279
JOINT_SIN = slice(BODY_ROT6D.stop, BODY_ROT6D.stop + NUM_JOINTS)  # 279:308
JOINT_COS = slice(JOINT_SIN.stop, JOINT_SIN.stop + NUM_JOINTS)  # 308:337
CONTACT = slice(JOINT_COS.stop, JOINT_COS.stop + 2)  # 337:339

REPR_DIM = CONTACT.stop  # 339

# Where the object's 7-D pose sits inside a retargeting qpos, MuJoCo layout.
QPOS_OBJ = slice(7 + NUM_JOINTS, 7 + NUM_JOINTS + 7)  # 36:43 (g1), 38:45 (hu_d04)


def encode(qpos, fk, contact=None):
    """Retargeting `qpos` -> VLK representation.

    Args:
        qpos: [T, 7+NUM_JOINTS+7] MuJoCo layout,
            [x,y,z, qw,qx,qy,qz, joints, obj pos, obj quat].
            Published-dataset files must be reordered first (see preprocess_omomo.py --base-layout).
        fk: a `ForwardKinematics` built over `BODY_NAMES`.
        contact: [T, 2] wrist contact labels, or None to leave them zero.

    Returns:
        [T, REPR_DIM]
    """
    if qpos.shape[-1] != QPOS_OBJ.stop:
        raise ValueError(
            f"expected {QPOS_OBJ.stop}-dim qpos with an object "
            f"({NUM_JOINTS} joints), got {qpos.shape[-1]}"
        )
    if fk.num_bodies != NUM_BODIES:
        raise ValueError(f"fk must cover exactly {NUM_BODIES} bodies, has {fk.num_bodies}")

    T = qpos.shape[0]
    x = qpos.new_zeros(T, REPR_DIM)

    body_pos, body_rot = fk.from_qpos(qpos)  # [T,30,3], [T,30,3,3]
    x[:, BODY_POS] = body_pos.reshape(T, -1)
    x[:, BODY_ROT6D] = transforms.matrix_to_rotation_6d(body_rot).reshape(T, -1)

    q = qpos[:, 7 : 7 + NUM_JOINTS]
    x[:, JOINT_SIN] = torch.sin(q)
    x[:, JOINT_COS] = torch.cos(q)

    obj = qpos[:, QPOS_OBJ]
    x[:, OBJ_TRANS] = obj[:, 0:3]
    obj_rot = transforms.quaternion_to_matrix(obj[:, 3:7])  # wxyz, as MuJoCo stores it
    x[:, OBJ_ROT6D] = transforms.matrix_to_rotation_6d(obj_rot)

    if contact is not None:
        x[:, CONTACT] = contact.to(x.dtype)

    return x


def decode(x):
    """VLK representation -> its parts, plus a reconstructed `qpos`.

    The joint angles come back through `atan2(sin, cos)`, so they land in (-pi, pi].
    That is the range the G1's joints live in anyway, but note it is a projection:
    a generated (sin, cos) pair that isn't on the unit circle gets snapped onto it.

    The reconstructed qpos uses the generated root pose from `p`/`R` --- for a
    self-consistent sample it agrees with FK of the joint angles, and how far off it
    is is exactly what `--loss_w_fk` is there to shrink.
    """
    T = x.shape[0]
    body_pos = x[:, BODY_POS].reshape(T, NUM_BODIES, 3)
    body_rot = transforms.rotation_6d_to_matrix(x[:, BODY_ROT6D].reshape(T, NUM_BODIES, 6))
    q = torch.atan2(x[:, JOINT_SIN], x[:, JOINT_COS])
    obj_trans = x[:, OBJ_TRANS]
    obj_rot = transforms.rotation_6d_to_matrix(x[:, OBJ_ROT6D])

    qpos = x.new_zeros(T, QPOS_OBJ.stop)
    qpos[:, 0:3] = body_pos[:, 0]  # the root is body 0
    qpos[:, 3:7] = transforms.matrix_to_quaternion(body_rot[:, 0])  # wxyz
    qpos[:, 7 : 7 + NUM_JOINTS] = q
    qpos[:, QPOS_OBJ.start : QPOS_OBJ.start + 3] = obj_trans
    qpos[:, QPOS_OBJ.start + 3 : QPOS_OBJ.stop] = transforms.matrix_to_quaternion(obj_rot)

    return {
        "body_pos": body_pos,
        "body_rot": body_rot,
        "joint_angles": q,
        "obj_trans": obj_trans,
        "obj_rot": obj_rot,
        "contact": x[:, CONTACT],
        "qpos": qpos,
    }


def object_verts_world(qpos, rest_verts):
    """Object mesh vertices in world frame, per frame. [T, Nv, 3].

    `rest_verts` must come from the mesh the retargeting used --- for largebox that is
    `OmniRetarget_Dataset/models/largebox/largebox.obj`, NOT the same-topology but
    differently-scaled `rest_object_geo/largebox.ply` that HLI ships.
    """
    obj = qpos[:, QPOS_OBJ]
    rot = transforms.quaternion_to_matrix(obj[:, 3:7])  # [T,3,3]
    return torch.einsum("tij,vj->tvi", rot, rest_verts) + obj[:, None, 0:3]


def load_hand_points(assets_dir, num_points=512, seed=0, device="cpu", dtype=torch.float32):
    """Sampled hand-surface points in their own link frames.

    Returns [2, num_points, 3], left then right, matching `HAND_NAMES`.

    Where the robot ships hand meshes (the G1's rubber hands) the points are a fixed
    random subsample of the vertices -- the full meshes have ~135k each, far more than a
    contact test needs, and a fixed seed keeps it deterministic.

    Where it does not, the spec asks for a sphere instead and the points are spread over
    one of the given radius. HU_D04 is in that position: the hand meshes in its
    description package belong to a different revision of the hand and are not drawn, so
    its contact labels are an approximation of a hand-sized blob at the contact frame
    rather than a measurement against real geometry.
    """
    import os

    from manip.coarsenet.robots import SPEC

    cfg = SPEC["hand_points"]
    rng = np.random.default_rng(seed)

    if cfg["kind"] == "mesh":
        out = []
        for name in cfg["files"]:
            v = load_rest_verts(os.path.join(assets_dir, name), device=device, dtype=dtype)
            idx = rng.choice(len(v), size=min(num_points, len(v)), replace=False)
            out.append(v[torch.as_tensor(np.sort(idx), device=device)])
        return torch.stack(out, dim=0)

    if cfg["kind"] == "sphere":
        # Fibonacci sphere: even coverage without clustering at the poles, which a naive
        # uniform-angle sampling would give.
        i = np.arange(num_points, dtype=np.float64) + 0.5
        phi = np.arccos(1 - 2 * i / num_points)
        theta = np.pi * (1 + 5 ** 0.5) * i
        pts = np.stack([np.cos(theta) * np.sin(phi),
                        np.sin(theta) * np.sin(phi),
                        np.cos(phi)], axis=-1) * cfg["radius"]
        p = torch.as_tensor(pts, device=device, dtype=dtype)
        return torch.stack([p, p], dim=0)

    raise ValueError(f"unknown hand_points kind: {cfg['kind']!r}")


def hand_surface_distance(qpos, fk_hands, hand_points, rest_verts, chunk=32):
    """Nearest hand-surface-to-object-surface distance per frame. [T, 2], metres.

    Measuring from the hand *link origin* would be meaningless here: the rubber hand
    mesh runs out to 13.9 cm from its own origin, so no single origin-distance
    threshold corresponds to touching. Sampling the hand surface makes the number an
    actual gap, and lets the threshold stay at CHOIS's 2 cm.

    Args:
        fk_hands: `ForwardKinematics` over exactly `HAND_NAMES`.
        hand_points: [2, N, 3] from `load_hand_points`.
        rest_verts: [Nv, 3] object mesh in rest pose.
        chunk: frames per batch, to bound the [chunk, 2, N, Nv] distance tensor.
    """
    hand_pos, hand_rot = fk_hands.from_qpos(qpos)  # [T,2,3], [T,2,3,3]
    obj = object_verts_world(qpos, rest_verts)  # [T,Nv,3]

    dists = []
    for s in range(0, len(qpos), chunk):
        e = min(s + chunk, len(qpos))
        # Hand points into world: [c,2,N,3]
        pts = torch.einsum("tkij,knj->tkni", hand_rot[s:e], hand_points) + hand_pos[s:e, :, None, :]
        c, k, n, _ = pts.shape
        d = torch.cdist(pts.reshape(c * k, n, 3), obj[s:e, None].expand(-1, k, -1, -1).reshape(c * k, -1, 3))
        dists.append(d.amin(dim=(1, 2)).reshape(c, k))
    return torch.cat(dists, dim=0)


def compute_contact_labels(qpos, fk_hands, hand_points, rest_verts, threshold=0.02, chunk=32):
    """Binary wrist-object contact, [T, 2] float, left then right.

    `threshold` is CHOIS's contact threshold (`trainer_interaction_motion_diffusion.py`
    uses 0.02 m for its own contact loss), applied to a true surface gap.
    """
    d = hand_surface_distance(qpos, fk_hands, hand_points, rest_verts, chunk=chunk)
    return (d < threshold).to(qpos.dtype)


def load_rest_verts(mesh_path, device="cpu", dtype=torch.float32):
    """Rest-pose vertices of an object mesh. [Nv, 3].

    Goes through trimesh's format loaders rather than `trimesh.load_mesh`, which builds
    a full `Trimesh` and computes vertex normals --- and trimesh 3.23.5's normal code
    calls `ndarray.ptp()`, removed in numpy 2. Only vertices are needed here anyway.

    The loaders return one of two shapes depending on the trimesh version: a flat
    kwargs dict with `vertices` (3.x), or `{"geometry": {name: kwargs}, "graph": ...}`
    once the file is treated as a scene (4.x does this for largebox.obj). Handle both.
    """
    import os

    from trimesh.exchange import obj as trimesh_obj
    from trimesh.exchange import ply as trimesh_ply

    ext = os.path.splitext(mesh_path)[1].lower()
    loader = {".obj": trimesh_obj.load_obj, ".ply": trimesh_ply.load_ply}.get(ext)
    if loader is None:
        raise ValueError(f"unsupported mesh format: {ext}")

    with open(mesh_path, "rb") as f:
        data = loader(f)

    if "vertices" in data:
        verts = np.asarray(data["vertices"])
    elif "geometry" in data:
        parts = [np.asarray(kw["vertices"]) for kw in data["geometry"].values()]
        verts = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    else:
        raise ValueError(f"no vertices in {mesh_path} (loader returned {sorted(data)})")

    return torch.as_tensor(verts, device=device, dtype=dtype)
