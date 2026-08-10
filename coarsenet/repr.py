"""The HU_D04 motion representation, and conversion to/from retargeting `qpos`.

One entry per degree of freedom the robot actually has, and nothing else:

  [ 0: 3]  object translation
  [ 3: 9]  object rotation, 6D
  [ 9:12]  root position            -- the freejoint's translation
  [12:18]  root orientation, 6D     -- the freejoint's rotation
  [18:49]  sin(q), 31 joints
  [49:80]  cos(q), 31 joints
  [80:82]  wrist contact labels, left/right
  [82:86]  feet-floor contact labels, L-heel L-tip R-heel R-tip
                                                                    total 86

VLK appendix A.3 writes the robot half as `[p, R, sin(q), cos(q)]` with `p` and `R` over
every body, and this port followed that literally to 365 dimensions before measuring what
those channels do. They do nothing. `decode` builds `qpos` from the root pose and the
joint angles alone, so perturbing the other 31 bodies' positions or rotations leaves the
played motion bit-identical -- 279 of 365 channels could not reach the output, while the
uniform diffusion L1 spent 76% of its gradient on them and left the 62 joint-angle
channels that drive the robot with 17%. The hip then landed 1.33 rad (76 deg) from ground
truth, which is about what you would expect of a quantity nothing is asking to be right.

The rationale for keeping them had been that geometric losses want explicit world
positions to act on. That turned out to be vacuous: every geometric loss here acts on
FK of `q`, never on the stored positions, so the channels were neither read nor written by
anything that mattered. FK is exact and cheap, so world positions are computed where they
are needed instead of carried.

CHOIS does not have this problem, which is why copying its shape was misleading: SMPL is
driven by its joint rotations, so 204 of its 220 channels are load-bearing.

Two choices that do carry their weight:

  * rotations are 6D rather than quaternions or Euler -- continuous over SO(3), no
    double cover, no gimbal lock;
  * joint angles travel as `(sin, cos)`, the SO(2) case of the same argument, so the
    network never sees the wrap-around at +-pi. A 1-DoF revolute joint does not want a
    6D encoding: that would reintroduce exactly the redundancy removed above.
"""

import numpy as np
import pytorch3d.transforms as transforms
import torch

from manip.coarsenet.fk import NUM_JOINTS, BODY_NAMES
from manip.coarsenet.robots import SPEC

NUM_BODIES = len(BODY_NAMES)  # 32; the count FK returns, not the count stored here

# Centre of each joint's legal interval, radians. See `fold_to_joint_range`.
_RANGE_DEG = SPEC.get("joint_range_deg")
if _RANGE_DEG is not None and len(_RANGE_DEG) != NUM_JOINTS:
    raise ValueError(f"joint_range_deg has {len(_RANGE_DEG)} entries, need {NUM_JOINTS}")
_JOINT_CENTRE = (
    None if _RANGE_DEG is None
    else torch.deg2rad(torch.tensor([(lo + hi) / 2.0 for lo, hi in _RANGE_DEG]))
)


def fold_to_joint_range(q):
    """Shift each joint angle by a multiple of 2*pi into its own legal interval.

    `atan2` recovers an angle in (-pi, pi], which is the wrong branch for the four
    HU_D04 shoulder joints whose limits cross that boundary (see `robots.py`). A true
    185 deg comes back as -175 and reads as 180 deg outside its own lower bound --
    the pose is identical, the number is not, and anything that checks limits or
    computes a limit penalty sees a violation that is not there.

    Every range is narrower than 360 deg, so at most one representative `q + 2*pi*k`
    can be legal and it is the one nearest the range's centre. For a joint whose range
    already fits inside (-pi, pi] -- 27 of HU_D04's 31, and all of the G1's -- k comes
    out 0 and this is a no-op. `round` contributes no gradient, so the shift is treated
    as the constant it is.
    """
    if _JOINT_CENTRE is None:
        return q
    c = _JOINT_CENTRE.to(device=q.device, dtype=q.dtype)
    return q + 2 * np.pi * torch.round((c - q) / (2 * np.pi))

OBJ_TRANS = slice(0, 3)
OBJ_ROT6D = slice(3, 9)
# The root only. `decode` needs its position and orientation to fill the freejoint;
# every other body's world pose is FK of the joint angles and is computed where used.
ROOT_POS = slice(9, 12)
ROOT_ROT6D = slice(ROOT_POS.stop, ROOT_POS.stop + 6)
JOINT_SIN = slice(ROOT_ROT6D.stop, ROOT_ROT6D.stop + NUM_JOINTS)  # 279:308
JOINT_COS = slice(JOINT_SIN.stop, JOINT_SIN.stop + NUM_JOINTS)  # 308:337
CONTACT = slice(JOINT_COS.stop, JOINT_COS.stop + 2)  # 337:339, wrists
# Feet-floor contact, one label per sole contact frame group: left heel/tip, right
# heel/tip. RefineNet carries these (`build_fine_interaction_trainer` adds 4 for "Feet
# floor contact"); CoarseNet does not, which is why the official CoarseNet sets
# `--loss_w_feet=1` and never produces the loss -- `use_feet_contact=False` means
# `loss_dict.get("loss_feet", 0)` is always 0 there. Ours carries them from the start,
# because measurement says the feet are what is wrong: sliding runs 480-908 cm against
# ground truth's 140, in every configuration, with nothing in the loss watching it.
CONTACT_FEET = slice(CONTACT.stop, CONTACT.stop + 4)

REPR_DIM = CONTACT_FEET.stop  # 86 (hu_d04: 31 joints), 80 (g1: 29 joints)

# Where the object's 7-D pose sits inside a retargeting qpos, MuJoCo layout.
QPOS_OBJ = slice(7 + NUM_JOINTS, 7 + NUM_JOINTS + 7)  # 36:43 (g1), 38:45 (hu_d04)


def object_ref_rot(qpos):
    """The object's orientation at frame 0, as a rotation matrix. [3, 3]

    `OBJ_ROT6D` stores rotation *relative* to this, so it has to travel alongside the
    window. It is not in the representation: relative-to-frame-0 makes frame 0 the
    identity by construction, so a channel holding it would be a constant carrying no
    information, and the initial orientation -- which is part of the task spec and part of
    the conditioning -- would be lost. CHOIS keeps it out of the prediction the same way,
    reading `reference_obj_rot_mat` from the data dict rather than from `model_out`.
    """
    return transforms.quaternion_to_matrix(qpos[0:1, QPOS_OBJ.start + 3:QPOS_OBJ.stop])[0]


def encode(qpos, fk, contact=None, feet=None):
    """Retargeting `qpos` -> VLK representation.

    Args:
        qpos: [T, 7+NUM_JOINTS+7] MuJoCo layout,
            [x,y,z, qw,qx,qy,qz, joints, obj pos, obj quat].
            Published-dataset files must be reordered first (see preprocess_omomo.py --base-layout).
        fk: a `ForwardKinematics` built over `BODY_NAMES`.
        contact: [T, 2] wrist contact labels, or None to leave them zero.
        feet: [T, 4] feet-floor contact labels, or None to leave them zero.

    Returns:
        [T, REPR_DIM]. Object rotation is relative to frame 0 -- pair it with
        `object_ref_rot(qpos)` and pass that to `decode`.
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

    # The root pose comes straight from the qpos freejoint rather than through FK: FK
    # would return the same thing, and reading it directly keeps encode independent of
    # whether `fk`'s body list happens to start at the root.
    x[:, ROOT_POS] = qpos[:, 0:3]
    x[:, ROOT_ROT6D] = transforms.matrix_to_rotation_6d(
        transforms.quaternion_to_matrix(qpos[:, 3:7]))

    q = qpos[:, 7 : 7 + NUM_JOINTS]
    x[:, JOINT_SIN] = torch.sin(q)
    x[:, JOINT_COS] = torch.cos(q)

    obj = qpos[:, QPOS_OBJ]
    x[:, OBJ_TRANS] = obj[:, 0:3]
    obj_rot = transforms.quaternion_to_matrix(obj[:, 3:7])  # wxyz, as MuJoCo stores it
    # Relative to frame 0, following `pred_obj_rot_mat = pred_rel @ ref`. Measured over 700
    # windows of this corpus, the absolute orientation in the canonical frame is close to
    # uniform on SO(3) -- median rotation angle 124.6 deg, against 126 for a random
    # rotation -- so an absolute encoding asks the network to cover the whole group. The
    # relative one has median 43.1 deg: it is the distribution of "how far the object
    # turned during this window", which is what the motion is actually about.
    ref = obj_rot[0:1]
    x[:, OBJ_ROT6D] = transforms.matrix_to_rotation_6d(obj_rot @ ref.transpose(1, 2))

    if contact is not None:
        x[:, CONTACT] = contact.to(x.dtype)
    if feet is not None:
        x[:, CONTACT_FEET] = feet.to(x.dtype)

    return x


def decode(x, obj_ref_rot=None):
    """VLK representation -> its parts, plus a reconstructed `qpos`.

    The joint angles come back through `atan2(sin, cos)` and are then folded into each
    joint's own legal interval by `fold_to_joint_range` -- (-pi, pi] is the range the
    G1's joints live in but not HU_D04's, four of whose shoulder limits cross it. Note
    it is still a projection: a generated (sin, cos) pair that isn't on the unit circle
    gets snapped onto it.

    The reconstructed qpos uses the generated root pose from `p`/`R` --- for a
    self-consistent sample it agrees with FK of the joint angles, and how far off it
    is is exactly what `--loss_w_fk` is there to shrink.
    """
    T = x.shape[0]
    root_pos = x[:, ROOT_POS]
    root_rot = transforms.rotation_6d_to_matrix(x[:, ROOT_ROT6D])
    q = fold_to_joint_range(torch.atan2(x[:, JOINT_SIN], x[:, JOINT_COS]))
    obj_trans = x[:, OBJ_TRANS]
    obj_rot = transforms.rotation_6d_to_matrix(x[:, OBJ_ROT6D])
    if obj_ref_rot is not None:
        obj_rot = obj_rot @ obj_ref_rot[None].to(obj_rot.dtype)
    else:
        raise ValueError(
            "decode needs obj_ref_rot: OBJ_ROT6D is relative to the object's frame-0 "
            "orientation (see object_ref_rot), so without the reference the object comes "
            "back rotated by an arbitrary amount and nothing downstream will notice.")

    qpos = x.new_zeros(T, QPOS_OBJ.stop)
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = transforms.matrix_to_quaternion(root_rot)  # wxyz
    qpos[:, 7 : 7 + NUM_JOINTS] = q
    qpos[:, QPOS_OBJ.start : QPOS_OBJ.start + 3] = obj_trans
    qpos[:, QPOS_OBJ.start + 3 : QPOS_OBJ.stop] = transforms.matrix_to_quaternion(obj_rot)

    return {
        "root_pos": root_pos,
        "root_rot": root_rot,
        "joint_angles": q,
        "obj_trans": obj_trans,
        "obj_rot": obj_rot,
        "contact": x[:, CONTACT],
        "feet_contact": x[:, CONTACT_FEET],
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
