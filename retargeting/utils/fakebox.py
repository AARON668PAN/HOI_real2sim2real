"""Rigid palm-mounted fake box: the virtual object for object-less corpora.

BONES ships professional mocap with a `hands` label but NO object poses; this
module manufactures the object. The box is welded to the holding palm for the
whole clip (accepted policy 2026-08-27: carry clips are pure holds, nothing to
pick or place), sized by a small taxonomy, and oriented so a hand could
actually grasp it.

Geometry, both constants review-driven (2026-08-27):

  palm centre   the mount rides the wrist body at local (0, 0, -0.115). The
                hand mesh spans z -0.156..-0.06 in the wrist frame, so the
                pilots' -0.058 sat at the hand BASE and read as "object stuck
                to the wrist joint".
  knuckle line  the box LONG axis lies along the hand's local x (levelled), so
                a bar rests ACROSS the palm like a carried stick; the palm
                presses on the box's y face at (SY/2 + 5 mm). The pilots'
                world-levelled construction pointed the long axis out of the
                palm sideways -- ungraspable.

The anchor frame (where the box orientation is frozen relative to the hand) is
the most-forward-reach frame of the clip. VARIANTS is the boxify_v10 taxonomy
minus `bigbox` (dropped as oversized). The v3 grasp refinement -- canonical
grasp frame + arm-IK re-solve (onehand_grasp.py, in git history before 2026-09-04) --
is the known upgrade path when rigid mounting is not enough.
"""
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF

from .assets import MODELS, _write_scene_xml, _write_urdf

PALM_OFF = torch.tensor([0.0, 0.0, -0.115])
HAND_BODY = {"left": 24, "right": 31}

VARIANTS = {
    "fakebox_cube": (0.08, 0.08, 0.08),
    "fakebox_bar": (0.26, 0.06, 0.05),
}

_FK = None


def _fk():
    global _FK
    if _FK is None:
        _FK = ForwardKinematics(URDF)
    return _FK


def mount_box(qpos, side="right", dims=(0.08, 0.08, 0.08)):
    """qpos [T, 45] -> copy with the object slot (38:45) carrying the box."""
    hb = HAND_BODY[side]
    palm_sign = 1.0 if side == "right" else -1.0
    with torch.no_grad():
        pos, rot = _fk().from_qpos(torch.as_tensor(qpos[:, :45],
                                                   dtype=torch.float32))
    p_hc = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], PALM_OFF)) \
        .numpy().astype(float)
    R_hc = rot[:, hb].numpy().astype(float)

    yaw = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]
    fwd = (np.cos(yaw) * (p_hc[:, 0] - qpos[:, 0])
           + np.sin(yaw) * (p_hc[:, 1] - qpos[:, 1]))
    a0 = int(np.argmax(fwd))

    n_w = R_hc[a0] @ np.array([0.0, palm_sign, 0.0])      # palm normal, world
    x_h = R_hc[a0] @ np.array([1.0, 0.0, 0.0])            # knuckle line, world
    # Palm-orthogonal weld (review 2026-08-28): the box y FACE normal equals
    # the palm normal EXACTLY, so the face is flush on the palm; the knuckle
    # line is only orthogonalised against it. The earlier world-levelled
    # construction traded flushness for a level box and read as "cube sitting
    # obliquely on the palm". Levelling is the task layer's job now.
    yb = -n_w / (np.linalg.norm(n_w) + 1e-9)
    xb = x_h - np.dot(x_h, yb) * yb
    xb /= np.linalg.norm(xb) + 1e-9
    zb = np.cross(xb, yb)
    R_box0 = np.stack([xb, yb, zb], axis=1)

    R_rel = R_hc[a0].T @ R_box0
    p_rel = R_hc[a0].T @ (n_w * (dims[1] / 2 + 0.005))
    p_box = p_hc + np.einsum("tij,j->ti", R_hc, p_rel)
    R_box = R_hc @ R_rel
    q_box = Rotation.from_matrix(R_box).as_quat()[:, [3, 0, 1, 2]]

    out = qpos.copy()
    out[:, 38:41] = p_box
    out[:, 41:45] = q_box
    return out


def ensure_fakebox_assets(variant, dims=None):
    """Mesh + URDF + robot+object MJCF for a box. Idempotent.

    `variant` names a VARIANTS entry, or -- with `dims` given -- any box (the
    GRAIL per-clip proxy boxes sized from the contact cloud use this).
    """
    import trimesh
    dims = VARIANTS[variant] if dims is None else tuple(float(x) for x in dims)
    dest = os.path.join(MODELS, variant)
    mesh_path = os.path.join(dest, f"{variant}.obj")
    if not os.path.isfile(mesh_path):
        os.makedirs(dest, exist_ok=True)
        trimesh.creation.box(extents=dims).export(mesh_path)
    _write_urdf(variant, os.path.join(dest, f"{variant}.urdf"))
    xml = _write_scene_xml(variant)
    # The largebox template ships a translucent blue-white object; fake boxes
    # render opaque amber so the mount reads instantly in review videos.
    s = open(xml).read()
    amber = s.replace('rgba="0.7 0.8 0.9 0.7"', 'rgba="1.0 0.72 0.12 1"')
    if amber != s:
        open(xml, "w").write(amber)
    return mesh_path
