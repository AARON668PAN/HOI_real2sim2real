"""Lexicographic arm IK after the full SQP trajectory.

The Laplacian matches shape and has no absolute hand target. This step moves
arm DoFs only (legs / feet / base frozen) so that:

  1. `hand_contact` xpos meets the human wrist in the robot's object frame;
  2. the palm plane faces the object (palm normal = −object outward at the
     target). Twist around that normal is free;
  3. the wrist_roll collision mesh does not go through the object
     (one-sided; no clearance magnet).

HU_D04 has no finger joints — "fingers" are the baked wrist_roll mesh.
Palm local axis is −Y on the left, +Y on the right (T-pose palms face the
thighs; same convention as the box-fit scripts).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

import mujoco

from .mesh_utils import transform_points_local_to_world, transform_points_world_to_local

ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_yaw",
    "wrist_pitch",
    "wrist_roll",
)
_SIDES = (("L_Wrist", "left"), ("R_Wrist", "right"))
# Outward from the palm (the direction a press would go).
_PALM_LOCAL = {
    "L_Wrist": np.array([0.0, -1.0, 0.0]),
    "R_Wrist": np.array([0.0, 1.0, 0.0]),
}


@dataclass
class ArmIkSpec:
    adr: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    hid: int
    palm_axis: np.ndarray
    hand_gids: tuple[int, ...]


@dataclass
class HandIkScene:
    specs: dict[str, ArmIkSpec]
    obj_gid: int
    obj_lo: np.ndarray
    obj_hi: np.ndarray


def _object_geom_id(model, object_name: str) -> int:
    if not object_name or object_name == "ground":
        return -1
    hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, object_name)
    if hid >= 0:
        return int(hid)
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if object_name in name:
            return int(g)
    return -1


def _mesh_aabb(model, gid: int) -> tuple[np.ndarray, np.ndarray]:
    mid = int(model.geom_dataid[gid])
    if mid < 0:
        size = np.asarray(model.geom_size[gid], dtype=float)
        return -size, size
    v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    V = np.asarray(model.mesh_vert[v0:v0 + nv], dtype=float)
    return V.min(0), V.max(0)


def _hand_collision_geoms(model, side: str) -> tuple[int, ...]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_roll_link")
    if bid < 0:
        return ()
    out = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != bid:
            continue
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue
        out.append(int(g))
    return tuple(out)


def cache_arm_ik(model, q_a_indices, q_a_lb, q_a_ub, hand_links, object_name: str = "") -> HandIkScene:
    """Per-hand addresses, palm axis, collision geoms, and the object AABB."""
    specs = {}
    for key, side in _SIDES:
        if key not in hand_links:
            continue
        adr, lo, hi = [], [], []
        for jn in ARM_JOINTS:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{jn}_joint")
            if j < 0:
                continue
            a = int(model.jnt_qposadr[j])
            slot = np.where(q_a_indices == a)[0]
            if slot.size == 0:
                continue
            adr.append(a)
            lo.append(float(q_a_lb[int(slot[0])]))
            hi.append(float(q_a_ub[int(slot[0])]))
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand_links[key])
        if hid < 0 or not adr:
            continue
        specs[key] = ArmIkSpec(
            adr=np.asarray(adr, dtype=int),
            lo=np.asarray(lo),
            hi=np.asarray(hi),
            hid=int(hid),
            palm_axis=_PALM_LOCAL[key].copy(),
            hand_gids=_hand_collision_geoms(model, side),
        )
    obj_gid = _object_geom_id(model, object_name)
    if obj_gid >= 0:
        obj_lo, obj_hi = _mesh_aabb(model, obj_gid)
    else:
        obj_lo = obj_hi = np.zeros(3)
    return HandIkScene(specs=specs, obj_gid=obj_gid, obj_lo=obj_lo, obj_hi=obj_hi)


def human_wrist_world(human_joints, demo_joints, object_pose_demo, object_pose_aug, key,
                      snap_aabb=None, snap_margin=0.0):
    """Human wrist in the *robot's* object frame, expressed in world.

    Demo and augmented poses are MuJoCo order [x, y, z, qw, qx, qy, qz]. The
    target is the human wrist's coordinates in the original object, pushed
    back out through the pose the robot is actually holding -- so a 40 cm
    object lift still has a grip on the raised box, not 40 cm under it.

    `snap_aabb=(lo, hi)` additionally projects the object-frame point onto the
    object surface (see snap_local_to_aabb) -- the GRAB small-object fix.
    """
    if key not in demo_joints:
        return None
    idx = demo_joints.index(key)
    p_w = np.asarray(human_joints[idx], dtype=float)
    local = transform_points_world_to_local(
        object_pose_demo[3:7], object_pose_demo[0:3], p_w.reshape(1, 3)
    )[0]
    if snap_aabb is not None:
        local = snap_local_to_aabb(local, snap_aabb[0], snap_aabb[1], snap_margin)
    return transform_points_local_to_world(
        object_pose_aug[3:7], object_pose_aug[0:3], local.reshape(1, 3)
    )[0]


def snap_local_to_aabb(local, lo, hi, margin=0.0):
    """Project an object-frame point onto the object's AABB surface (+ margin out).

    The GRAB grip fix, position-only: the demo human held small objects in the
    FINGERS, so the wrist's object-frame coordinates sit ~10 cm outside the
    surface; the robot's stub hand tracking that point carries the object at a
    float. Snapping the target to the surface puts the palm ON the object. A
    point already inside the AABB is left alone. During a rigid demo carry the
    input point is constant in the object frame, so the snapped target is too --
    rigid follow needs no anchor.
    """
    local = np.asarray(local, dtype=float)
    clamped = np.minimum(np.maximum(local, lo), hi)
    delta = local - clamped
    d = float(np.linalg.norm(delta))
    if d <= 1e-9:
        return local                       # inside: leave as-is
    return clamped + (margin / d) * delta if margin else clamped


def aabb_outward(lo, hi, local):
    """Unit outward normal of the AABB face nearest `local` (object frame)."""
    local = np.asarray(local, dtype=float)
    clamped = np.minimum(np.maximum(local, lo), hi)
    delta = local - clamped
    if float(np.dot(delta, delta)) > 1e-12:
        n = delta
    else:
        dist = np.concatenate([local - lo, hi - local])
        k = int(np.argmin(dist))
        n = np.zeros(3)
        if k < 3:
            n[k] = -1.0
        else:
            n[k - 3] = 1.0
    return n / (np.linalg.norm(n) + 1e-12)


def palm_desired_world(model, data, scene: HandIkScene, target):
    """World direction the palm should face: onto the object, at `target`."""
    if scene.obj_gid < 0:
        return None
    R = data.geom_xmat[scene.obj_gid].reshape(3, 3)
    t = data.geom_xpos[scene.obj_gid]
    local = R.T @ (np.asarray(target, dtype=float) - t)
    n_out = aabb_outward(scene.obj_lo, scene.obj_hi, local)
    return -(R @ n_out)


def _hand_penetration(model, data, hand_gids, obj_gid, margin):
    """Positive when the hand mesh is inside the object by more than `margin`."""
    if obj_gid < 0 or not hand_gids:
        return 0.0
    fromto = np.zeros(6, dtype=float)
    worst = 0.0
    for gid in hand_gids:
        dist = float(mujoco.mj_geomDistance(model, data, gid, obj_gid, 0.05, fromto))
        worst = max(worst, margin - dist)
    return worst


def solve_arm(
    model,
    data,
    q,
    spec: ArmIkSpec,
    target,
    prev,
    *,
    palm_desired=None,
    w_palm: float = 0.05,
    obj_gid: int = -1,
    w_pen: float = 80.0,
    pen_margin: float = 0.002,
    smooth=1e-2,
    anchor=1e-2,
    max_iter=80,
    finger_desired=None,
    w_finger: float = 0.0,
    step_max=None,
    w_pos: float = 1.0,
):
    """Move one arm's 7 DoFs. Position is the primary term; palm / pen are extras."""
    adr, lo, hi, hid = spec.adr, spec.lo, spec.hi, spec.hid
    q = np.asarray(q, dtype=float).copy()
    anc = q[adr].copy()
    x0 = np.clip(anc if prev is None else np.asarray(prev, dtype=float), lo, hi)
    n_des = None if palm_desired is None else np.asarray(palm_desired, dtype=float)
    f_des = None if finger_desired is None else np.asarray(finger_desired, dtype=float)
    FINGER_LOCAL = np.array([0.0, 0.0, -1.0])     # wrist frame: fingertips lie at the most negative z

    def err(x):
        q[adr] = x
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        e = w_pos * float(np.sum((data.xpos[hid] - target) ** 2))
        if n_des is not None and w_palm:
            n = data.xmat[hid].reshape(3, 3) @ spec.palm_axis
            e += w_palm * (1.0 - float(np.dot(n, n_des))) ** 2
        if f_des is not None and w_finger:
            f = data.xmat[hid].reshape(3, 3) @ FINGER_LOCAL
            e += w_finger * (1.0 - float(np.dot(f, f_des))) ** 2
        if w_pen and spec.hand_gids:
            pen = _hand_penetration(model, data, spec.hand_gids, obj_gid, pen_margin)
            if pen > 0.0:
                e += w_pen * pen * pen
        if smooth and prev is not None:
            e += smooth * float(np.sum((x - prev) ** 2))
        if anchor:
            e += anchor * float(np.sum((x - anc) ** 2))
        return e

    blo, bhi = lo, hi
    if step_max is not None:      # rate limit: |q - q_prev| <= step_max per frame (first frame: around the SQP pose)
        blo = np.maximum(lo, x0 - step_max)
        bhi = np.minimum(hi, x0 + step_max)
    r = minimize(
        err,
        x0,
        method="L-BFGS-B",
        bounds=list(zip(blo, bhi)),
        options={"maxiter": max_iter, "ftol": 1e-12},
    )
    q[adr] = np.clip(r.x, blo, bhi)
    return q, q[adr].copy()
