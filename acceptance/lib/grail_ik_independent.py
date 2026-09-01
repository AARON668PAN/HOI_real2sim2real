"""Independent GRAIL IK measurements using MuJoCo scene kinematics.

This deliberately does not import ``draft_scripts/grail_ik_metrics.py``, the
PyTorch/URDF FK helper it uses, or the hand-IK measurement helpers.  Robot and
object poses are read back from MuJoCo after ``mj_forward`` and all box geometry
is recomputed here.
"""

from __future__ import annotations

import json
import os

import mujoco
import numpy as np


PALM_OFFSET = np.array([0.0, 0.0, -0.115], dtype=float)
RIGHT_PALM_AXIS = np.array([0.0, 1.0, 0.0], dtype=float)
FPS = 30.0


def _named_id(model, kind, name):
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise KeyError(f"{name!r} not found in MuJoCo model")
    return int(idx)


def _object_geom(model, proxy):
    exact = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, proxy)
    if exact >= 0:
        return int(exact)
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if proxy in name:
            return gid
    raise KeyError(f"proxy geom {proxy!r} not found")


def _wrist_collision_geoms(model, side="right"):
    bid = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_roll_link")
    return [
        gid
        for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) == bid
        and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)
    ]


def _box_signed_distance_and_outward(local, half):
    """Exact AABB signed distance plus outward normal at the nearest surface."""
    clipped = np.clip(local, -half, half)
    outside = local - clipped
    outside_norm = float(np.linalg.norm(outside))
    if outside_norm > 1e-12:
        signed = outside_norm
        outward = outside / outside_norm
    else:
        clearance = half - np.abs(local)
        axis = int(np.argmin(clearance))
        signed = -float(clearance[axis])
        outward = np.zeros(3, dtype=float)
        outward[axis] = 1.0 if local[axis] >= 0 else -1.0
    return signed, outward


def _segment(series, start, stop):
    x = np.asarray(series[start:stop], dtype=float)
    return {
        "frames": [int(start), int(stop)],
        "palm_surf_med_cm": round(float(np.median(x[:, 0])) * 100, 2),
        "palm_surf_p90_cm": round(float(np.percentile(x[:, 0], 90)) * 100, 2),
        "palm_angle_med_deg": round(float(np.median(x[:, 1])), 1),
        "hand_pen_min_cm": round(float(np.min(x[:, 2])) * 100, 2),
    }


def measure(npz_path, meta_path, repo="/home/limx/HOID", include_series=False):
    z = np.load(npz_path, allow_pickle=True)
    qpos = np.asarray(z["qpos"], dtype=float)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    scene = os.path.join(
        repo,
        "retargeting/models/hu_d04",
        f"hu_d04_31dof_w_{meta['proxy']}.xml",
    )
    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    if qpos.shape[1] != model.nq:
        raise ValueError(f"qpos width {qpos.shape[1]} != scene nq {model.nq}")

    wrist_bid = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_link")
    shoulder_bid = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")
    foot_bids = [
        _named_id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot_contact_{part}")
        for side in ("left", "right")
        for part in ("heel", "tip")
    ]
    obj_gid = _object_geom(model, meta["proxy"])
    hand_gids = _wrist_collision_geoms(model)
    if not hand_gids:
        raise RuntimeError("right wrist has no collision geoms")

    half = np.asarray(meta["dims"], dtype=float) / 2.0
    a, b = map(int, meta["window"])
    palm_sd = np.zeros(len(qpos), dtype=float)
    palm_angle = np.zeros(len(qpos), dtype=float)
    hand_distance = np.zeros(len(qpos), dtype=float)
    sole_z = np.zeros((len(qpos), 4), dtype=float)
    shoulder_box = np.zeros(len(qpos), dtype=float)
    fromto = np.zeros(6, dtype=float)

    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        wrist_R = data.xmat[wrist_bid].reshape(3, 3)
        palm = data.xpos[wrist_bid] + wrist_R @ PALM_OFFSET
        palm_normal = wrist_R @ RIGHT_PALM_AXIS
        box_R = data.geom_xmat[obj_gid].reshape(3, 3)
        box_t = data.geom_xpos[obj_gid]
        local = box_R.T @ (palm - box_t)
        palm_sd[t], outward_local = _box_signed_distance_and_outward(local, half)
        inward_world = -(box_R @ outward_local)
        palm_angle[t] = np.degrees(
            np.arccos(np.clip(float(np.dot(palm_normal, inward_world)), -1.0, 1.0))
        )

        pair_distances = [
            float(mujoco.mj_geomDistance(model, data, gid, obj_gid, 0.20, fromto))
            for gid in hand_gids
        ]
        hand_distance[t] = min(pair_distances)
        sole_z[t] = data.xpos[foot_bids, 2]

        shoulder_local = box_R.T @ (data.xpos[shoulder_bid] - box_t)
        shoulder_box[t] = float(
            np.linalg.norm(shoulder_local - np.clip(shoulder_local, -half, half))
        )

    # Actuated joints only.  Object translation/quaternion are not joint speed.
    joint_speed = np.abs(np.diff(qpos[:, 7:38], axis=0)) * FPS
    window = slice(a, b)
    late = slice(181, min(230, b))
    reach = shoulder_box[late]
    summary = {
        "palm_surf_med_cm": round(float(np.median(palm_sd[window])) * 100, 2),
        "palm_surf_p90_cm": round(float(np.percentile(palm_sd[window], 90)) * 100, 2),
        "palm_surf_min_cm": round(float(np.min(palm_sd[window])) * 100, 2),
        "palm_angle_med_deg": round(float(np.median(palm_angle[window])), 1),
        "hand_pen_min_cm": round(float(np.min(hand_distance[window])) * 100, 2),
        "joint_speed_max_rad_s": round(float(np.max(joint_speed)), 2),
        "sole_z_min_cm": round(float(np.min(sole_z)) * 100, 2),
        "early_segment": _segment(
            np.column_stack([palm_sd, palm_angle, hand_distance]), 97, min(134, b)
        ),
        "late_segment": _segment(
            np.column_stack([palm_sd, palm_angle, hand_distance]), 181, min(230, b)
        ),
        "late_shoulder_to_box_cm": {
            "min": round(float(np.min(reach)) * 100, 2),
            "median": round(float(np.median(reach)) * 100, 2),
            "max": round(float(np.max(reach)) * 100, 2),
        },
        "arm_chain_to_wrist_cm": 56.76,
        "frames": int(len(qpos)),
        "window": [a, b],
        "method": "MuJoCo body/geom poses + independent AABB and geom-distance implementation",
    }
    if include_series:
        sample_frames = list(range(a, b, 4))
        if sample_frames[-1] != b - 1:
            sample_frames.append(b - 1)
        summary["series_every_4_frames"] = [
            {
                "frame": int(t),
                "palm_surf_cm": round(float(palm_sd[t]) * 100, 2),
                "palm_angle_deg": round(float(palm_angle[t]), 1),
                "hand_distance_cm": round(float(hand_distance[t]) * 100, 2),
            }
            for t in sample_frames
        ]
    return summary

