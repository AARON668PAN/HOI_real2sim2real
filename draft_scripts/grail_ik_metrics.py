"""Grasp metrics for a GRAIL solve against its proxy box -- one implementation.

    python draft_scripts/grail_ik_metrics.py --npz a.npz --meta a_meta.json [--box-from other.npz] --json

  palm_surf_med_cm / _p90 / _min   palm centre (wrist_roll + (0,0,-0.115)) to the box
                                   surface, in-window; negative = centre inside the box
  palm_angle_med_deg               angle between the palm normal (hand_ik._PALM_LOCAL) and
                                   the inward normal of the nearest box face
  hand_pen_min_cm                  min over the window of (hand mesh -> box) mujoco geom
                                   distance, via hand_ik._hand_penetration (negative = inside)
  joint_speed_max_rad_s            whole clip, actuated joints
  sole_z_min_cm                    utils.carve.robot_pass foot-contact-tip z minimum

`--box-from` evaluates a solve that has no object of its own (robot-only) against the
box trajectory of another solve of the same clip.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

import mujoco                                                        # noqa: E402
from HOI.utils import paths                                          # noqa: E402
from HOI.utils.fk import ForwardKinematics                           # noqa: E402
from HOI.utils.paths import URDF                                     # noqa: E402
from retargeting.utils.carve import FOOT_FRAMES, robot_pass          # noqa: E402
from retargeting.utils.hand_ik import (_PALM_LOCAL, _hand_collision_geoms,   # noqa: E402
                                       _hand_penetration, _object_geom_id)

PALM_OFF = np.array([0.0, 0.0, -0.115])
WRIST_BODY = {"left": 24, "right": 31}


def measure(npz, meta, box_from=None):
    z = np.load(npz, allow_pickle=True)
    q = np.asarray(z["qpos"], float)
    m = json.load(open(meta))
    half = np.asarray(m["dims"], float) / 2
    a, b = m["window"]
    side = m.get("side", "right")
    key = "R_Wrist" if side == "right" else "L_Wrist"
    if box_from:
        q = q.copy()
        q[:, 38:45] = np.load(box_from, allow_pickle=True)["qpos"][:, 38:45]

    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
    pos, rot = pos.numpy(), rot.numpy()
    Rw = rot[:, WRIST_BODY[side]]
    palm = pos[:, WRIST_BODY[side]] + np.einsum("tij,j->ti", Rw, PALM_OFF)
    normal = Rw @ _PALM_LOCAL[key]

    bt = q[:, 38:41]
    bR = Rotation.from_quat(q[:, [42, 43, 44, 41]]).as_matrix()
    loc = np.einsum("tji,tj->ti", bR, palm - bt)
    out = np.abs(loc) - half
    sd = np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(1), 0)
    face = np.argmax(np.abs(loc) / half, axis=1)
    fn = np.zeros_like(loc)
    fn[np.arange(len(loc)), face] = np.sign(loc[np.arange(len(loc)), face])
    ang = np.degrees(np.arccos(np.clip(-(np.einsum("tij,tj->ti", bR, fn) * normal).sum(1), -1, 1)))

    # hand mesh vs box: the solver's own penetration query on the proxy scene
    xml = os.path.join(HOID, "retargeting/models/hu_d04", f"hu_d04_31dof_w_{m['proxy']}.xml")
    ms = mujoco.MjModel.from_xml_path(xml)
    ds = mujoco.MjData(ms)
    gids = _hand_collision_geoms(ms, side)
    obj_gid = _object_geom_id(ms, m["proxy"])          # same resolution as the solver's IK
    pen = []
    for t in range(a, b):
        ds.qpos[:] = q[t]
        mujoco.mj_forward(ms, ds)
        pen.append(_hand_penetration(ms, ds, gids, obj_gid, 0.0))       # >0 inside
    dq = np.abs(np.diff(q[:, 7:], axis=0)).max(1) * 30

    mr = mujoco.MjModel.from_xml_path(paths.MJCF)
    dr = mujoco.MjData(mr)
    fids = [mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}") for s, p in FOOT_FRAMES]
    wids = [mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link") for s in ("left", "right")]
    fz, *_ = robot_pass(q, mr, dr, fids, wids)
    return {
        "palm_surf_med_cm": round(float(np.median(sd[a:b])) * 100, 2),
        "palm_surf_p90_cm": round(float(np.percentile(sd[a:b], 90)) * 100, 2),
        "palm_surf_min_cm": round(float(sd[a:b].min()) * 100, 2),
        "palm_angle_med_deg": round(float(np.median(ang[a:b])), 1),
        "hand_pen_min_cm": round(-float(max(pen)) * 100, 2),
        "joint_speed_max_rad_s": round(float(dq.max()), 2),
        "sole_z_min_cm": round(float(fz.min()) * 100, 2),
        "frames": int(len(q)), "window": [a, b],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--box-from", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    r = measure(args.npz, args.meta, args.box_from)
    print(json.dumps(r) if args.json else "\n".join(f"{k:24s} {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
