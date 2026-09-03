"""Objectize LIMX real-robot bags (single-hand tabletop pick-and-place) into carve-schema clips.

Input  data/raw/limx_bag/<object>/<name>.npz  (retargeting/scripts/limx_bag_extract.py, run on the data server)
           q [T,31] joints @30 Hz in MuJoCo order | grip_l/grip_r [T,6] brainco finger flexion 0-100 | t [T]
       data/raw/limx_bag/<object>/<name>.json   n_close_l/r, first_close, release, ... (30 Hz indices)

Root   the bags carry no measured base pose (the box session has a WBT estimate, and replaying it slips the
       feet 8-17 cm), so the root is rebuilt from the FIXED FEET: FK with an identity root, the two
       ankle_roll frames give the ground orientation (their mean rotation) and the sole points
       (ankle + (0, 0, -0.0625), the MJCF foot_contact_center offset); the root is placed so the mean sole
       sits at the origin, level, yaw-aligned to the feet. Feet are pinned by construction.

Object no tracking either. utils.fakebox.mount_box welds a fake box to the LEFT palm over the hold
       [first_close, release); before the hold the box rests at its first-hold pose, after release at its
       last-hold pose. Variant per source object in VARIANT_OF (cube-like -> fakebox_cube, bottle/box -> bar).

Filter (accepted 2026-09-01: "二次闭合的直接筛选掉"): exactly one left closure, right never closes,
       finger flexion >= 30, hold >= MIN_HOLD frames, hand open at the end.

Output data/processed/carry/limx_bag_<segment>/<variant>/<object>-<name>__c0.npz
           {qpos [T,45], contact [T,2], feet [T,4], fps}  -- dataset.build consumes it unchanged.
       segment=hold  the hold span only, contact == 1 throughout (CarryNet convention, like BONES)
       segment=full  the whole episode, contact time-varying (approach 0 / hold 1 / release 0)
       Seq stem is "<object>-<name>" (single underscores inside), so build's per-stem split keeps
       both segments of one take together and never splits on the object.

    MUJOCO_GL=disable python -m retargeting.scripts.objectize_limx_bag --segment hold
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from HOI.utils.fk import BODY_NAMES, ForwardKinematics            # noqa: E402
from HOI.utils.paths import URDF                                  # noqa: E402
from retargeting.utils.fakebox import (VARIANTS, ensure_fakebox_assets,  # noqa: E402
                                       mount_box)

RAW = os.path.join(_HOID, "data/raw/limx_bag")
OUT = os.path.join(_HOID, "data/processed/carry/limx_bag_{segment}")
FPS = 30.0
SOLE = np.array([0.0, 0.0, -0.0625])          # foot_contact_center in the ankle_roll frame
MIN_HOLD = 30                                  # frames (1 s)
MIN_GRIP = 30.0                                # brainco flexion units
VARIANT_OF = {
    "box": "fakebox_bar", "bottle": "fakebox_bar",
    "pink_cube": "fakebox_cube", "blue_cube": "fakebox_cube", "pink_cube_to_box": "fakebox_cube",
}
LA, RA = BODY_NAMES.index("left_ankle_roll_link"), BODY_NAMES.index("right_ankle_roll_link")


def feet_pinned_root(q, fk):
    """q [T,31] -> qpos [T,38] (root 7 + joints) with the mean sole at the origin, level, feet-yaw = 0.
    Returns (qpos38, sole_world [T,2,3]) -- the latter is the QA number (should not move)."""
    T = len(q)
    th = torch.as_tensor(q, dtype=torch.float32)
    with torch.no_grad():
        pos, rot = fk.forward(torch.zeros(T, 3), torch.tensor([1.0, 0, 0, 0]).expand(T, 4), th)
    pos, rot = pos.numpy().astype(float), rot.numpy().astype(float)
    sole_r = np.stack([pos[:, LA] + rot[:, LA] @ SOLE, pos[:, RA] + rot[:, RA] @ SOLE], 1)   # [T,2,3] root frame
    R_feet = np.stack([Rotation.from_matrix(np.stack([rot[t, LA], rot[t, RA]])).mean().as_matrix()
                       for t in range(T)])                                                    # [T,3,3]
    R_root = np.transpose(R_feet, (0, 2, 1))                                                  # level the feet
    t_root = -np.einsum("tij,tj->ti", R_root, sole_r.mean(1))                                  # mean sole -> origin
    quat = Rotation.from_matrix(R_root).as_quat()[:, [3, 0, 1, 2]]                            # wxyz
    qpos = np.concatenate([t_root, quat, q], 1)
    sole_w = np.einsum("tij,tkj->tki", R_root, sole_r) + t_root[:, None]
    return qpos, sole_w


def objectize(q, meta, variant, segment, fk):
    fc, rel = int(meta["first_close"]), int(meta["release"])
    qpos38, sole_w = feet_pinned_root(q, fk)
    T = len(qpos38)
    qpos = np.concatenate([qpos38, np.zeros((T, 7))], 1)
    held = mount_box(qpos[fc:rel], side="left", dims=VARIANTS[variant])[:, 38:45]
    obj = np.empty((T, 7))
    obj[fc:rel] = held
    obj[:fc] = held[0]                       # resting where it will be picked
    obj[rel:] = held[-1]                     # resting where it was placed
    qpos[:, 38:45] = obj
    contact = np.zeros((T, 2), np.float32)
    contact[fc:rel, 0] = 1.0
    feet = np.ones((T, 4), np.float32)       # fixed-feet task: every sole planted by construction
    sl = slice(fc, rel) if segment == "hold" else slice(0, T)
    qa = dict(T=int(sl.stop - sl.start), hold=rel - fc, first_close=fc, release=rel,
              foot_slip_m=round(float(np.ptp(sole_w[sl], 0).max()), 4),
              root_z_med=round(float(np.median(qpos[sl, 2])), 3),
              obj_z_at_grasp=round(float(obj[fc, 2]), 3), obj_lift_m=round(float(obj[fc:rel, 2].max() - obj[fc, 2]), 3),
              obj_xy_travel_m=round(float(np.linalg.norm(obj[rel - 1, :2] - obj[fc, :2])), 3))
    return dict(qpos=qpos[sl].astype(np.float32), contact=contact[sl], feet=feet[sl], fps=FPS), qa


def keep(meta):
    if meta.get("err"):
        return "extract error"
    if meta["n_close_r"] != 0:
        return "right hand closed"
    if meta["n_close_l"] != 1:
        return f"left closures {meta['n_close_l']}"
    if meta["grip_l_max"] < MIN_GRIP:
        return "grip too weak"
    if meta["end_closed_l"]:
        return "ends closed"
    if meta["release"] - meta["first_close"] < MIN_HOLD:
        return "hold too short"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", choices=("hold", "full"), default="hold")
    ap.add_argument("--objects", default=",".join(VARIANT_OF))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out_root = OUT.format(segment=args.segment)
    for v in set(VARIANT_OF.values()):
        ensure_fakebox_assets(v)
    fk = ForwardKinematics(URDF)
    report = {}
    for obj in args.objects.split(","):
        variant = VARIANT_OF[obj]
        files = sorted(glob.glob(os.path.join(args.raw, obj, "*.npz")))
        if args.limit:
            files = files[: args.limit]
        dropped, clips = {}, {}
        for f in files:
            meta = json.load(open(f[:-4] + ".json"))
            why = keep(meta)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            z = np.load(f)
            clip, qa = objectize(np.asarray(z["q"], float), meta, variant, args.segment, fk)
            name = f"{obj}-{meta['name']}__c0"
            dest = os.path.join(out_root, variant, name + ".npz")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            np.savez(dest, **clip)
            clips[name] = qa
        slip = [c["foot_slip_m"] for c in clips.values()]
        report[obj] = dict(variant=variant, n_in=len(files), n_out=len(clips), dropped=dropped,
                           T_med=float(np.median([c["T"] for c in clips.values()])) if clips else None,
                           hold_med=float(np.median([c["hold"] for c in clips.values()])) if clips else None,
                           foot_slip_max=max(slip) if slip else None,
                           obj_z_at_grasp_med=float(np.median([c["obj_z_at_grasp"] for c in clips.values()])) if clips else None,
                           obj_lift_med=float(np.median([c["obj_lift_m"] for c in clips.values()])) if clips else None,
                           clips=clips)
        r = report[obj]
        print(f"[{args.segment}] {obj:18s} {r['n_out']:4d}/{r['n_in']:4d} kept  dropped {dropped}  "
              f"T_med {r['T_med']}  hold_med {r['hold_med']}  foot_slip_max {r['foot_slip_max']}  "
              f"obj_z@grasp {r['obj_z_at_grasp_med']}  lift {r['obj_lift_med']}", flush=True)
    os.makedirs(out_root, exist_ok=True)
    json.dump(report, open(os.path.join(out_root, "objectize_report.json"), "w"), indent=1)
    print("total kept:", sum(r["n_out"] for r in report.values()), "->", out_root)


if __name__ == "__main__":
    main()
