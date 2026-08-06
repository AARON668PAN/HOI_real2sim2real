"""Every gait and pose quantity this project has needed, in one place, read as a group.

Each of these has, at some point today, given the wrong answer on its own:

  slide alone      a run that lifts its knees 9.6 cm and shuffles in place scored best on
                   slide, because a foot in the air contributes nothing to it
  lift alone       says nothing about whether the planted foot stays put
  sole_z alone     a two-sided floor bound zeroes penetration by forbidding the step
  hand-object      taken as a median over the clip, it hides the object drifting back onto
                   the hand after release -- that needed its own tail-window number
  diffusion loss   lowest for the run whose feet were frozen, because a constant is easy
                   to fit

So they are reported together and never one at a time. Ground truth is measured through
the identical code path, because "is 282 cm of slide bad" is only answerable against what
the retargeting itself does (140 cm).

    python scripts/gait_metrics.py --dir results/v86_d86_A_official --label A
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

MJ = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                  "hu_d04")
FOOT_ENDS = [("left", "heel"), ("left", "tip"), ("right", "heel"), ("right", "tip")]
FOOT_TRIPLE = {"left": ("heel", "center", "tip"), "right": ("heel", "center", "tip")}
ON_FLOOR, MAX_SPEED = 0.01, 0.10   # the label definition used in preprocessing
OBJ = 38


def _model(obj_name):
    return mujoco.MjModel.from_xml_path(
        os.path.join(MJ, f"hu_d04_31dof_w_{obj_name}.xml"))


def geometry(qpos, obj_name, fps=30.0):
    """Sole heights, sole speeds, and sole tilt per frame, straight from mj_forward."""
    m = _model(obj_name)
    d = mujoco.MjData(m)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    ends = [bid(f"{s}_foot_contact_{p}") for s, p in FOOT_ENDS]
    trip = {s: [bid(f"{s}_foot_contact_{p}") for p in ps] for s, ps in FOOT_TRIPLE.items()}

    z = np.zeros((len(qpos), 4))
    xy = np.zeros((len(qpos), 4, 2))
    tilt, gap = [], []
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        z[t] = d.xpos[ends][:, 2]
        xy[t] = d.xpos[ends][:, :2]
        for ids in trip.values():
            p = d.xpos[ids]
            if p[:, 2].min() < ON_FLOOR:      # only judge a foot that is down
                span = np.linalg.norm(p[2, :2] - p[0, :2])
                if span > 1e-3:
                    tilt.append(np.degrees(np.arctan2(abs(p[2, 2] - p[0, 2]), span)))
    v = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * fps
    v = np.concatenate([v, v[-1:]]) if len(v) else np.zeros_like(z)
    return z, v, np.asarray(tilt)


def summarise(npz, gt=None):
    d = np.load(npz)
    q = d["qpos"]
    obj_name = str(d["object"]) if "object" in d.files else "largebox"
    fps = float(d["fps"])
    z, v, tilt = geometry(q, obj_name, fps)

    planted = (z < ON_FLOOR) & (v < MAX_SPEED)
    swing = ~planted
    out = {
        "stance_frac": float(planted.mean()),
        # The one that names "gliding": a foot that is neither planted nor lifted.
        "swing_height_cm": float(z[swing].mean() * 100) if swing.any() else float("nan"),
        "sole_tilt_deg": float(tilt.mean()) if len(tilt) else float("nan"),
        "lift_max_cm": float(z.max(axis=1).max() * 100),
        "sole_z_min_cm": float(z.min() * 100),
    }
    if gt and os.path.exists(gt):
        b = np.load(gt)["qpos"]
        n = min(len(q), len(b))
        zb, vb, _ = geometry(b[:n], obj_name, fps)
        pb = (zb < ON_FLOOR) & (vb < MAX_SPEED)
        out["phase_agree"] = float((planted[:n] == pb).mean())
        out["obj_err_cm"] = float(
            np.linalg.norm(q[:n, OBJ:OBJ + 3] - b[:n, OBJ:OBJ + 3], axis=1).mean() * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--ground-truth", action="store_true",
                    help="also report the *_gt.npz files of the first --dir, measured "
                         "through this same code")
    args = ap.parse_args()
    labels = args.label or [os.path.basename(p.rstrip("/")) for p in args.dir]

    rows = []
    if args.ground_truth:
        rows.append(("ground truth", [summarise(os.path.join(args.dir[0], f"sample_{i}_gt.npz"))
                                      for i in range(args.num)
                                      if os.path.exists(os.path.join(args.dir[0], f"sample_{i}_gt.npz"))]))
    for lb, dd in zip(labels, args.dir):
        per = []
        for i in range(args.num):
            f = os.path.join(dd, f"sample_{i}.npz")
            if os.path.exists(f):
                per.append(summarise(f, os.path.join(dd, f"sample_{i}_gt.npz")))
        rows.append((lb, per))

    keys = ["stance_frac", "swing_height_cm", "sole_tilt_deg", "lift_max_cm",
            "sole_z_min_cm", "phase_agree", "obj_err_cm"]
    head = {"stance_frac": "支撑相%", "swing_height_cm": "摆动高cm", "sole_tilt_deg": "足底倾°",
            "lift_max_cm": "抬脚cm", "sole_z_min_cm": "穿地cm", "phase_agree": "相位一致%",
            "obj_err_cm": "物体误差cm"}
    print(f"{'配置':16s}" + "".join(f"{head[k]:>11s}" for k in keys))
    for lb, per in rows:
        if not per:
            continue
        cells = []
        for k in keys:
            vals = [p[k] for p in per if k in p and not np.isnan(p[k])]
            if not vals:
                cells.append(f"{'—':>11s}")
            elif k in ("stance_frac", "phase_agree"):
                cells.append(f"{100 * np.mean(vals):10.1f}%")
            elif k == "sole_z_min_cm":
                cells.append(f"{min(vals):11.2f}")
            else:
                cells.append(f"{np.median(vals):11.2f}")
        print(f"{lb:16s}" + "".join(cells))


if __name__ == "__main__":
    main()
