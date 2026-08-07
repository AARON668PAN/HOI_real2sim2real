"""How the robot spends its three ways of getting low: squat, hip hinge, spine.

`robot_limits.py` records two failed attempts at limiting the torso, and they failed the
same way: bounding one of the three channels moved the load onto another, and the other
went to ITS hardware limit. A waist cost took waist pitch to zero and hip pitch compensated
-37 deg; a 0.75 m pelvis floor raised the pelvis 29 cm and drove torso lean UP 20.6 deg with
the waist pinned on its 45 deg URDF limit for 4 of 6 clips.

That says the three are substitutes and have to be looked at together. This measures the
joint distribution -- what the corpus actually asks for -- so a set of ceilings can be
chosen that (a) leaves the bulk of the corpus untouched and (b) is simultaneously satisfiable
on the deep clips, rather than being one bound that squeezes the balloon.

Reported per clip at its OWN deepest frame, deepest by pelvis height:

    root z         qpos[2], the pelvis above the floor
    pelvis pitch   `base_link`'s own attitude from vertical -- the free joint's body, so
                   this is the hip hinge:
                   the free joint's rotation, which no bound in MANUAL_LB/UB can reach --
                   those keys ('3'..'6', +-1.0) bound quaternion COMPONENTS, and for a robot
                   at an arbitrary yaw the pitch is spread across two of them.
    waist pitch    qpos[21], the spine. URDF range -30 to +45 deg.
    torso lean     `waist_pitch_link`'s world attitude from vertical. It is the last link of
                   the waist chain, so this is pelvis composed with all three waist joints --
                   the quantity "do not hunch" is actually about. Every frame in this model
                   is z-up at qpos0, so the angle of a body's own +z from world +z is a
                   yaw-invariant lean.
    knee           the joint the squat is spent on. URDF limit 148 deg.

    python scripts/measure_torso_budget.py --n 200
"""

import argparse
import glob
import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")


def tilt_deg(xmat):
    """Angle between a body's own +z and world +z, in degrees."""
    return np.degrees(np.arccos(np.clip(xmat.reshape(3, 3)[2, 2], -1.0, 1.0)))


def measure(npz, obj, cache={}):
    if obj not in cache:
        m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
        ids = {}
        for n in ("base_link", "waist_pitch_link"):
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
            # mj_name2id returns -1 for an unknown name and xmat[-1] is the LAST body, which
            # is the object -- so an unchecked lookup here silently measures the box's tilt.
            if i < 0:
                raise KeyError(f"{n} not in {obj} model")
            ids[n] = i
        cache[obj] = (m, mujoco.MjData(m), ids)
    m, d, ids = cache[obj]

    q = np.load(npz)["qpos"]
    lean = np.empty(len(q))
    pel = np.empty(len(q))
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        pel[t] = tilt_deg(d.xmat[ids["base_link"]])
        lean[t] = tilt_deg(d.xmat[ids["waist_pitch_link"]])

    # The deepest frame is where the three channels are all under the most pressure, so it
    # is the frame a ceiling would bite on. Deepest by pelvis height, not by lean, because
    # height is what the ceiling on squatting is about.
    k = int(np.argmin(q[:, 2]))
    knee = np.degrees(np.abs(q[:, [10, 16]])).max()
    deg = np.degrees
    return dict(z=q[k, 2] * 100, pelvis=pel[k], waist=deg(q[k, 21]),
                lean=lean[k], knee=knee,
                # Whole-clip extremes. Comparable ACROSS configurations in a way the
                # deepest-frame values are not: anything that changes the motion also
                # changes which frame is deepest, so `z` and `lean` above would be read off
                # different frames on either side of the comparison.
                z_min=q[:, 2].min() * 100, lean_max=lean.max(), pelvis_max=pel.max(),
                # The hip joints, at the same frame. Their URDF ranges are enormous
                # (+-150 deg pitch and yaw) so they are worth watching for the same
                # null-space parking the shoulder yaw had.
                hip_p=deg(np.abs(q[k, [7, 13]])).max(),
                hip_r=deg(np.abs(q[k, [8, 14]])).max(),
                hip_y=deg(np.abs(q[k, [9, 15]])).max(),
                hip_y_max=deg(np.abs(q[:, [9, 15]])).max(),
                # waist_pitch's own bounds are -0.1 rad (MANUAL_LB) and +45 deg (URDF).
                waist_at_lo=100.0 * (q[:, 21] < np.radians(-5.6)).mean(),
                waist_at_hi=100.0 * (q[:, 21] > np.radians(44)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/hu_d04_tasks/*/*_original.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    # Every object the model dir has a scene XML for, longest first so "cubelarge" is not
    # matched as "cube" and "largetable" not as "table".
    OBJS = sorted((os.path.basename(p)[len("hu_d04_31dof_w_"):-len(".xml")]
                   for p in glob.glob(f"{PKG}/models/hu_d04/hu_d04_31dof_w_*.xml")),
                  key=len, reverse=True)
    # subN_obj_NNN (omomo) or sN__obj_verb_N (grab/parahome). Anything else is an
    # experiment variant left over from a sweep and would double-count its base clip.
    CLEAN = re.compile(r"^(sub\d+_[a-z]+_\d+|s\d+__[a-z]+_[a-z]+_\d+)\.npz$")
    files = [p for p in sorted(glob.glob(os.path.join(ROOT, args.glob)))
             if CLEAN.match(os.path.basename(p))][::args.stride][:args.n]
    if not files:
        raise SystemExit(f"no npz for {args.glob}")

    rows = []
    for p in files:
        stem = os.path.basename(p)
        obj = next((o for o in OBJS if o in stem), None)
        if obj is None:
            continue
        try:
            rows.append((stem, measure(p, obj)))
        except Exception:
            continue

    def col(k):
        return np.array([r[1][k] for r in rows])

    print(f"{len(rows)} clips, 每条取它自己骨盆最低的那一帧\n")
    print(f"{'量':16s}{'p5':>9s}{'p25':>9s}{'中位':>9s}{'p75':>9s}{'p90':>9s}{'p95':>9s}{'极值':>9s}")
    print("-" * 79)
    SPEC = [("骨盆高 cm", "z", 5, "min"), ("骨盆前倾 deg", "pelvis", 95, "max"),
            ("腰 pitch deg", "waist", 95, "max"), ("躯干前倾 deg", "lean", 95, "max"),
            ("膝 max deg", "knee", 95, "max"), ("hip pitch deg", "hip_p", 95, "max"),
            ("hip roll deg", "hip_r", 95, "max"), ("hip yaw deg", "hip_y", 95, "max")]
    for label, k, _, side in SPEC:
        v = col(k)
        qs = np.percentile(v, [5, 25, 50, 75, 90, 95])
        ext = v.min() if side == "min" else v.max()
        print(f"{label:16s}" + "".join(f"{x:9.1f}" for x in qs) + f"{ext:9.1f}")

    print(f"\n腰 pitch 贴上界 +45: 中位 {np.median(col('waist_at_hi')):.1f}% 的帧, "
          f"{(col('waist_at_hi') > 5).sum()}/{len(rows)} 条超过 5%")
    print(f"腰 pitch 贴下界 -5.7: 中位 {np.median(col('waist_at_lo')):.1f}% 的帧, "
          f"{(col('waist_at_lo') > 5).sum()}/{len(rows)} 条超过 5%   "
          f"<- 脊柱反弓顶在 MANUAL_LB 上")
    hy = col("hip_y_max")
    print(f"hip yaw 整段最大 |角|: 中位 {np.median(hy):.1f} deg, p95 {np.percentile(hy,95):.1f}, "
          f"极值 {hy.max():.1f}  (URDF 允许 150)")

    # The substitution, seen directly: sort by depth and watch what pays for it.
    print("\n三个通道怎么分账 -- 按骨盆高度分箱:")
    z = col("z")
    print(f"{'骨盆高':>14s}{'条数':>7s}{'骨盆前倾':>10s}{'腰pitch':>10s}{'躯干前倾':>10s}"
          f"{'膝':>8s}{'hip pitch':>11s}{'hip yaw':>9s}")
    print("-" * 79)
    for lo, hi in ((0, 45), (45, 55), (55, 65), (65, 75), (75, 200)):
        s = (z >= lo) & (z < hi)
        if s.sum() == 0:
            continue
        name = f"{lo}-{hi} cm" if hi < 200 else f">{lo} cm"
        print(f"{name:>14s}{s.sum():7d}" + "".join(
            f"{np.median(col(k)[s]):10.1f}" for k in ("pelvis", "waist", "lean"))
            + f"{np.median(col('knee')[s]):8.1f}{np.median(col('hip_p')[s]):11.1f}"
            + f"{np.median(col('hip_y')[s]):9.1f}")

    print("\n最深的 12 条:")
    rows.sort(key=lambda r: r[1]["z"])
    print(f"{'clip':40s}{'骨盆高':>8s}{'骨盆倾':>8s}{'腰':>7s}{'躯干':>8s}{'膝':>7s}")
    for stem, r in rows[:12]:
        print(f"{stem[:39]:40s}{r['z']:8.1f}{r['pelvis']:8.1f}{r['waist']:7.1f}"
              f"{r['lean']:8.1f}{r['knee']:7.1f}")


if __name__ == "__main__":
    main()
