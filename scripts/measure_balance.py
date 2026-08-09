"""Is the centre of mass over the feet? Nothing in the retargeting asks.

The interaction mesh matches the human's shape relative to the object, and the human was
balanced -- but the robot's mass is not distributed like a person's, `foot_sticking` pins
its feet where the human's were so it cannot step to recover, and the pose limits force a
posture the human never held. Measured on two clips a reviewer flagged for looking like a
fall:

    GRAB flashlight   spin 0 -> 5% of frames outside, worst -0.8 cm
                      spin -45 -> 16%, worst -21.3 cm
    OMOMO trashcan    upstream nominal -> 22%, worst -2.8 cm
                      limits + lift 20 + spin +45 -> 30%, worst -4.4 cm

So there are two different causes: the trashcan's source motion already sits on the edge of
its support polygon, while the flashlight is pushed out by the spin, which asks the robot to
stand somewhere else while its feet are pinned.

Only frames with BOTH SOLES FLAT are scored. During single support a walking motion
legitimately carries its CoM outside the standing foot -- that is what walking is -- so
counting those would flag every step, and a frame with one corner of each foot down has a
support "polygon" that is a sliver, which puts the CoM outside by construction. A frame
qualifies when at least `min_corners` of each sole's four bottom corners are within
`on_ground` of the floor.

    python scripts/measure_balance.py --pattern "t*/*_h20_s+45IK.npz" --n 200
"""

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# The support polygon comes from the soles' own collision boxes, not from the three
# `*_foot_contact_*` frames. Those three are COLLINEAR -- all at the same lateral offset --
# so a hull built from them has the foot's 26 cm length and none of its 9.4 cm width, and
# every lateral lean reads as a fall. Measured on two clips either side of the cut:
#
#     sub8_smallbox_043    collinear points 37% of frames outside, worst -8.0 cm
#                          real sole        17%,                   worst -4.4
#     sub11_trashcan_025   collinear points 18%, -7.5
#                          real sole         9%, -5.2
#
# and the excursions that vanish are lateral (8.8 cm sideways against 4.7 fore-aft), which
# is exactly the width that was missing.
_CACHE = {}


def _model(obj):
    import mujoco
    if obj not in _CACHE:
        m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
        feet = []
        for side in ("left", "right"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot")
            if g < 0:
                raise KeyError(f"{side}_foot geom missing from {obj} model")
            sx, sy, sz = m.geom_size[g]
            feet.append((g, np.array([[sx, sy, -sz], [sx, -sy, -sz],
                                      [-sx, -sy, -sz], [-sx, sy, -sz]])))
        ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{obj}_link")
        rob = [b for b in range(1, m.nbody) if b != ob]
        _CACHE[obj] = (m, mujoco.MjData(m), feet, np.asarray(rob), ob)
    return _CACHE[obj]


def margins(path, obj, on_ground=0.03, min_corners=3):
    """Signed distance from the CoM's ground projection to the support polygon, per frame.

    Positive is inside. NaN on frames that are not double support.
    """
    import mujoco
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull

    m, d, feet, rob, ob = _model(obj)
    mass = m.body_mass[rob]
    q = np.load(path)["qpos"]
    out = np.full(len(q), np.nan)
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        com = (d.xipos[rob] * mass[:, None]).sum(0) / mass.sum()
        pts, per_foot = [], []
        for gi, corners in feet:
            w = d.geom_xpos[gi] + corners @ d.geom_xmat[gi].reshape(3, 3).T
            near = w[w[:, 2] < on_ground]
            per_foot.append(len(near))
            pts.extend(near[:, :2])
        # Both soles flat, or the test does not apply. Requiring only one corner per foot
        # admits near-single-support frames whose "polygon" is a sliver, and a sliver puts
        # the CoM far outside by construction -- that is a measurement artefact, not a fall.
        if min(per_foot) < min_corners:
            continue
        g = np.asarray(pts)
        try:
            v = g[ConvexHull(g).vertices]
        except Exception:
            continue
        e = np.roll(v, -1, axis=0) - v
        r = com[:2] - v
        dist = float(np.min(np.abs(e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0])
                            / (np.linalg.norm(e, axis=1) + 1e-12)))
        out[t] = dist * 100 * (1 if MPath(v).contains_point(com[:2]) else -1)
    return out


def score(args):
    path, obj = args
    try:
        s = margins(path, obj)
    except Exception:
        return None
    ok = ~np.isnan(s)
    if ok.sum() == 0:
        return dict(path=path, frames=0, out_pct=0.0, worst=np.nan, med=np.nan)
    v = s[ok]
    return dict(path=path, frames=int(ok.sum()),
                out_pct=float(100 * (v < 0).mean()), worst=float(v.min()),
                med=float(np.median(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--pattern", default="t*/*.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--worst-cm", type=float, default=-5.0,
                    help="a clip fails if the CoM ever gets this far outside")
    ap.add_argument("--out-pct", type=float, default=25.0,
                    help="a clip fails if this share of its double-support frames are outside")
    ap.add_argument("--list-fail", action="store_true")
    ap.add_argument("--dump", default=None,
                    help="write per-clip scores to this json. Score once, then any "
                         "threshold is a cheap re-cut instead of another full pass.")
    args = ap.parse_args()

    from measure_grasp_jump import object_of
    fs = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    if args.n and args.n < len(fs):
        rng = np.random.default_rng(0)
        fs = [fs[i] for i in sorted(rng.permutation(len(fs))[:args.n])]
    jobs = [(p, object_of(os.path.basename(p)[:-4])) for p in fs]
    jobs = [(p, o) for p, o in jobs if o]
    if not jobs:
        raise SystemExit(f"no clips for {args.pattern}")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for r in ex.map(score, jobs) if r and r["frames"]]
    if not rows:
        raise SystemExit("nothing scored")

    if args.dump:
        import json
        with open(args.dump, "w") as f:
            json.dump([{k: (None if isinstance(v, float) and np.isnan(v) else v)
                        for k, v in r.items()} for r in rows], f)
        print(f"  -> {args.dump}  ({len(rows)} 条)")

    worst = np.array([r["worst"] for r in rows])
    pct = np.array([r["out_pct"] for r in rows])
    print(f"{args.pattern}   {len(rows)} 条")
    print(f"  质心到支撑面边界，最差值的分布 (cm, 负=出界):")
    for q in (5, 25, 50, 75, 95):
        print(f"      p{q:<3d} {np.percentile(worst, q):7.1f}")
    print(f"      最差   {worst.min():7.1f}")
    print(f"  出界帧占比 中位 {np.median(pct):.0f}%, p95 {np.percentile(pct, 95):.0f}%")
    print("  组合判据的留存率  (最差 >= A cm) 且 (出界帧 <= B%):")
    print(f"      {'A':>6s}{'B':>6s}{'留存':>7s}{'留存率':>8s}")
    for a, b in ((-10, 25), (-10, 35), (-12, 30), (-15, 35), (-15, 50), (-20, 60)):
        keep = int(((worst >= a) & (pct <= b)).sum())
        print(f"      {a:5d}{b:5d}%{keep:7d}{100*keep/len(rows):7.0f}%")

    bad = [r for r in rows if r["worst"] < args.worst_cm or r["out_pct"] > args.out_pct]
    print(f"\n  按 (最差 < {args.worst_cm} cm) 或 (出界帧 > {args.out_pct}%) 判废: "
          f"{len(bad)}/{len(rows)} = {100*len(bad)/len(rows):.1f}%")
    if args.list_fail:
        for r in sorted(bad, key=lambda r: r["worst"])[:20]:
            print(f"    {os.path.basename(r['path'])[:46]:48s}"
                  f"最差 {r['worst']:7.1f} cm  出界 {r['out_pct']:4.0f}%")


if __name__ == "__main__":
    main()
