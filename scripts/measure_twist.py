"""How far the upper body is turned relative to where the feet are pointing.

The balance criterion cannot see this. Twisting about the vertical axis leaves the centre of
mass over the feet, so `measure_balance` scores it clean -- s3__flashlight_on_1_s-45 comes
out at -0.4 cm and 1% of frames outside while its torso sits 71 degrees round from its feet
and its pelvis 49. That clip is what a reviewer pointed at and called a fall, so the balance
score is missing something real.

The mechanism is the spin augmentation. Turning the object turns its grasp points, the robot
has to face them, and `foot_sticking` pins its feet where the human's were -- so the whole
turn has to come out of the hips and waist.

Angles are signed, measured about the world vertical, between each body's forward axis and
the mean forward axis of the two soles.

Whether the numbers here are a defect depends on the baseline, and the baseline says no:
upstream's own solves twist a median of 65.4 degrees with 52% of clips over 60, against
28.3 and 4.7% for ours at spin 0. The hip-yaw bound and the waist-yaw cost cut it by more
than half; the spin augmentation adds part of it back (37.0 median, 11% over 60 at +-45).

A blind audit of ten randomly drawn KEPT OMOMO clips came back with nothing a reviewer
would refuse -- which bounds the false-negative rate below roughly 30% at 95% confidence
and no tighter, so it is encouraging rather than conclusive. Thirty clips would put the
bound near 10%.

    python scripts/measure_twist.py --pattern "t*/*_h20_s+45IK.npz" --n 200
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

_CACHE = {}


def _model(obj):
    import mujoco
    if obj not in _CACHE:
        m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
        ids = dict(
            lfoot=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
            rfoot=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
            torso=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "waist_pitch_link"),
            pelvis=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link"))
        _CACHE[obj] = (m, mujoco.MjData(m), ids)
    return _CACHE[obj]


def twist(path, obj):
    """(torso, pelvis) yaw relative to the feet, degrees, per frame."""
    import mujoco
    m, d, i = _model(obj)
    q = np.load(path)["qpos"]
    out = np.empty((len(q), 2))
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        f = (d.geom_xmat[i["lfoot"]].reshape(3, 3)[:2, 0]
             + d.geom_xmat[i["rfoot"]].reshape(3, 3)[:2, 0]) / 2
        f /= np.linalg.norm(f) + 1e-9
        for k, key in enumerate(("torso", "pelvis")):
            v = d.xmat[i[key]].reshape(3, 3)[:2, 0]
            v /= np.linalg.norm(v) + 1e-9
            out[t, k] = np.degrees(np.arctan2(f[0] * v[1] - f[1] * v[0], f @ v))
    return out


def score(args):
    path, obj = args
    try:
        a = np.abs(twist(path, obj))
    except Exception:
        return None
    return dict(path=path, torso_med=float(np.median(a[:, 0])),
                torso_max=float(a[:, 0].max()), pelvis_max=float(a[:, 1].max()),
                over45=float(100 * (a[:, 0] > 45).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--pattern", default="t*/*.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--from-keep", default=None,
                    help="score only the paths in this keep-list json, not a glob")
    ap.add_argument("--only-omomo", action="store_true")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    from measure_grasp_jump import object_of
    if args.from_keep:
        import json
        import re
        fs = json.load(open(args.from_keep))["keep"]
        fs = [os.path.join(ROOT, p) if not os.path.isabs(p) else p for p in fs]
        if args.only_omomo:
            fs = [p for p in fs if re.match(r"^sub\d+_", os.path.basename(p))]
    else:
        fs = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    if args.n and args.n < len(fs):
        rng = np.random.default_rng(0)
        fs = [fs[i] for i in sorted(rng.permutation(len(fs))[:args.n])]
    jobs = [(p, object_of(os.path.basename(p)[:-4])) for p in fs]
    jobs = [(p, o) for p, o in jobs if o and os.path.exists(p)]
    if not jobs:
        raise SystemExit("nothing to score")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for r in ex.map(score, jobs) if r]
    tm = np.array([r["torso_max"] for r in rows])
    pm = np.array([r["pelvis_max"] for r in rows])
    print(f"{len(rows)} 条")
    print(f"  躯干相对双脚的扭转，每条取最大值:")
    for q in (50, 75, 90, 95, 99):
        print(f"      p{q:<3d} {np.percentile(tm, q):6.1f}°")
    print(f"      最大  {tm.max():6.1f}°")
    print(f"  骨盆同上: 中位 {np.median(pm):.1f}°, p95 {np.percentile(pm,95):.1f}°, "
          f"最大 {pm.max():.1f}°")
    for th in (45, 60, 75, 90):
        print(f"  躯干最大扭转 > {th}° 的 clip: {int((tm>th).sum()):5d} / {len(rows)}"
              f"  = {100*(tm>th).mean():4.1f}%")
    if args.dump:
        import json
        with open(args.dump, "w") as f:
            json.dump(rows, f)
        print(f"  -> {args.dump}")


if __name__ == "__main__":
    main()
