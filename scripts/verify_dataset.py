"""One table for the generated dataset: pose, grasp, contact, and the two defects that
needed their own metrics.

Foot float and palm teleport are here because nothing already in `traj_metrics` can see
them. `lift_max_cm` is the max over a clip of the higher foot, which the swing phase
dominates, and `sole_z_min_cm` is one minimum over the whole clip, so a single frame
touching down satisfies it -- both read "fine" while a planted foot hovers for the entire
stance. `hand_surface_med_cm` likewise says the hand is on the object without noticing that
it crossed to a different face between two frames.

    python scripts/verify_dataset.py --n 30 --workers 40
"""

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

OMOMO = re.compile(r"^(sub\d+_([a-z]+)_\d+)")
ARM = list(range(24, 38))

# (label, glob, is_omomo) -- families the generation produced.
FAMILIES = [
    ("GRAB/ParaHome 基准",      "t*/*_base.npz",              False),
    ("GRAB/ParaHome 旋转",      "t*/*_s[+-]*.npz",            False),
    ("OMOMO 抬20",             "t*/*_h20_s*.npz",             True),
    ("OMOMO 抬30",             "t*/*_h30_s*.npz",             True),
    ("OMOMO 抬40",             "t*/*_h40_s*.npz",             True),
    ("OMOMO 抬20 +postIK",     "t*/*_h20_s*IK.npz",           True),
    ("OMOMO 抬30 +postIK",     "t*/*_h30_s*IK.npz",           True),
    ("OMOMO 抬40 +postIK",     "t*/*_h40_s*IK.npz",           True),
]


def one(args):
    path, is_omomo = args
    import traj_metrics as TM
    import measure_torso_budget as MT
    from measure_grasp_jump import palm, object_of
    from measure_foot_float import feetz

    stem = os.path.basename(path)[:-4]
    obj = object_of(stem)
    if obj is None:
        return None
    xml = f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml"
    try:
        q = np.load(path)["qpos"]
        t = TM.measure(path, xml)
        r = MT.measure(path, obj)
        jump, njump = palm(path, obj)
    except Exception:
        return None

    float_med = np.nan
    if is_omomo:
        m0 = OMOMO.match(stem)
        nom = os.path.join(ROOT, f"data/hu_d04_retargeted/{m0.group(1)}_original.npz") \
            if m0 else None
        nom = os.path.join(ROOT, f"data/hu_d04_retargeted/{m0.group(2)}/"
                                 f"{m0.group(1)}_original.npz") if m0 else None
        if nom and os.path.exists(nom):
            try:
                a, b = feetz(path, obj), feetz(nom, obj)
                n = min(len(a), len(b))
                pl = b[:n] < 1.0
                if pl.sum():
                    float_med = float(np.median((a[:n] - b[:n])[pl]))
            except Exception:
                pass
    D = np.degrees
    return dict(lean=r["lean_max"], z=r["z_min"], knee=r["knee"],
                el=D(q[:, [27, 34]]).max(), sy=np.abs(D(q[:, [26, 33]])).max(),
                hs=t["hand_surface_med_cm"], sole=t["sole_z_min_cm"],
                jump=jump, njump=njump, flt=float_med,
                aj=float(np.sqrt((np.diff(q[:, ARM], n=2, axis=0) ** 2).mean()) * 1e3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--n", type=int, default=30, help="clips sampled per family")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    hdr = (f"{'族':22s}{'总数':>7s}{'抽样':>5s}{'躯干倾':>8s}{'骨盆高':>8s}{'膝':>7s}"
           f"{'肘':>6s}{'肩旋':>7s}{'手→物面':>9s}{'掌心跳变':>10s}{'脚浮空':>8s}"
           f"{'脚底':>8s}{'手臂抖':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for label, pat, is_om in FAMILIES:
        fs = sorted(glob.glob(os.path.join(args.dir, pat)))
        if not is_om:
            fs = [f for f in fs if "_h" not in os.path.basename(f)]
        if "IK" not in label:
            fs = [f for f in fs if not f.endswith("IK.npz")]
        tot = len(fs)
        if tot == 0:
            continue
        rng = np.random.default_rng(0)
        pick = [fs[i] for i in rng.permutation(tot)[:args.n]]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = [r for r in ex.map(one, [(p, is_om) for p in pick]) if r]
        if not rows:
            continue
        g = lambda k: np.nanmedian([r[k] for r in rows])
        w = lambda k: np.nanmax([r[k] for r in rows])
        flt = g("flt")
        print(f"{label:22s}{tot:7d}{len(rows):5d}{w('lean'):8.1f}"
              f"{min(r['z'] for r in rows):8.1f}{w('knee'):7.1f}{w('el'):6.1f}"
              f"{w('sy'):7.1f}{g('hs'):9.2f}{w('jump'):8.1f}cm"
              f"{('--' if np.isnan(flt) else f'{flt:.2f}'):>8s}"
              f"{min(r['sole'] for r in rows):8.2f}{g('aj'):7.1f}"
              f"   跳变 {sum(r['njump'] > 0 for r in rows)}/{len(rows)}")
    print("\n躯干倾/膝/肘/肩旋/掌心跳变 取抽样里最差；骨盆高与脚底取最低；其余取中位。")
    print("脚浮空 = 未增广解里贴地的接触点，在这一版里高出多少（cm）。GRAB/ParaHome 不抬物体，无此项。")


if __name__ == "__main__":
    main()
