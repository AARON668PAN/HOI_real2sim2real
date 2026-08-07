"""Which parts of this robot pass through each other, and how often.

Nothing has ever forbidden it. `SelfCollisionConfig.enable` defaults to False with an empty
`pairs` list, neither driver in this repo sets it, and upstream's own only forwards the
config without filling it in -- `parallel_robot_retarget.py:168` still carries a note about
the feature raising AttributeError. So every trajectory in the corpus, ours and the 4399
shipped OMOMO solves alike, was produced under "self-intersection is free".

That went unnoticed because it mostly did not happen: unaugmented, the two feet never come
closer than 1.6-1.9 cm. Object augmentation is what exposed it -- spinning the object makes
the robot walk round it, and crossing its legs is the cheapest path the objective knows of,
so the feet reach 0.03 cm. The same reasoning says other pairs may be intersecting already
without anyone having looked, which is what this measures.

Distances come from `mj_geomDistance` on the model's own group-3 collision primitives, not
from the visual meshes: those primitives are what a self-collision constraint would act on,
so measuring anything else would answer a different question.

Pairs are excluded when the two bodies are within `--min-hops` of each other in the
kinematic tree. Adjacent links share a joint and touch there by construction; reporting that
is noise.

    python scripts/audit_self_collision.py --dir data/hu_d04_tasks/t2_inplace_bimanual_lift \
        --suffix _V-original
"""

import argparse
import collections
import glob
import itertools
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")


def hops(model, a, b):
    """Distance between two bodies in the kinematic tree, in links."""
    def chain(i):
        out = []
        while i > 0:
            out.append(i)
            i = model.body_parentid[i]
        out.append(0)
        return out
    ca, cb = chain(a), chain(b)
    common = set(ca) & set(cb)
    return min(ca.index(c) + cb.index(c) for c in common)


def pairs_for(model, min_hops):
    """Group-3 geom pairs worth checking, keyed by the body pair they belong to."""
    geoms = [g for g in range(model.ngeom) if model.geom_group[g] == 3]
    out = collections.defaultdict(list)
    for ga, gb in itertools.combinations(geoms, 2):
        ba, bb = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
        if ba == bb or hops(model, ba, bb) < min_hops:
            continue
        na = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ba)
        nb = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bb)
        out[tuple(sorted((na, nb)))].append((ga, gb))
    return out


def audit(npz, obj, min_hops=3, cutoff=0.10, stride=2):
    model = mujoco.MjModel.from_xml_path(
        f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    data = mujoco.MjData(model)
    q = np.load(npz)["qpos"]
    pp = pairs_for(model, min_hops)

    worst = {k: np.inf for k in pp}
    close = {k: 0 for k in pp}
    n = 0
    for t in range(0, len(q), stride):
        data.qpos[:] = q[t]
        mujoco.mj_forward(model, data)
        n += 1
        for key, gl in pp.items():
            d = min(mujoco.mj_geomDistance(model, data, ga, gb, cutoff, None)
                    for ga, gb in gl)
            # mj_geomDistance returns `cutoff` when nothing is within it.
            if d < worst[key]:
                worst[key] = d
            if d < 0.02:
                close[key] += 1
    return {k: (worst[k], 100.0 * close[k] / max(n, 1)) for k in pp}, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(
        ROOT, "data/hu_d04_tasks/t2_inplace_bimanual_lift"))
    ap.add_argument("--suffix", default="_V-original")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--min-hops", type=int, default=3)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    OBJS = ("trashcan", "suitcase", "plasticbox", "largebox", "smallbox", "cup",
            "kettle", "cubelarge", "monitor")
    files = sorted(glob.glob(os.path.join(args.dir, f"*{args.suffix}.npz")))[:args.n]
    if not files:
        raise SystemExit(f"no *{args.suffix}.npz in {args.dir}")

    agg = collections.defaultdict(list)
    for p in files:
        stem = os.path.basename(p)
        obj = next((o for o in OBJS if o in stem), None)
        if obj is None:
            continue
        res, _ = audit(p, obj, min_hops=args.min_hops)
        for k, (w, pct) in res.items():
            agg[k].append((w, pct))

    rows = [(k, np.median([x[0] for x in v]) * 100, min(x[0] for x in v) * 100,
             np.median([x[1] for x in v]), len(v)) for k, v in agg.items()]
    rows.sort(key=lambda r: r[2])
    print(f"{len(files)} clips, suffix {args.suffix}, 隔 >= {args.min_hops} 跳的 body 对")
    print(f"{'body 对':52s}{'最近(中位)':>11s}{'最近(最差)':>11s}{'<2cm 帧%':>10s}")
    print("-" * 84)
    for k, med, mn, pct, _ in rows[:args.top]:
        flag = "  <-- 穿插" if mn < 0 else ("  <-- 接触" if mn < 0.5 else "")
        print(f"{k[0] + ' / ' + k[1]:52s}{med:10.2f}cm{mn:10.2f}cm{pct:9.1f}%{flag}")
    bad = [r for r in rows if r[2] < 0]
    print(f"\n  有穿插(距离为负)的 body 对: {len(bad)} / {len(rows)}")


if __name__ == "__main__":
    main()
