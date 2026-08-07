"""The thing you can SEE: the palm teleporting across the object between two frames.

Measured as the single-frame displacement of each hand_contact origin expressed in the
OBJECT's frame, so carrying the object does not count -- only the hand moving relative to
what it is holding. Restricted to frames where the hand is within `near` of the surface,
which is what makes it a grasp defect rather than a reach.
"""
import argparse
import glob
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")

CACHE = {}


def object_of(stem):
    """Which object a clip stem names. `stem.split("_")[1]` only works for OMOMO --
    GRAB/ParaHome stems are `sN__obj_verb_N`, where that slice is the empty string."""
    if not hasattr(object_of, "objs"):
        object_of.objs = sorted(
            (os.path.basename(p)[len("hu_d04_31dof_w_"):-len(".xml")]
             for p in glob.glob(f"{PKG}/models/hu_d04/hu_d04_31dof_w_*.xml")),
            key=len, reverse=True)      # longest first: "cubelarge" before "cube"
    return next((o for o in object_of.objs if o in stem), None)


def setup(obj):
    """(model, data, object geom, object verts, KD-tree, hand bodies) for one object."""
    if obj in CACHE:
        return CACHE[obj]
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")

    def verts(g):
        i = m.geom_dataid[g]
        a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]
        return m.mesh_vert[a:a + n].astype(np.float64)

    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{obj}_link")
    og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob
          and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    OV = np.vstack([verts(g) for g in og])
    hands = [(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_hand_contact"), None)
             for s in ("left", "right")]
    CACHE[obj] = (m, mujoco.MjData(m), og[0], OV, cKDTree(OV), hands)
    return CACHE[obj]
def palm(p, obj, near=0.12, limit=6.0):
    m,d,g0,OV,tree,hands=setup(obj)
    q=np.load(p)["qpos"]; P=[];S=[]
    for t in range(len(q)):
        d.qpos[:]=q[t]; mujoco.mj_forward(m,d)
        R=d.geom_xmat[g0].reshape(3,3); po=d.geom_xpos[g0]
        P.append([(d.xpos[b]-po)@R for b,_ in hands])
        S.append([tree.query(((d.xpos[b]-po)@R)[None],k=1)[0][0] for b,_ in hands])
    P=np.array(P); S=np.array(S)
    step=np.linalg.norm(np.diff(P,axis=0),axis=2)*100
    on=(S[:-1]<near)&(S[1:]<near)
    v=step[on]
    return (float(v.max()) if v.size else 0.0,
            int((v > limit).sum()) if v.size else 0)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--suffix", nargs="*", default=[""],
                    help='one or more output suffixes to compare, "" for the base name')
    ap.add_argument("--clips", nargs="*", default=None,
                    help="clip stems; default is every clean stem found under --dir")
    ap.add_argument("--limit", type=float, default=6.0, help="cm counted as a teleport")
    args = ap.parse_args()

    if args.clips:
        clips = args.clips
    else:
        import re
        clean = re.compile(r"^(sub\d+_[a-z]+_\d+|s\d+__[a-z]+_[a-z]+_\d+)\.npz$")
        clips = sorted({os.path.basename(p)[:-4]
                        for p in glob.glob(os.path.join(args.dir, "*", "*.npz"))
                        if clean.match(os.path.basename(p))})
    if not clips:
        raise SystemExit(f"no clips under {args.dir}")

    rows = {}
    for suf in args.suffix:
        per = []
        for c in clips:
            hits = glob.glob(os.path.join(args.dir, "*", c + ".npz"))
            if not hits:
                continue
            p = hits[0].replace(".npz", suf + ".npz")
            if not os.path.exists(p):
                continue
            obj = object_of(c)
            if obj is None:
                continue
            per.append((c, *palm(p, obj, limit=args.limit)))
        rows[suf] = per

    print(f"{'配置':22s}{'最差掌心跳变':>13s}{f'>{args.limit:.0f}cm 的帧数':>13s}"
          f"{'有跳变的 clip':>14s}")
    print("-" * 62)
    for suf, per in rows.items():
        if not per:
            continue
        print(f"{suf or '原始':22s}{max(r[1] for r in per):11.1f}cm"
              f"{sum(r[2] for r in per):13d}"
              f"{f'{sum(r[2] > 0 for r in per)}/{len(per)}':>14s}")

    print(f"\n{'clip':26s}" + "".join(f"{(s or '原始'):>16s}" for s in args.suffix))
    for c in clips:
        cells = []
        for suf in args.suffix:
            hit = [r for r in rows.get(suf, []) if r[0] == c]
            cells.append(f"{hit[0][1]:9.1f}cm({hit[0][2]})" if hit else f"{'--':>16s}")
        if any("--" not in x for x in cells):
            print(f"{c[:25]:26s}" + "".join(f"{x:>16s}" for x in cells))


if __name__ == "__main__":
    main()
