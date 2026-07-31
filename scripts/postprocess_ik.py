"""Post-process a retargeted trajectory: place the hands on their targets with arm-only IK.

Why a post-step instead of a cost inside the retargeting objective:

The Laplacian term matches *shape* -- each vertex's offset from the centroid of its
Delaunay neighbours -- and never asks any vertex to be at an absolute position. So where
the hand lands is a by-product, and it lands 6-12 cm from the human's wrist depending on
the object (tripod 8.0, floorlamp 11.8 cm) with no physical reason for the difference.

Adding an absolute hand cost to that objective sets up a genuine two-objective tradeoff
on the hand vertex, and tuning it by weight went badly: w=60 gave 10.5 cm, w=150 gave
12.5 cm (non-monotonic), with wrist jitter rising 1.5-2x.

But a pure IK test showed the target is reachable *with the rest of the body frozen at the
already-solved pose* -- median error 0.0005 cm over 221 frames, within the shipped wrist
clamps, zero bound violations. So the correction needs no tradeoff at all if it is applied
lexicographically (hand position wins, on arm DOFs only) rather than by weights. Legs,
feet and base are untouched by construction, so every foot metric is preserved exactly.

    python scripts/postprocess_ik.py --npz in.npz --object floorlamp \
        --seq sub10_floorlamp_000 --out out.npz

    # only fix the hand that actually grips (default: both)
    python scripts/postprocess_ik.py ... --hands grip
"""

import argparse
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src"), os.path.join(ROOT, "scripts")]

ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_yaw", "wrist_pitch", "wrist_roll"]


def build(obj, seq):
    """The retargeter (for its authoritative joint bounds and link mapping) plus the same
    per-frame targets the retargeting itself was scored against."""
    from types import SimpleNamespace
    from config_types.robot import RobotConfig
    from config_types.retargeter import RetargeterConfig
    from config_types.data_type import MotionDataConfig
    from examples.robot_retarget import build_retargeter_kwargs_from_config, create_task_constants
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from render_targets import build_targets

    cwd = os.getcwd()
    os.chdir(PKG)
    robot_cfg = RobotConfig(robot_type="hu_d04")
    motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=obj, object_dir=None)
    constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")
    kwargs = build_retargeter_kwargs_from_config(
        RetargeterConfig(), constants, os.path.join(PKG, f"models/{obj}/{obj}.urdf"),
        "object_interaction")
    rt = InteractionMeshRetargeter(**kwargs)
    targets, keys, scale = build_targets(seq, obj, rt)
    os.chdir(cwd)
    return rt, targets, keys, scale


def object_verts(model):
    """(geom_id, local verts) for the object body's mesh geoms, for penetration checks."""
    out = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = model.geom_bodyid[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if not name.endswith("_link") or "wrist" in name or "ankle" in name:
            continue
        # the object body is the one carrying the second free joint
        if model.body_jntnum[body] and model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE:
            mi = model.geom_dataid[g]
            a, n = model.mesh_vertadr[mi], model.mesh_vertnum[mi]
            out.append((g, model.mesh_vert[a:a + n].astype(float)))
    return out


def hand_verts(model, side):
    out = []
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_roll_link")
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_bodyid[g] == bid:
            mi = model.geom_dataid[g]
            a, n = model.mesh_vertadr[mi], model.mesh_vertnum[mi]
            out.append((g, model.mesh_vert[a:a + n].astype(float)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hands", default="both", choices=("both", "grip"))
    ap.add_argument(
        "--threshold", type=float, default=8.0,
        help="cm. Correct a hand only if its median baseline error is at least this. "
             "Below it the correction is a net loss: measured on the five test objects, "
             "hands starting 8-12 cm out (floorlamp/tripod/clothesstand) end up both on "
             "target AND smoother (wrist jitter 38.9->4.1 mrad on floorlamp), while hands "
             "already touching the object (largebox 0.06 cm, whitechair 0.03 cm) gain "
             "nothing measurable and get jerkier (9.6->31.2 mrad). 0 disables the check.")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    args.npz, args.out = os.path.abspath(args.npz), os.path.abspath(args.out)

    rt, targets, keys, _ = build(args.object, args.seq)
    model = rt.robot_model
    data = mujoco.MjData(model)
    d_in = np.load(args.npz)
    qpos = d_in["qpos"].copy()
    n = min(len(qpos), len(targets))

    obj_m = object_verts(model)
    sides = {"L_Wrist": "left", "R_Wrist": "right"}

    # Which hand grips: whichever target sits closest to the object over the sequence.
    if obj_m:
        gd = {}
        for wk, side in sides.items():
            if wk not in keys:
                continue
            data.qpos[:] = qpos[0]
            mujoco.mj_forward(model, data)
            dd = []
            for t in range(0, n, max(1, n // 20)):
                data.qpos[:] = qpos[t]
                mujoco.mj_forward(model, data)
                ov = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in obj_m])
                dd.append(cKDTree(ov).query(targets[t, keys.index(wk)][None])[0][0])
            gd[wk] = float(np.median(dd))
        grip = min(gd, key=gd.get) if gd else None
    else:
        grip = None

    chosen = [k for k in sides if k in keys] if args.hands == "both" else [grip]
    chosen = [k for k in chosen if k]

    # Baseline error per hand, before deciding whether correcting it is worth it.
    baseline = {}
    for wk in chosen:
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{sides[wk]}_hand_contact")
        e = []
        for t in range(0, n, max(1, n // 30)):
            data.qpos[:] = qpos[t]
            mujoco.mj_forward(model, data)
            e.append(np.linalg.norm(data.xpos[hid] - targets[t, keys.index(wk)]))
        baseline[wk] = float(np.median(e)) * 100

    skipped = [wk for wk in chosen if args.threshold > 0 and baseline[wk] < args.threshold]
    chosen = [wk for wk in chosen if wk not in skipped]
    if not args.quiet:
        print(f"grip hand: {grip}")
        for wk, b in baseline.items():
            mark = "skip (below threshold)" if wk in skipped else "correct"
            print(f"  {wk}: baseline {b:5.2f} cm -> {mark}")
    if not chosen:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.savez(args.out, **{k: d_in[k] for k in d_in.files})
        if not args.quiet:
            print(f"nothing to correct; copied unchanged -> {args.out}")
        return

    # Bounds straight off the retargeter, so the MANUAL_LB/UB clamps stay authoritative.
    per_hand = {}
    for wk in chosen:
        side = sides[wk]
        adr, lo, hi = [], [], []
        for jn in ARM_JOINTS:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{jn}_joint")
            if j < 0:
                continue
            a = model.jnt_qposadr[j]
            adr.append(a)
            # q_a slot == qpos index here (q_a_init_idx = -7 -> q_a_indices = arange(0, nq_a))
            slot = int(np.where(rt.q_a_indices == a)[0][0])
            lo.append(rt.q_a_lb[slot])
            hi.append(rt.q_a_ub[slot])
        per_hand[wk] = (np.asarray(adr), np.asarray(lo), np.asarray(hi),
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_contact"),
                        hand_verts(model, side))

    before, after, pen_before, pen_after, viol = [], [], [], [], 0
    warm = {wk: None for wk in chosen}

    for t in range(n):
        q = qpos[t].copy()
        for wk in chosen:
            adr, lo, hi, hand_id, hverts = per_hand[wk]
            tgt = targets[t, keys.index(wk)]

            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            before.append(np.linalg.norm(data.xpos[hand_id] - tgt))
            if obj_m and hverts:
                ov = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in obj_m])
                tree = cKDTree(ov)
                hv = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in hverts])
                pen_before.append(tree.query(hv)[0].min())

            def err(x, _q=q, _tgt=tgt, _adr=adr, _hid=hand_id):
                qq = _q.copy()
                qq[_adr] = x
                data.qpos[:] = qq
                mujoco.mj_forward(model, data)
                return float(np.sum((data.xpos[_hid] - _tgt) ** 2))

            x0 = q[adr].copy() if warm[wk] is None else warm[wk].copy()
            x0 = np.clip(x0, lo, hi)
            r = minimize(err, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                         options={"maxiter": args.max_iter, "ftol": 1e-14})
            x = np.clip(r.x, lo, hi)
            if np.any(r.x < lo - 1e-9) or np.any(r.x > hi + 1e-9):
                viol += 1
            q[adr] = x
            warm[wk] = x

            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            after.append(np.linalg.norm(data.xpos[hand_id] - tgt))
            if obj_m and hverts:
                ov = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in obj_m])
                hv = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in hverts])
                pen_after.append(cKDTree(ov).query(hv)[0].min())
        qpos[t] = q

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, **{**{k: d_in[k] for k in d_in.files}, "qpos": qpos})

    if not args.quiet:
        b, a = np.asarray(before) * 100, np.asarray(after) * 100
        print(f"hand->target: {np.median(b):.2f} -> {np.median(a):.4f} cm "
              f"(max {b.max():.2f} -> {a.max():.4f})")
        if pen_after:
            pb, pa = np.asarray(pen_before) * 100, np.asarray(pen_after) * 100
            print(f"hand surface -> object: {np.median(pb):.2f} -> {np.median(pa):.2f} cm "
                  f"(min {pb.min():.2f} -> {pa.min():.2f})")
        print(f"bound violations: {viol}")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
