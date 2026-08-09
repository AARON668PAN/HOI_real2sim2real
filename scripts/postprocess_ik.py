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

Two things this also fixes, both found later:

`--lift` makes the retargeting park a hand on the wrong face of the object for a dozen
frames and then cross up to 16.7 cm in a single step -- the warp moves the object on the
robot's side only, so the target differential coordinates describe a hand on an object
`lift` lower than the one being held, and that has no unique resolution. Nothing inside the
QP fixed it: an absolute palm cost (`w_hand_position`) was tried at 0/5/20/60 and left the
jump at 13.9-16.7 cm. Here it goes away by construction, because the target is continuous
and each frame warm-starts from the last. Measured over six clips, worst single-frame palm
displacement in the object frame, and clips with a step over 6 cm:

    lift 0.30            9.2 cm, 3 of 6        after this step   4.8 cm, 0 of 6
    lift 0.20 + limits  11.4 cm, 1 of 6                          4.8 cm, 0 of 6
    lift 0.40 + limits  16.7 cm, 3 of 6                          4.8 cm, 0 of 6

And it returns the grasp accuracy the pose limits cost: hand-to-object-surface 0.45 -> 0.07
cm. Torso lean, knee, pelvis height, sole penetration and ankle jitter come out bit-for-bit
unchanged, since only the fourteen arm DoFs move.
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


def corpus_of(seq):
    """Which corpus a sequence id names. Decides how `build_targets` loads the human.

    Both spellings of a GRAB id have to work: the manifest writes `s5/hand_pass_1` and the
    output filename writes `s5__hand_pass_1`. ParaHome ids are a bare subject, `s10`, with
    the segment window carried separately.
    """
    import re
    if re.match(r"^sub\d+_[a-z]+_\d+", seq):
        return "omomo"
    if "/" in seq or "__" in seq:
        return "grab"
    return "parahome"


def build(obj, seq, corpus=None, window=None):
    """The retargeter (for its authoritative joint bounds and link mapping) plus the same
    per-frame targets the retargeting itself was scored against.

    The bounds MUST come from `robot_limits.gentle_robot_config`, not from a bare
    `RobotConfig`. A bare one ships `MANUAL_UB "27"/"34" = 1.4 rad`, which on this robot's
    sign convention permits 80 deg of elbow HYPEREXTENSION -- see `robot_limits.ELBOW_UB`.
    The retargeting is protected from that by a cost and by continuity with the previous
    frame; IK here is not, and it is the one part of the pipeline that will take the
    hyperextended branch outright, because reflecting the elbow through the shoulder-wrist
    axis puts the wrist in the same place for free. Measured with the bare config on four
    clips, elbows at -6.6 deg before this step and +80.2 after, on up to 83% of frames.
    """
    from types import SimpleNamespace
    from config_types.retargeter import RetargeterConfig
    from config_types.data_type import MotionDataConfig
    from examples.robot_retarget import build_retargeter_kwargs_from_config, create_task_constants
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from render_targets import build_targets

    import robot_limits

    cwd = os.getcwd()
    os.chdir(PKG)
    robot_cfg = robot_limits.gentle_robot_config(object_name=obj)
    # The data format decides `retargeter.demo_joints`, and preprocess_scene indexes the toe
    # names into that list -- build it with smplh for a GRAB clip and the lookup fails on
    # 'L_Foot'. Same mapping retarget_tasks uses.
    corpus = corpus or corpus_of(seq)
    fmt = {"omomo": "smplh", "parahome": "parahome"}.get(corpus, "smplx")
    motion_cfg = MotionDataConfig(data_format=fmt, robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=obj, object_dir=None)
    constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")
    kwargs = build_retargeter_kwargs_from_config(
        RetargeterConfig(), constants, os.path.join(PKG, f"models/{obj}/{obj}.urdf"),
        "object_interaction")
    rt = InteractionMeshRetargeter(**kwargs)
    targets, keys, scale, src_obj = build_targets(
        seq, obj, rt, corpus=corpus, window=window)
    os.chdir(cwd)
    return rt, targets, keys, scale, src_obj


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
    ap.add_argument("--seq", required=True,
                    help="GRAB uses the manifest id with the slash, e.g. s5/hand_pass_1")
    ap.add_argument("--corpus", default=None, choices=("omomo", "grab", "parahome"),
                    help="inferred from --seq when omitted")
    ap.add_argument("--window", type=int, nargs=2, default=None,
                    help="ParaHome only: the [start, end] the segment was cut from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hands", default="both", choices=("both", "grip"))
    ap.add_argument(
        "--threshold", type=float, default=0.0,
        help="cm. Correct a hand only if its median baseline error is at least this. "
             "0 (the default) corrects every hand.\n\n"
             "This used to default to 8, because correcting a hand that was already on the "
             "object gained nothing measurable and made it jerkier -- largebox 0.06 cm and "
             "whitechair 0.03 cm, wrist jitter 9.6 -> 31.2 mrad. `--smooth` removes that "
             "reason: the jitter came from the null space, not from the correction. Measured "
             "on six lifted-and-constrained clips at --smooth 1e-2, correcting both hands "
             "unconditionally takes hand-to-surface 0.45 -> 0.07 cm AND arm jitter 12.2 -> "
             "9.7 mrad, i.e. better on both. Raise it again only if --smooth is off.")
    ap.add_argument("--smooth", type=float, default=1e-2,
                    help="weight on |x - previous frame's x|^2, added to the squared "
                         "position error. A tie-break, not a tradeoff: seven arm DoFs "
                         "against a three-vector target leaves a four-dimensional null "
                         "space, and with the residual driven to 1e-6 m any member of it is "
                         "as good, so L-BFGS-B returns whichever one it happened to reach "
                         "and consecutive frames disagree. At the optimum the position error "
                         "this buys is about w * |dx| / |J|, so 1e-3 with a 0.05 rad step "
                         "and a 0.5 m/rad Jacobian costs 0.01 cm.\n\n"
                         "Measured on six clips, median over the set -- arm jitter, and the "
                         "median hand-to-target it costs:\n"
                         "  w=0     26.6 mrad, 0.0006 cm      w=1e-3  16.8, ~0.02\n"
                         "  w=1e-4  21.7,      ~0.001         w=1e-2   9.7, 0.16\n"
                         "  w=1e-1   -- ,      1.78 cm  <- too far\n"
                         "1e-2 is the default: hand-to-SURFACE is 0.06 cm at every weight "
                         "up to and including it, so the 0.16 cm is spent on the part of the "
                         "target that was never on the object anyway.")
    ap.add_argument("--anchor", type=float, default=1e-2,
                    help="weight on |x - the RETARGETED arm pose at this frame|^2. Same "
                         "role as --smooth and a different failure it fixes: --smooth only "
                         "asks consecutive IK frames to agree, so the arm can walk steadily "
                         "away from what the retargeting decided and never look jerky doing "
                         "it. That is how a null-space joint ends up somewhere absurd -- "
                         "measured, shoulder yaw reaches 103 deg after IK against 53 before, "
                         "and `robot_limits.SHOULDER_YAW_COST` cannot help because it is a "
                         "COST and IK here only reads bounds. Anchoring to the input pose "
                         "gives the same damping that cost gives the QP.")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    args.npz, args.out = os.path.abspath(args.npz), os.path.abspath(args.out)

    rt, targets, keys, _, src_obj = build(args.object, args.seq, args.corpus, args.window)
    model = rt.robot_model
    data = mujoco.MjData(model)
    d_in = np.load(args.npz)
    qpos = d_in["qpos"].copy()
    n = min(len(qpos), len(targets))

    # Carry the targets through the object, so they follow an augmented one.
    #
    # `build_targets` gives the human's wrist in the WORLD frame, which is right only while
    # the robot's object sits where the human's did. It does not under `--lift`: the warp
    # raises the object on the robot's side alone, so a world-frame target would pull the
    # hand to where the object used to be, `lift` below the one it is holding. Re-expressing
    # each target in the source object's frame and back out through the pose the trajectory
    # actually carries fixes that, and costs nothing when the two poses agree -- which is
    # exactly the un-augmented case, where this reduces to the identity.
    if src_obj is not None and len(src_obj) >= n:
        from scipy.spatial.transform import Rotation as _R
        so = np.asarray(src_obj, dtype=float)
        # source is [qw,qx,qy,qz,x,y,z]; the trajectory's object channel is MuJoCo order.
        R_src = _R.from_quat(so[:n, [1, 2, 3, 0]]).as_matrix()
        p_src = so[:n, 4:7]
        R_aug = _R.from_quat(qpos[:n][:, [42, 43, 44, 41]]).as_matrix()
        p_aug = qpos[:n, 38:41]
        local = np.einsum("tji,tkj->tki", R_src, targets[:n] - p_src[:, None, :])
        targets = np.einsum("tij,tkj->tki", R_aug, local) + p_aug[:, None, :]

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

            prev = warm[wk]
            anchor = qpos[t][adr].copy()      # the retargeted arm, before this step edits it

            def err(x, _q=q, _tgt=tgt, _adr=adr, _hid=hand_id, _prev=prev, _anc=anchor):
                qq = _q.copy()
                qq[_adr] = x
                data.qpos[:] = qq
                mujoco.mj_forward(model, data)
                e = float(np.sum((data.xpos[_hid] - _tgt) ** 2))
                if args.smooth and _prev is not None:
                    e += args.smooth * float(np.sum((x - _prev) ** 2))
                if args.anchor:
                    e += args.anchor * float(np.sum((x - _anc) ** 2))
                return e

            x0 = q[adr].copy() if prev is None else prev.copy()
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
