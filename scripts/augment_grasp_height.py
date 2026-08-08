"""Raise the height the object is grasped at, by warping the object trajectory and re-solving.

The robot cannot reach as low as the human does: measured over 300 clips, `waist_pitch`
sits on its 45 deg limit for >=75% of them and the pelvis drops to 26 cm. The cause is the
object -- largebox rests at z = 18 cm (its own half-height, on the floor) in every one of
the 329 largebox clips, so every pickup is a floor pickup.

This does not post-process the solved trajectory. It moves the object and re-solves, which
is the same thing the shipped `--augmentation` does (`parallel_robot_retarget.py:96`
translates the object +-0.2 m in xy and rotates it +-45 deg). Re-solving is what keeps the
result physically consistent -- feet stay on the floor, nothing interpenetrates -- and it
is why the grasp survives: `retarget_motion` builds the human's interaction mesh in the
ORIGINAL object frame and the robot's in the AUGMENTED one, so the robot reproduces the
human's pose *relative to the object*. Move the object up and the grip goes up with it, by
construction, with no extra cost term.

Why the warp is height-gated rather than the shipped frame-index decay
---------------------------------------------------------------------
`augment_object_poses` applies the full offset until `extract_object_first_moving_frame`
and then decays it as exp(-(t-idx)/50). That is right for xy but wrong here, twice over:

  * the detector fires on the 7-vector's velocity, so it catches a wobble, not the lift.
    On sub16_largebox_022 it returns frame 32 while the box does not leave the floor until
    frame ~96 -- by then the offset has decayed to exp(-64/50) = 0.28 and most of the lift
    is gone.
  * it is one-shot. sub3_largebox_017 picks the box up at frame ~50 and puts it back down
    on the floor at frame ~160, and the put-down is where waist pitch returns to 38-45 deg.
    A decay that has long since expired does nothing for it.

So the offset is gated on the object's own height instead:

    offset(t) = lift * clip(1 - (z(t) - z_rest) / blend, 0, 1)

Box at rest -> full offset (it is standing on a pedestal `lift` high). Box `blend` above
its resting height -> no offset (it is being carried, at the height the human carried it).
Smooth and monotone in between, symmetric between pickup and put-down, and it needs no
phase detection at all. Monotonicity requires lift < blend: d(z_new)/d(z) = 1 - lift/blend,
so at lift >= blend the warp would fold the trajectory back on itself.

The foot ceiling, and why it is not optional
--------------------------------------------
Raising the object in a formulation that is entirely object-relative asks the *whole*
robot to rise with it -- feet included. Every other constraint here is one-sided downward
(non-penetration) or acts on xy (foot sticking), so nothing forbids that, and the first
version of this script duly produced a robot flying 30 cm off the ground with its pelvis
at 114.7 cm. `foot_ceiling` bounds each contact frame by its own height in the original
solve; see that function for why a per-frame one-sided ceiling works where the two-sided
`FootLockConfig.windows` pin does not.

What this cannot do
-------------------
The human is not warped -- only the object is. Once the feet are held down the mesh still
wants the robot `lift` higher, and that residual is paid as shape distortion, which grows
with `lift`. It is real but it is not where intuition puts it: at lift 0.30 the grip is
untouched (hand->box surface median -3.88 -> -3.91 cm) and the feet are untouched (sole
z min -0.50 -> -0.49 cm); what moves is the pose, which is the point. Watch those two
numbers anyway -- they are what tells you the lift has gone too far.

Nothing supports the raised object. The pedestal is implied, not modelled: the box simply
rests at `z_rest + lift` with no geometry under it. That is fine for kinematic retargeting
and for training CoarseNet, which never simulates contact, but a physics-tracking stage
would need a real support added to the scene or the box will fall.

    python scripts/augment_grasp_height.py --seq sub3_largebox_017 --object largebox \
        --lift 0.30 --out data/demo_grasp_height
"""

import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src"), os.path.dirname(os.path.dirname(PKG))]


def warp_object_z(object_poses, lift, blend, skip_above=0.50):
    """Height-gated z offset on object poses in [qw,qx,qy,qz,x,y,z] order.

    The offset is RELATIVE to each object's own resting height, not a placement into some
    absolute band: an object resting at 8 cm ends up at 28 cm and one resting at 90 cm would
    end up at 110. `skip_above` is what stops the second case. The lift exists to remove the
    robot's need to fold over a floor object, so an object already at waist height has
    nothing to gain from it, and raising it anyway only floats it above the surface it was
    sitting on. None disables the gate.

    Measured over the four task subsets: OMOMO objects rest at 6.5-34.3 cm and are what the
    lift is for; GRAB/ParaHome objects rest at 69-117 cm, on a table, and are not. Those two
    corpora happen to be spared today only because `--lift` needs a nominal solve and only
    OMOMO has one -- an accident of coverage, not a rule, which is why the rule is here.

    Returns (warped, z_rest, offset) with offset in metres per frame; offset is all zeros
    when the gate fires, so a caller can tell.
    """
    if lift >= blend:
        raise SystemExit(f"--lift ({lift}) must be < --blend ({blend}); see the module docstring")
    z = object_poses[:, -1]
    # 5th percentile, not min or z[0]: the resting plateau is where the box spends most of
    # a pickup clip, and a percentile ignores both a single low outlier and a clip that
    # happens to start mid-carry.
    z_rest = float(np.percentile(z, 5))
    if skip_above is not None and z_rest >= skip_above:
        return object_poses.copy(), z_rest, np.zeros(len(z))
    offset = lift * np.clip(1.0 - (z - z_rest) / blend, 0.0, 1.0)
    out = object_poses.copy()
    out[:, -1] = z + offset
    return out, z_rest, offset


def foot_ceiling(model, q_nominal, margin):
    """Per-contact-frame, per-frame upper bound on foot height, from the original solve.

    Without it the augmentation does not work at all. The interaction mesh is built in the
    object's frame, so raising the object by `lift` asks the *whole* robot -- feet included
    -- to rise by `lift`, and every constraint that could object is either one-sided
    downward (non-penetration) or acts on xy only (foot sticking). Nothing forbids the
    robot from simply floating, and it does: measured on sub3_largebox_017 at lift 0.30,
    the pelvis reached 114.7 cm and the feet 30 cm off the ground.

    "No higher than the un-augmented motion went, plus `margin`" is the whole rule. It is
    satisfied by the nominal pose by construction, so it can never be why a frame goes
    infeasible; it is one-sided, so it never fights the floor bound underneath it; and it
    is per-frame, so the step the original solve took survives intact -- which the
    two-sided `windows` pin cannot manage (upstream's own note: it flattens stepping to
    0.51 cm from 6.36). What is left over -- the mesh still wanting the robot `lift` higher
    -- has to be paid where the constraints allow, which is the legs and the back. That is
    standing up and reaching, i.e. the pose we were asking for.

    THE LAST SENTENCE IS WRONG, and it matters when picking `margin`. The residual is not
    paid by the legs and the back: it is paid by the feet rising to this bound and staying
    there. THE MARGIN IS THE FLOAT. Measured on the generated grid, over 40 clips each, on
    the contact points the nominal had on the ground:

        margin 2 cm   float 2.00 cm median, 29 of 40 clips over 1 cm, several at the
                      ceiling for 100% of their stance frames
        margin 5 cm   float 5.00 cm

    So raising it to cure infeasibility buys float one for one, across every clip, to
    rescue a few. Two attempts to have it both ways were measured and neither works: a
    matching lower bound at nominal - m changes nothing (it stops a foot SINKING, which was
    never the problem -- 2/3/5/10 cm still float 2.00/3.00/5.00/9.61), and a margin that
    ramps with the nominal height, tight on stance and loose on swing, cut the feasible
    fraction from 5 of 8 test clips to 2 of 8 for reasons not yet understood -- it is a
    pointwise superset of the uniform bound, so it should not have.

    Leave it at 2 cm and drop the clips that fail. If the float has to go, the fix is
    upstream of this bound: stop the object warp from asking the robot to rise at all.
    """
    import mujoco

    d = mujoco.MjData(model)
    names = [f"{s}_foot_contact_{p}" for s in ("left", "right")
             for p in ("heel", "center", "tip")]
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    z = {n: [] for n in names}
    for t in range(len(q_nominal)):
        d.qpos[:] = q_nominal[t]
        mujoco.mj_forward(model, d)
        for n, b in ids.items():
            z[n].append(float(d.xpos[b][2]) + margin)
    return {n: tuple(v) for n, v in z.items()}


def pin_with_fallback(rt):
    """Let a frame whose stance pin is momentarily infeasible solve without it.

    A hard constraint in an SQP has to be satisfiable from the *current* iterate, and the
    pin is not, at the frames where a window opens: the augmented solve has drifted from
    the nominal the windows were derived from, so the foot can be 10-20 cm from z = 0 when
    the pin switches on, and the trust region forbids closing that in one step. Those
    frames are the transitions -- a handful per clip -- and everywhere else the pin holds.

    Dropping it there is not the same as dropping the floor: the one-sided non-penetration
    bound applies on every frame regardless, so a fallback frame can still not sink through
    the ground, it just may briefly ride above it. The count is reported; if it stops being
    a handful, the pin is fighting the motion rather than the drift and the lift is too big.

    `iterate` rebinds `q_n` locally and only returns on success, so the caller's pose is
    untouched by the failed attempt and the retry starts from exactly the same state.
    """
    orig_iterate, orig_lookup = rt.iterate, rt._is_foot_locked_in_window
    state = {"skip": set()}

    def lookup(key, frame_idx):
        return None if frame_idx in state["skip"] else orig_lookup(key, frame_idx)

    def iterate(*a, **kw):
        try:
            return orig_iterate(*a, **kw)
        except RuntimeError:
            state["skip"].add(kw["frame_idx"])
            return orig_iterate(*a, **kw)

    rt._is_foot_locked_in_window = lookup
    rt.iterate = iterate
    return state


# The constrained-robot config lives in scripts/robot_limits.py -- one implementation,
# shared with scripts/retarget_tasks.py.
from robot_limits import gentle_robot_config  # noqa: E402


def build(seq, obj, retargeter_config=None, robot_config=None):
    """Everything `process_single_task` sets up before the augmentation loop, in the same
    order -- so the only difference from a shipped `--augmentation` run is the warp."""
    from pathlib import Path
    from types import SimpleNamespace

    from config_types.data_type import MotionDataConfig
    from config_types.retargeter import RetargeterConfig
    from config_types.robot import RobotConfig
    from examples.robot_retarget import (build_retargeter_kwargs_from_config,
                                         convert_object_poses_to_mujoco_order,
                                         create_task_constants, load_motion_data,
                                         setup_object_data)
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from utils import extract_foot_sticking_sequence_velocity, preprocess_motion_data

    robot_cfg = robot_config or RobotConfig(robot_type="hu_d04")
    motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=obj, object_dir=None, object_sample_count=300,
                               ground_range=1.0, ground_size=10)
    constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")

    data_dir = Path(os.path.join(ROOT, "data/omomo_source"))
    human_joints, object_poses, smpl_scale = load_motion_data(
        "object_interaction", "smplh", data_dir, seq, constants, motion_cfg)

    object_local_pts, object_local_pts_demo, object_urdf = setup_object_data(
        "object_interaction", constants, None, smpl_scale, task_cfg, augmentation=False)

    kwargs = build_retargeter_kwargs_from_config(
        retargeter_config or RetargeterConfig(), constants, object_urdf, "object_interaction")
    rt = InteractionMeshRetargeter(**kwargs)

    human_joints, object_poses, _ = preprocess_motion_data(
        human_joints, rt, motion_cfg.toe_names, scale=smpl_scale, object_poses=object_poses)

    foot_sticking = extract_foot_sticking_sequence_velocity(
        human_joints, rt.demo_joints, motion_cfg.toe_names)
    # Kept before the driver's frame-0 exception is applied. That exception is about xy
    # sticking -- it stops the solve being pinned to wherever the initialisation put the
    # feet -- and it must not propagate to the z pin: leaving frame 0 unpinned lets the
    # robot float 26 cm on the first frame, and the two-sided pin at frame 1 then has to
    # undo that inside one SQP step, which the trust region makes infeasible. Pinned from
    # frame 0 the gap never opens.
    stance = [dict(f) for f in foot_sticking]
    # Same as the shipped driver.
    foot_sticking[0][motion_cfg.toe_names[0]] = False
    foot_sticking[0][motion_cfg.toe_names[1]] = False

    return SimpleNamespace(
        rt=rt, human_joints=human_joints, object_poses=object_poses,
        foot_sticking=foot_sticking, stance=stance, obj_pts=object_local_pts,
        obj_pts_demo=object_local_pts_demo, smpl_scale=smpl_scale,
        toe_names=motion_cfg.toe_names,
        to_mujoco=convert_object_poses_to_mujoco_order)


# ---------------------------------------------------------------- measurement

FOOT = [f"{s}_foot_contact_{p}" for s in ("left", "right") for p in ("heel", "center", "tip")]
OBJ = 7 + 31  # object free joint in qpos


def measure(qpos, mjcf, hand_radius=0.10):
    """The quantities this augmentation is supposed to move, plus the ones it could break.

    `hand -> box surface` uses the same sphere-of-radius-0.10 stand-in for the hand that
    `coarsenet/robots.py` calibrated for contact labelling -- this robot's shipped hand
    mesh belongs to a different revision, so the frame is not the surface.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(mjcf)
    d = mujoco.MjData(m)
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT]
    hands = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_hand_contact")
             for s in ("left", "right")]
    wp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
    kn = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_knee_joint")
          for s in ("left", "right")]

    # object mesh verts, for a real surface distance rather than a centre distance
    obj_geoms = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        b = m.geom_bodyid[g]
        if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE \
                and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "") != "base_link":
            mi = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mi], m.mesh_vertnum[mi]
            obj_geoms.append((g, m.mesh_vert[a:a + n].astype(float)))

    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot
    sole, gap, in_box = [], [], []
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        sole.append(min(d.xpos[i][2] for i in feet))
        if obj_geoms:
            ov = np.vstack([d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                            for g, v in obj_geoms])
            tree = cKDTree(ov)
            per_hand = [tree.query(d.xpos[h][None])[0][0] - hand_radius for h in hands]
            gap.append(min(per_hand))
            # Where on the object each hand sits, in the object's own frame. The lift must
            # leave this untouched -- the whole augmentation is a rigid shift of the object
            # trajectory -- so any movement here means the grasp is being distorted.
            Rm = Rot.from_quat(qpos[t, OBJ + 3:OBJ + 7], scalar_first=True).as_matrix()
            in_box.append([(Rm.T @ (d.xpos[h] - qpos[t, OBJ:OBJ + 3]))[2]
                           if per_hand[i] < 0.02 else np.nan
                           for i, h in enumerate(hands)])

    z = qpos[:, OBJ + 2]
    z_rest = float(np.percentile(z, 5))
    # "grasp height" = where the box is while a hand is actually on it and it is still low.
    on = np.array(gap) < 0.02 if gap else np.zeros(len(z), bool)
    low = z < z_rest + 0.15
    grasp = z[on & low]

    ib = np.asarray(in_box, dtype=float) if in_box else np.zeros((0, 2))
    with np.errstate(invalid="ignore"):
        lo_hand = np.nanmedian(ib[:, 1]) * 100 if ib.size and not np.isnan(ib[:, 1]).all() else float("nan")
        hi_hand = np.nanmedian(ib[:, 0]) * 100 if ib.size and not np.isnan(ib[:, 0]).all() else float("nan")

    return {
        "L grasp in box frame (cm)": hi_hand,
        "R grasp in box frame (cm)": lo_hand,
        "grasp height (cm)": float(np.median(grasp)) * 100 if grasp.size else float("nan"),
        "box rest z (cm)": z_rest * 100,
        "pelvis z min (cm)": float(qpos[:, 2].min()) * 100,
        "waist pitch max (deg)": float(np.degrees(qpos[:, m.jnt_qposadr[wp]]).max()),
        "knee max (deg)": float(max(np.degrees(qpos[:, m.jnt_qposadr[k]]).max() for k in kn)),
        "hand -> box surface min (cm)": float(np.min(gap)) * 100 if gap else float("nan"),
        "hand -> box surface med (cm)": float(np.median(gap)) * 100 if gap else float("nan"),
        "frames gripping (%)": 100.0 * float(on.mean()),
        "sole z min (cm)": float(np.min(sole)) * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="e.g. sub3_largebox_017")
    ap.add_argument("--object", required=True)
    ap.add_argument("--lift", type=float, default=0.30,
                    help="m. How high the pedestal the object rests on is. Must be < --blend.")
    ap.add_argument("--blend", type=float, default=0.45,
                    help="m. How far above its resting height the object has to rise before "
                         "the offset is fully gone, i.e. before it counts as 'being carried'.")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/demo_grasp_height"))
    ap.add_argument("--original", default=None,
                    help="the _original.npz to use as q_nominal; inferred from --seq if omitted")
    ap.add_argument("--foot-margin", type=float, default=0.01,
                    help="m. How much higher than the original solve a foot may go. Too "
                         "loose and the robot floats again; too tight and the solver has "
                         "no slack at all to absorb the mesh's pull.")
    ap.add_argument("--floor-tol", type=float, default=5e-3,
                    help="m. Slack on the one-sided floor bound. The shipped default; it "
                         "is what holds sole penetration at -0.50 cm.")
    ap.add_argument("--no-foot-ceiling", action="store_true",
                    help="reproduce the unbounded solve, which floats; for comparison only")
    ap.add_argument("--waist-cost", type=float, default=0.0,
                    help="weight pulling torso pitch toward neutral (upright), applied on "
                         "every frame of the clip -- not just the pickup. 0 disables it. "
                         "Try 0.1-0.2, the same range the shipped ankle/wrist regularisers "
                         "use; see gentle_robot_config() for why a cost and not a hard cap.")
    ap.add_argument("--waist-ceiling", type=float, default=None,
                    help="rad. Hard upper bound on torso pitch, every frame. Only needed as "
                         "a safety cap on top of --waist-cost; the URDF's own 0.785 rad "
                         "(45 deg) applies if omitted.")
    ap.add_argument("--root-floor", type=float, default=None,
                    help="m. Hard lower bound on pelvis height, every frame. Global and "
                         "unconditional -- do not use on objects that need a real crouch "
                         "(chairs, floor-level tasks): it can make those frames infeasible.")
    ap.add_argument("--measure-only", action="store_true")
    args = ap.parse_args()

    # Absolute: the solve runs with the cwd moved into the package, so a relative --out
    # would land inside the vendored tree rather than where the caller asked.
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    orig = args.original or os.path.join(
        ROOT, f"data/hu_d04_retargeted/{args.object}/{args.seq}_original.npz")
    if not os.path.exists(orig):
        raise SystemExit(f"no original solve to use as nominal: {orig}")
    tag = f"lift{int(args.lift * 100)}"
    if args.waist_cost:
        tag += f"_wc{args.waist_cost:g}"
    if args.waist_ceiling is not None:
        tag += f"_wceil{args.waist_ceiling:g}"
    if args.root_floor is not None:
        tag += f"_rf{int(args.root_floor * 100)}"
    dest = os.path.join(args.out, f"{args.seq}_{tag}.npz")
    mjcf = os.path.join(PKG, f"models/hu_d04/hu_d04_31dof_w_{args.object}.xml")

    if not args.measure_only:
        cwd = os.getcwd()
        os.chdir(PKG)  # the package resolves models/ and meshes relative to itself
        try:
            robot_cfg = (gentle_robot_config(args.waist_cost, args.waist_ceiling, args.root_floor)
                         if (args.waist_cost or args.waist_ceiling is not None
                             or args.root_floor is not None) else None)
            if robot_cfg is not None:
                print(f"gentle bounds: waist_cost={args.waist_cost} "
                      f"waist_ceiling={args.waist_ceiling} root_floor={args.root_floor}")
            b = build(args.seq, args.object, robot_config=robot_cfg)
            q_nominal = np.load(orig)["qpos"]

            # The pin is derived from the nominal solve, which only exists after `build`,
            # so re-run the initialiser rather than constructing a second retargeter.
            # `_init_foot_lock` writes nothing but its own three fields.
            if not args.no_foot_ceiling:
                from config_types.retargeter import FootLockConfig
                ceil = foot_ceiling(b.rt.robot_model, q_nominal, args.foot_margin)
                b.rt._init_foot_lock(FootLockConfig(
                    enable=True, z_floor=0.0, tolerance=args.floor_tol, ceiling=ceil))
                hi = max(max(v) for v in ceil.values())
                print(f"foot ceiling: nominal height + {args.foot_margin * 100:.0f} cm, "
                      f"peaking at {hi * 100:.1f} cm")
                pin_state = pin_with_fallback(b.rt)

            warped, z_rest, offset = warp_object_z(b.object_poses, args.lift, args.blend)
            print(f"\nbox rests at {z_rest * 100:.1f} cm -> {(z_rest + args.lift) * 100:.1f} cm "
                  f"(lift {args.lift * 100:.0f} cm, blend {args.blend * 100:.0f} cm)")
            print(f"offset applied: {offset.min() * 100:.1f} .. {offset.max() * 100:.1f} cm "
                  f"over {len(offset)} frames, full-offset on "
                  f"{100 * (offset > 0.99 * args.lift).mean():.0f}% of them\n")

            if len(q_nominal) != len(warped):
                raise SystemExit(f"nominal has {len(q_nominal)} frames, motion has {len(warped)}")

            t0 = time.time()
            b.rt.retarget_motion(
                human_joint_motions=b.human_joints,
                object_poses=b.to_mujoco(b.object_poses),
                object_poses_augmented=b.to_mujoco(warped),
                object_points_local_demo=b.obj_pts_demo,
                object_points_local=b.obj_pts,
                foot_sticking_sequences=b.foot_sticking,
                q_a_init=q_nominal[0],
                q_nominal_list=q_nominal,
                original=False,   # augmentation run: nominal tracking decays, as upstream
                dest_res_path=dest,
            )
            print(f"solved in {time.time() - t0:.0f}s")
            if not args.no_foot_ceiling:
                sk = sorted(pin_state["skip"])
                print(f"foot ceiling dropped on {len(sk)}/{len(warped)} frames"
                      + (f": {sk}" if 0 < len(sk) <= 20 else ""))
        finally:
            os.chdir(cwd)

    a = measure(np.load(orig)["qpos"], mjcf)
    c = measure(np.load(dest)["qpos"], mjcf)
    print(f"\n{'':30s} {'original':>10s} {'lift ' + str(int(args.lift * 100)) + 'cm':>10s}")
    for k in a:
        print(f"{k:30s} {a[k]:10.2f} {c[k]:10.2f}")


if __name__ == "__main__":
    main()
