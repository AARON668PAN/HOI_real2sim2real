"""Say what the robot's feet may do, instead of which human joint they should imitate.

Retargeting matches the robot's foot frames to a human's foot joints, and those are not
the same kind of object. Every `*_foot_contact_*` frame on HU_D04 is a point ON the sole --
heel, centre and tip all sit 6.25 cm below the ankle, coplanar, because together they ARE
the sole plane. A mocap foot joint is a centre of rotation inside the foot: ParaHome's
`jBallFoot` sits a median 3.3 cm off the ground with the foot flat on it.

Reconciling those by picking a better correspondence does not work, and both directions
were tried and measured:

    L_Foot -> foot_contact_tip      toe lifted to meet the joint -> heel 11-14 cm up,
                                    ankle pitch +7 to +18 deg. Permanent tiptoe.
    L_Foot -> foot_contact_center   sole centre lifted instead   -> toe 15-21 cm up,
                                    ankle pitch -30 to -43 deg. Standing on the heels.

Neither is a mapping bug; the quantities genuinely differ. So this module stops asking and
states the requirement directly, which is also what the data is actually for -- these
trajectories are references for a robot, not a reconstruction of a person:

    planted   all three contact points at z = 0, i.e. the sole flat on the floor
    swinging  the whole foot above a clearance, i.e. lifted rather than dragged

Both are hard constraints (`FootLockConfig`), and the interaction mesh is a soft cost, so
the foot does what it is told and the leg absorbs the difference. That inverts the usual
priority on purpose: for the feet, plausibility for THIS robot outranks fidelity to the
human.

Upstream's own note warns that a two-sided pin flattens stepping -- measured 6.36 cm of
step height down to 0.51 cm. That is true when the pin is applied to every frame. Applied
only to the frames that are already planted, it forbids nothing the motion was doing, and
the swing frames keep their clearance bound instead.
"""

import numpy as np

FOOT_POINTS = ("heel", "center", "tip")
SIDES = ("left", "right")


def foot_frames(model):
    import mujoco
    return {f"{s}_foot_contact_{p}":
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}")
            for s in SIDES for p in FOOT_POINTS}


def stance_from_reference(model, qpos, plant_cm=3.0, speed_cm=1.5):
    """Per-side, per-frame: is this foot planted, in a reference solve?

    Two tests, both necessary. Height alone calls a foot planted while it skims the ground
    mid-stride; speed alone calls it planted at the top of a swing where it briefly hovers.
    Requiring the sole to be both low and slow is what "planted" means.

    Read off a reference trajectory rather than off the human, because the question being
    asked is about the robot's own geometry -- how far ITS sole is from the floor -- and
    the human's foot joint cannot answer that (see the module docstring).
    """
    import mujoco

    d = mujoco.MjData(model)
    ids = foot_frames(model)
    z = {s: [] for s in SIDES}
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(model, d)
        for s in SIDES:
            z[s].append(min(d.xpos[ids[f"{s}_foot_contact_{p}"]][2] for p in FOOT_POINTS))
    out = {}
    for s in SIDES:
        a = np.asarray(z[s])
        v = np.abs(np.gradient(a)) * 100          # cm per frame
        out[s] = (a * 100 <= plant_cm) & (v <= speed_cm)
    return out


def stance_from_human(foot_z, speed_cm_per_frame, floor_z, plant_cm=3.0, speed_cm=1.0):
    """Per-side planted flags from the human, using height AND speed.

    Speed alone is not enough, and getting this wrong is what made the flat-foot pin jerky
    rather than smooth. `extract_foot_sticking_sequence_velocity` tests horizontal velocity
    only, so a foot held still in mid-air reads as planted: measured on ParaHome s105, it
    called 96% of frames planted while the lower foot never came within 3.7 cm of the floor
    all window. Pinning those frames commanded the foot down by 4-10 cm every frame against
    a mesh that wanted it where it was, and the solver's tug-of-war IS the jitter --
    whole-body second difference 10.3 -> 22.2 mrad.

    Height is measured against each foot's own minimum over the WHOLE sequence, not an
    absolute z. Both corrections matter: a mocap foot joint sits inside the foot (ParaHome's
    jBallFoot is a median 3.3 cm up with the sole flat), so an absolute threshold measures
    the anatomy rather than the contact; and a 5 s window cut from 151 s of walking need
    not contain a fully planted frame at all, so the window's own minimum is not a floor.
    """
    rel = (foot_z - floor_z) * 100
    return (rel <= plant_cm) & (speed_cm_per_frame <= speed_cm)


def build(model, qpos, stance=None, plant_cm=3.0, speed_cm=1.5, clearance_cm=4.0,
          ramp=8, min_run=4):
    """-> (windows, clearance) for FootLockConfig.

    `windows` pins every planted frame's foot flat at z = 0. `clearance` lifts the swing
    frames off the floor, ramped over `ramp` frames.

    Both smoothing knobs exist because the first version was measurably jerky -- whole-body
    RMS second difference went from 10.3 to 20.5 mrad, and the worst frames (407 mrad)
    landed exactly on window boundaries. Two causes, both addressed here:

      * a binary window switches a hard three-point pin on between one frame and the next,
        and the SQP has one trust region to absorb it. `min_run` drops runs too short to be
        worth the transition, and `ramp` is now long enough that the clearance profile
        changes by under a centimetre per frame.

      * the pin is on all three contact points at once, so the ankle is fully determined
        while it holds and free the moment it lifts. The jerk does not disappear, it moves
        -- ankle second difference actually improved (14.1 -> 15.2, 30.8 -> 16.9) while the
        knee doubled (9.5 -> 17.3). Softening the boundary is what keeps the leg from
        having to make up the difference in one step.
    """
    # `stance` may be supplied from the human's own velocity-based flags. Prefer that over
    # reading it off a reference solve when the reference is itself suspect: a pass that
    # came out floating and on tiptoe reports no planted frames at all, so deriving the
    # windows from it produces an empty policy that changes nothing -- measured, 6 of 8
    # ParaHome clips got zero flat-foot frames that way. The human's flags come from foot
    # SPEED, which is invariant to the joint-centre-versus-sole offset that broke every
    # attempt to map the two feet onto each other.
    if stance is None:
        stance = stance_from_reference(model, qpos, plant_cm, speed_cm)
    n = len(qpos)

    windows = {}
    for s in SIDES:
        runs, start = [], None
        for i, on in enumerate(list(stance[s]) + [False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                if i - start >= min_run:
                    runs.append((start, i - 1))
                start = None
        windows[s] = runs

    # Distance in frames to the nearest planted frame, per side -> a ramp that is 0 at a
    # plant and full `clearance` once `ramp` frames away from one.
    clearance = {}
    for s in SIDES:
        planted = np.flatnonzero(stance[s])
        if planted.size == 0:
            # No planted frame anywhere in this window. Do NOT hold the foot up: a window
            # cut from mid-stride legitimately contains no plant, and applying the swing
            # clearance to all of it floats the robot for the entire clip -- measured, sole
            # pinned at exactly 4.00 cm, the clearance value, on 8 of 8 ParaHome segments.
            # With nothing to say, this side says nothing and the one-sided floor stands.
            prof = np.zeros(n)
        else:
            dist = np.abs(np.arange(n)[:, None] - planted[None, :]).min(axis=1)
            prof = np.clip(dist / max(ramp, 1), 0.0, 1.0) * (clearance_cm / 100.0)
        for p in FOOT_POINTS:
            clearance[f"{s}_foot_contact_{p}"] = tuple(prof)
    return windows, clearance
