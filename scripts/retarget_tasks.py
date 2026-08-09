"""Retarget sampled segments from a task manifest onto HU_D04 with the pose limits applied.

The limits come from `scripts/robot_limits.py` -- one implementation, shared with
`augment_grasp_height.py`. They are robot-level and per-frame, so unlike the object-warp
augmentation they hold across the whole clip: walking, standing and carrying alike.

Why this exists rather than `batch_retarget.py --robot-config...`: the shipped driver goes
through tyro, and `MANUAL_LB/UB/COST` are `dict[str, float]` fields. Expressing "extend the
defaults with two more entries" on a command line means restating the whole dict, and
`_manual_lb` REPLACES rather than merges, so any omission silently drops the shipped
ankle-roll and wrist regularisers. Building the config in Python is the only way to extend
it without that trap.

Coverage: OMOMO only, for now. GRAB and ParaHome need a `("smplx", "hu_d04")` entry in
`JOINTS_MAPPINGS` -- only `("smplx", "g1")` exists -- plus a converter into the
pre-decoded npz that `load_motion_data`'s smplx branch reads. `--task t1/t3` will say so
rather than pretend.

    python scripts/retarget_tasks.py --task t2_inplace_bimanual_lift -n 25 --workers 12
"""

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
SUBSETS = os.path.join(ROOT, "data/subsets")
OUT_ROOT = os.path.join(ROOT, "data/hu_d04_tasks")
sys.path[:0] = [PKG, os.path.join(PKG, "src"), os.path.dirname(os.path.dirname(PKG)),
                os.path.join(ROOT, "scripts")]

OBJ_Q = 7 + 31

# Body pairs that this robot actually passes through, from `scripts/audit_self_collision.py`
# over 10 unaugmented clips. Nothing has ever forbidden self-intersection here --
# `SelfCollisionConfig.enable` defaults to False, neither driver sets it, and upstream's own
# only forwards the config -- so it went unmeasured until object augmentation made the feet
# cross. Worst penetration and share of frames within 2 cm, on the model's group-3 collision
# primitives:
#
#     right_elbow / right_hip_yaw        -5.45 cm    6.0%     the worst, and the most frequent
#     right_wrist_pitch / right_hip_yaw  -3.62       0.0%
#     left_wrist_pitch / left_hip_yaw    -3.15       0.0%
#     left_ankle_roll / right_ankle_roll -2.24       4.8%     0.03 cm once augmented
#     left_elbow / left_hip_yaw          -2.00       3.6%
#
# 15 of 317 checked pairs intersect at some point. These five are the ones worth constraining:
# they cover the deepest and the most frequent, and everything below them is under 1 cm.
# The two feet are NOT here, and cannot be: `foot_sticking` pins a planted foot's xy to
# within 1 mm of the previous frame while self-collision would demand it move 2.4 cm to
# undo an existing 2.24 cm overlap, both as hard constraints. Measured, every solve with the
# foot pair enabled is infeasible at any tolerance above zero, while these four succeed at
# 2 and 5 mm. Separating the feet needs the sticking pin relaxed on the same frames -- see
# `foot_sticking_ramp` for the machinery -- and is left undone rather than half-done.
SELF_COLLISION_PAIRS = [
    ("left_elbow_link", "left_hip_yaw_link"),
    ("right_elbow_link", "right_hip_yaw_link"),
    ("left_wrist_pitch_link", "left_hip_yaw_link"),
    ("right_wrist_pitch_link", "right_hip_yaw_link"),
]

# Object augmentation. Upstream ships six variants in
# `examples/parallel_robot_retarget.py:generate_augmentation_configs` -- 0.2 m forward/left/
# right plus +-45 deg each paired with a 0.2 m lateral shift -- and measurement replaced all
# of them. What survives is spin alone, capped at 45 degrees.
#
# Translation was dropped. The interaction mesh is a Laplacian on differential coordinates
# and is invariant to a rigid transform of the whole scene, so the solver answers a
# horizontal offset by moving the robot with it -- the root follows 79-87% whatever the
# magnitude. In the frame the network is actually trained in (`dataset.canonicalize_qpos`,
# centred and yaw-aligned on the robot) 0.2 m of command survives as 2.7 cm and 0.8 m as
# 17 cm, and 17 cm of it is distance rather than bearing. Pushed hard enough to matter --
# 2.57 m, found by closed-loop targeting -- the motion stops being the motion: foot lift 7.5
# -> 32.8 cm, the soles never touch the ground, ankle jitter +33%.
#
# Spin survives because it does not ask the robot to follow, it asks it to STAND SOMEWHERE
# ELSE. Turning the object turns its grasp points, and the robot has to walk round to reach
# them; the object's world position never moves at all. Measured over 8 clips:
#
#     spin +-20    object moves  6.9 cm in the robot's frame, bearing  7.3 deg
#     spin +-35                 11.7                                  13.2
#     spin +-45                 15.7                                  17.3
#     spin +-90                 30.9                                  35.2
#
# with the grasp unchanged to 0.02 cm and sole penetration pinned at -0.50 cm throughout.
# 90 deg is the strongest and is not used: it makes the robot travel 58 cm to get round the
# object, which reads as striding rather than repositioning.
#
# The paired 0.2 m shift upstream attaches to its rotations contributes 3 cm of the 40, so it
# is dropped too -- these are pure spins.
AUG_CONFIGS = {
    "original": ((0.0, 0.0, 0.0), 0.0),
    "spin+20":  ((0.0, 0.0, 0.0), np.radians(20)),
    "spin-20":  ((0.0, 0.0, 0.0), np.radians(-20)),
    "spin+45":  ((0.0, 0.0, 0.0), np.radians(45)),
    "spin-45":  ((0.0, 0.0, 0.0), np.radians(-45)),
}

# SMPL-X's first 22 output joints, in order. Duplicated from
# config_types/data_type.py rather than imported, because importing it needs the package
# on sys.path which only happens inside the worker.
SMPLX_DEMO_JOINTS = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle",
    "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head",
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
]


def load_grab(seq_id, robot_height):
    """GRAB npz -> (human_joints in SMPLX_DEMO_JOINTS order, object poses, scale).

    `load_motion_data` cannot be used: its `smplx` branch only exists under the
    `robot_only` task type, and `object_interaction` unconditionally reads an InterMimic
    `.pt`. Rather than fabricate a .pt, the two arrays it would have returned are built
    here directly.

    SMPL-X's first 22 output joints are exactly `SMPLX_DEMO_JOINTS`, in that order --
    pelvis, L/R hip, spine1, L/R knee, spine2, L/R ankle, spine3, L/R foot, neck,
    L/R collar, head, L/R shoulder, L/R elbow, L/R wrist. Checked name by name against
    config_types/data_type.py, so the slice needs no permutation.

    Height is measured on the decoded skeleton (head joint to lowest foot, median over
    the clip) rather than taken from a dataset field, because GRAB has no height field and
    the retargeter's scale factor is `ROBOT_HEIGHT / human_height`. Median over frames, not
    frame 0: a subject caught mid-crouch at frame 0 would scale the whole clip wrong.
    """
    import torch
    import trimesh
    import smplx
    from scipy.spatial.transform import Rotation as R

    G = os.path.join(ROOT, "data/raw/grab/GRAB")
    sbj, name = seq_id.split("/")
    d = np.load(f"{G}/grab/{sbj}/{name}.npz", allow_pickle=True)
    p = d["body"].item()["params"]
    n = int(d["n_frames"])
    # GRAB is 120 fps; the rest of this pipeline works at 30, and the retargeter solves a
    # QP per frame, so keeping all 120 would cost 4x the time for no extra information.
    step = 4
    T = list(range(0, n, step))
    vt = trimesh.load(os.path.join(G, d["body"].item()["vtemp"]), process=False).vertices
    m = smplx.create(os.path.join(ROOT, "data/raw/smplx_models"), model_type="smplx",
                     gender=str(d["gender"]), use_pca=True, num_pca_comps=int(d["n_comps"]),
                     flat_hand_mean=True, v_template=torch.tensor(vt, dtype=torch.float32),
                     batch_size=len(T))
    kw = {k: torch.tensor(np.asarray(p[k])[T], dtype=torch.float32)
          for k in ("transl", "global_orient", "body_pose",
                    "left_hand_pose", "right_hand_pose")}
    with torch.no_grad():
        J = m(**kw).joints.numpy()[:, :22]

    # Mesh extent, not the head-to-foot joint span: SMPL-X's Head joint sits at the base
    # of the skull and under-reads true stature by 13-14%, which inverts the scale from
    # "shrink the human onto the robot" to "stretch them onto it".
    with torch.no_grad():
        V = m(**kw).vertices.numpy()
    human_height = float(np.median(V[:, :, 2].max(axis=1) - V[:, :, 2].min(axis=1)))

    o = d["object"].item()["params"]
    quat = R.from_rotvec(np.asarray(o["global_orient"])[T]).as_quat(scalar_first=True)
    obj_poses = np.concatenate([quat, np.asarray(o["transl"])[T]], axis=1)  # [qw..qz, x,y,z]
    return J.astype(np.float64), obj_poses, robot_height / human_height


PARAHOME_TO_SMPLX = {
    "Pelvis": "pHipOrigin", "L_Hip": "jLeftHip", "R_Hip": "jRightHip",
    "Spine1": "jL5S1", "L_Knee": "jLeftKnee", "R_Knee": "jRightKnee",
    "Spine2": "jL1T12", "L_Ankle": "jLeftAnkle", "R_Ankle": "jRightAnkle",
    "Spine3": "jT9T8", "L_Foot": "jLeftBallFoot", "R_Foot": "jRightBallFoot",
    "Neck": "jT1C7", "L_Collar": "jLeftT4Shoulder", "R_Collar": "jRightT4Shoulder",
    "Head": "jC1Head", "L_Shoulder": "jLeftShoulder", "R_Shoulder": "jRightShoulder",
    "L_Elbow": "jLeftElbow", "R_Elbow": "jRightElbow",
    "L_Wrist": "jLeftWrist", "R_Wrist": "jRightWrist",
}


def load_parahome_smplx(seq_id, obj, window, robot_height):
    """Same segment, decoded from ParaHome's own SMPL-X fit rather than its Xsens skeleton.

    ParaHome ships both: `seq/<s>/joint_positions.pkl` is a 73-joint Xsens rig, and
    `smplx_seq/<s>/smplx_pose.pkl` is a SMPL-X body_pose/global_orient/transl fit of the
    same capture. Only the second one has a foot joint whose geometry matches this robot:

        offset of the foot joint from the ankle    horizontal   vertical
          robot  foot_contact_tip                    +15.40      -6.25 cm
          ParaHome SMPL-X  L_Foot                    +13.11      -6.18
          ParaHome Xsens   jBallFoot                 +14.87      -6.87
          OMOMO    SMPL-H  L_Toe                     +11.48      -3.28

    On paper the Xsens rig is close too, which is why the tiptoe was not obviously a
    representation problem. What separates them is where the joint sits relative to the
    FLOOR rather than to the ankle: Xsens jBallFoot has a median height of 10.0 cm, so the
    mesh spends most of the clip asking the robot's toe to hover there.
    """
    import pickle
    import torch
    import smplx
    from scipy.spatial.transform import Rotation as R

    base = os.path.join(ROOT, "data/raw/parahome")
    pose = pickle.load(open(f"{base}/smplx_seq/{seq_id}/smplx_pose.pkl", "rb"))
    par = pickle.load(open(f"{base}/smplx_seq/{seq_id}/smplx_params.pkl", "rb"))
    ot = pickle.load(open(f"{base}/seq/{seq_id}/object_transformations.pkl", "rb"))

    a, b = window
    b = min(b, pose["body_pose"].shape[0] - 1, max(ot))
    T = list(range(a, b + 1))
    m = smplx.create(os.path.join(ROOT, "data/raw/smplx_models"), model_type="smplx",
                     gender=str(par["gender"]), use_pca=False, flat_hand_mean=True,
                     num_betas=par["beta"].shape[1], batch_size=len(T))
    with torch.no_grad():
        J = m(betas=par["beta"].float().repeat(len(T), 1),
              body_pose=pose["body_pose"][T].float(),
              global_orient=pose["global_orient"][T].float(),
              transl=pose["transl"][T].float()).joints.numpy()[:, :22]

    key = f"{obj}_base"
    M = np.array([ot[t][key] for t in T])
    quat = R.from_matrix(M[:, :3, :3]).as_quat(scalar_first=True)
    obj_poses = np.concatenate([quat, M[:, :3, 3]], axis=1)

    fi = [SMPLX_DEMO_JOINTS.index(n) for n in ("L_Foot", "R_Foot")]
    # Height from the MESH, not from joints. SMPL-X's `Head` joint is at the base of the
    # skull, so a head-to-foot joint span reads 143 cm for a 162 cm person -- and the
    # retargeter's scale is ROBOT_HEIGHT / human_height, so a 13% underestimate becomes a
    # 13% over-scale. That is the difference between shrinking the human onto a 1.61 m
    # robot (OMOMO's height table gives 0.83-0.98) and stretching them onto it (1.12-1.18),
    # which is what left the robot reaching with a straight leg and a pointed toe.
    with torch.no_grad():
        V = m(betas=par["beta"].float().repeat(len(T), 1),
              body_pose=pose["body_pose"][T].float(),
              global_orient=pose["global_orient"][T].float(),
              transl=pose["transl"][T].float()).vertices.numpy()
    h = V[:, :, 2].max(axis=1) - V[:, :, 2].min(axis=1)
    import foot_policy as _fp
    seg_floor = float(J[:, fi, 2].min())
    stance = {}
    for side, row in (("left", fi[0]), ("right", fi[1])):
        v = np.concatenate([[1e9], np.linalg.norm(np.diff(J[:, row, :2], axis=0),
                                                  axis=1)]) * 100
        stance[side] = _fp.stance_from_human(J[:, row, 2], v, seg_floor,
                                             plant_cm=1.0, speed_cm=1.0)
    return (J.astype(np.float64), obj_poses, robot_height / float(np.median(h)), 0.0,
            stance)


def load_parahome(seq_id, obj, window, robot_height):
    """One ParaHome SEGMENT -> (human joints in SMPLX_DEMO_JOINTS order, object poses, scale).

    Windowed, and that is the whole point. A ParaHome sequence is one continuous recording
    of a long household activity -- median 151 s, 27 annotated actions, shortest 38 s --
    of which the pick-and-place we want is about 5 s. Retargeting whole sequences would
    solve a QP per frame for 151 s to keep 5 s: 25 segments would take ~9 hours instead of
    ~4 minutes, and 75% of the frames would be actions stage 1 explicitly excludes
    (opening cabinets, cutting, switching on the stove).

    Joint order needs no SMPL-X decode -- ParaHome ships `joint_positions.pkl` as
    [T, 73, 3] world positions directly. Rows 0:23 are the 23 named body joints of
    `bone_vectors.pkl`, verified name by name; every one of SMPLX_DEMO_JOINTS' 22 entries
    has a counterpart there, so this is a permutation, not an approximation.
    """
    import pickle
    from scipy.spatial.transform import Rotation as R

    sd = os.path.join(ROOT, "data/raw/parahome/seq", seq_id)
    jp = pickle.load(open(os.path.join(sd, "joint_positions.pkl"), "rb"))
    ot = pickle.load(open(os.path.join(sd, "object_transformations.pkl"), "rb"))

    body = list(PARAHOME_TO_SMPLX.values())  # names, in the order bone_vectors lists them
    order = list(pickle.load(open(os.path.join(sd, "bone_vectors.pkl"), "rb"))["body"])
    idx = [order.index(PARAHOME_TO_SMPLX[k]) for k in SMPLX_DEMO_JOINTS]

    a, b = window
    b = min(b, len(jp) - 1, max(ot))
    T = list(range(a, b + 1))
    human = jp[T][:, idx].copy()                # [n, 22, 3]
    # Planted flags, computed here because this is the only place with access to the whole
    # sequence -- the per-foot floor cannot be measured from a 5 s window (see
    # foot_policy.stance_from_human).
    lf, rf = (idx[SMPLX_DEMO_JOINTS.index(n)] for n in ("L_Foot", "R_Foot"))
    import foot_policy as _fp

    # Stance from the segment's OWN lowest foot, which is also what
    # `preprocess_motion_data` grounds on -- so the two agree by construction.
    #
    # Measured over 115 t3 segments: within a segment the floor is stable (first-half vs
    # second-half estimate differs by a median 0.66 cm) and the lowest foot reaches a
    # median 0.13 cm, i.e. almost every segment does contain a real plant. The earlier
    # detour through a global minimum and then a sliding local estimate was fixing a
    # problem that does not exist at this scale: the sinking visible over a 151 s sequence
    # (up to 10.9 cm) happens BETWEEN segments, not inside one.
    #
    # 1 cm, not 3. At 1 cm, 98.7% of the frames the height test accepts are also slow;
    # by 3 cm that falls to 94.6%, i.e. the threshold has started admitting feet that are
    # still moving. 1 cm also matches `preprocess_omomo.feet_contact_labels(on_floor=0.01)`,
    # the convention already used elsewhere in this repo.
    lf, rf = (idx[SMPLX_DEMO_JOINTS.index(n)] for n in ("L_Foot", "R_Foot"))
    import foot_policy as _fp
    seg_floor = float(np.minimum(jp[T][:, lf, 2], jp[T][:, rf, 2]).min())
    stance = {}
    for side, row in (("left", lf), ("right", rf)):
        v = np.concatenate([[1e9], np.linalg.norm(np.diff(jp[:, row, :2], axis=0),
                                                  axis=1)]) * 100
        stance[side] = _fp.stance_from_human(jp[T][:, row, 2], v[T], seg_floor,
                                             plant_cm=1.0, speed_cm=1.0)
    airborne = float(jp[T][:, [lf, rf], 2].min() - jp[:, [lf, rf], 2].min())

    # No floor correction here, deliberately.
    #
    # The first version of this subtracted (window floor - sequence floor) after
    # `preprocess_motion_data`, on the theory that grounding a 3 s window against itself
    # lifts it relative to the sequence. That reasoning was wrong in sign and unnecessary
    # in substance: preprocess already puts the window's lowest foot at exactly z = 0, and
    # subtracting the residual on top pushed the target BELOW the floor -- 4.2 cm on
    # s105, 11.8 cm on s145. The solver may not sink a foot through the ground, so it
    # reached the only way left to it, by pitching the ankles and standing on the toes.
    # The tiptoe was manufactured by the correction, not by the data.
    #
    # A window that genuinely contains no planted frame is still worth knowing about --
    # grounding it makes the robot stand where the human was mid-stride -- so the residual
    # is measured and returned for the caller to report, not to apply.
    key = f"{obj}_base"
    M = np.array([ot[t][key] for t in T])       # [n, 4, 4]
    quat = R.from_matrix(M[:, :3, :3]).as_quat(scalar_first=True)
    obj_poses = np.concatenate([quat, M[:, :3, 3]], axis=1)   # [qw..qz, x, y, z]

    # Head joint to lower foot, median over the window. ParaHome carries no height field,
    # and the retargeter's scale is ROBOT_HEIGHT / human_height.
    h = human[:, SMPLX_DEMO_JOINTS.index("Head"), 2] - np.minimum(
        human[:, SMPLX_DEMO_JOINTS.index("L_Foot"), 2],
        human[:, SMPLX_DEMO_JOINTS.index("R_Foot"), 2])
    return (human.astype(np.float64), obj_poses, robot_height / float(np.median(h)),
            airborne, stance)


def preprocess_scene(human, obj_poses, demo_joints, toe_names, scale, mat_height=0.1):
    """Ground and scale the human AND the object with one and the same transform.

    `preprocess_motion_data` does not: it maps the human by p -> (p - floor) * s but leaves
    the object's height anchored at its own first frame, `z0 + (z - z0) * s`, and never
    grounds it at all. The two differ by a constant

        z0 * (1 - s) + z_min * s

    which is exactly how far the object drifts away from the hand that is holding it. The
    demo interaction mesh is built in the OBJECT's frame -- `transform_points_world_to_local
    (object_quat_demo, object_trans_demo, human_mapped_joints)` -- so this constant lands
    directly on the grasp, and being constant it never looks like a tracking error; the
    whole clip is simply reaching past the object.

    Measured, median over the clip, as || (wrist_pp - obj_pp) - s * (wrist_raw - obj_raw) ||:

        s5/cubelarge_pass_1          s=0.915   obj z0 100.9 cm    -8.58 cm
        s2/stanfordbunny_inspect_1   s=0.893   obj z0 109.9       -11.52
        s6/hammer_use_2              s=0.979   obj z0  99.7       -1.23
        s1/cylindermedium_inspect_1  s=0.906   obj z0  83.5       -8.79
        ParaHome s105/s113/s145/s190 s~1.0     obj z0  78-114     +0.74 .. -2.06

    The error scales with the object's height above the floor, which is why it stayed
    invisible on OMOMO -- boxes resting on the ground have z0 ~ 18 cm -- and why GRAB, where
    everything sits on a table at 84-110 cm, shows it at 9-12 cm. It is also why fixing the
    scale factor made two GRAB clips visibly worse rather than better: the old head-joint
    scale of ~1.03 happened to sit near the value that makes z0*(1-s) cancel z_min*s, and
    correcting s to 0.89 uncancelled it.

    Applying the same map to both makes wrist-minus-object equal s * itself by construction,
    which is also exactly the scale the demo object's own sample points are given
    (`load_object_data` returns `points * smpl_scale` as the demo set). The whole demo scene
    is then one uniformly shrunk copy of the capture, with nothing left over.

    Only `human` and `obj_poses` are returned; upstream's third value, the first-moving-frame
    index, is unused by this driver.
    """
    toe_idx = [demo_joints.index(n) for n in toe_names[:2]]
    z_min = human[:, toe_idx, 2].min()
    if z_min >= mat_height:
        z_min -= mat_height        # standing on a mat, as upstream: keep the mat, drop the rest

    human = human.copy()
    human[:, :, 2] -= z_min
    human *= scale

    obj_poses = obj_poses.copy()
    obj_poses[:, -1] -= z_min
    obj_poses[:, -3:] *= scale     # rotation untouched: a scaling about the floor is a
                                   # similarity, so the object's orientation is invariant
    return human, obj_poses


def retarget_one(job):
    """One clip, in its own process -- the retargeter holds MuJoCo and CVXPY state."""
    (seq, obj, out_path, waist_cost, root_floor, corpus, pen_tol, lift, blend,
     nominal, window, foot_policy, aug, stick_ramp, ankle_smooth, self_collision,
     torso_lean, posture, hand_weight, ceil_margin, lift_skip_above, text) = job
    airborne = 0.0
    human_stance = None
    import robot_limits
    from types import SimpleNamespace
    from pathlib import Path

    from config_types.data_type import MotionDataConfig
    from config_types.retargeter import (FootLockConfig, RetargeterConfig,
                                             SelfCollisionConfig)
    from examples.robot_retarget import (build_retargeter_kwargs_from_config,
                                         convert_object_poses_to_mujoco_order,
                                         create_task_constants, load_motion_data,
                                         setup_object_data)
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from utils import (augment_object_poses, extract_foot_sticking_sequence_velocity,
                       extract_object_first_moving_frame, preprocess_motion_data)

    cwd = os.getcwd()
    pin_state = None
    os.chdir(PKG)
    try:
        robot_cfg = robot_limits.gentle_robot_config(
            waist_cost=waist_cost, root_floor=root_floor, object_name=obj, posture=posture)
        fmt = {"omomo": "smplh", "parahome": "parahome"}.get(corpus, "smplx")
        motion_cfg = MotionDataConfig(data_format=fmt, robot_type="hu_d04")
        task_cfg = SimpleNamespace(object_name=obj, object_dir=None,
                                   object_sample_count=300, ground_range=1.0, ground_size=10)
        constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")

        if corpus == "grab":
            human, obj_poses, scale = load_grab(seq, constants.ROBOT_HEIGHT)
        elif corpus == "parahome":
            loader = load_parahome_smplx if os.path.exists(
                os.path.join(ROOT, "data/raw/parahome/smplx_seq", seq,
                             "smplx_pose.pkl")) else load_parahome
            human, obj_poses, scale, airborne, human_stance = loader(
                seq, obj, window, constants.ROBOT_HEIGHT)
        else:
            human, obj_poses, scale = load_motion_data(
                "object_interaction", "smplh", Path(os.path.join(ROOT, "data/omomo_source")),
                seq, constants, motion_cfg)
        opts, opts_demo, obj_urdf = setup_object_data(
            "object_interaction", constants, None, scale, task_cfg, augmentation=False)

        # The one-sided floor bound the shipped pipeline runs with; without it soles sink
        # 4 cm through the ground (scripts/batch_retarget.py's FOOT_FLOOR).
        # penetration_tolerance is carried over from batch_retarget.py's --pen-tol, whose
        # note records why: "sitting motions start with the feet a few cm into the ground
        # plane and the solver cannot lift them in one step while foot sticking pins their
        # XY -- whitechair went from infeasible at frame 4 to a complete solve at 0.05".
        # Not applied blanket -- at 0.05 the foot mesh also reaches -3 cm into the floor.
        # A small tolerance, not the 2 cm default. `right_elbow / right_hip_yaw` sits at a
        # median 0.15 cm apart because carrying a box genuinely puts the elbow against the
        # hip; asking for 2 cm there would rewrite the motion rather than fix a defect. The
        # goal is only to forbid passing THROUGH.
        scfg = SelfCollisionConfig(enable=bool(self_collision),
                                   pairs=SELF_COLLISION_PAIRS,
                                   tolerance=float(self_collision or 0.0))
        rcfg = RetargeterConfig(foot_lock=FootLockConfig(enable=True, z_floor=0.0),
                                penetration_tolerance=pen_tol, self_collision=scfg)
        rt = InteractionMeshRetargeter(
            **build_retargeter_kwargs_from_config(rcfg, constants, obj_urdf,
                                                  "object_interaction"))
        # Fade the foot-sticking box in and out instead of switching it. The flag is boolean
        # and the box is +-1 mm, so every flip is a hard constraint appearing or vanishing
        # between two frames -- measured, the five biggest whole-body jumps in
        # sub16_trashcan_000 land exactly on its five flips.
        rt.foot_sticking_ramp = stick_ramp
        # An absolute target for the palms, in the object's own frame. Off by default, and
        # tested against the palm-teleport defect below without success -- it is kept for the
        # thin-object case it was written for, not as a fix for that.
        #
        # The defect: with the object lifted, a hand can sit on the wrong face for a dozen
        # frames and then cross 16.7 cm in one step. It looked like the Laplacian's branch
        # ambiguity, so an absolute palm target should have broken the tie. Measured on the
        # three clips that show it, at w = 0 / 5 / 20 / 60:
        #
        #     sub16_plasticbox_008   11.4  8.4  9.3  9.2 cm     frames over 6 cm: 1 2 2 2
        #     sub7_smallbox_049      16.7 15.8 14.7 13.9        1 1 1 1
        #     sub7_smallbox_017       7.1  8.5  7.9  7.4        1 1 1 1
        #
        # i.e. no weight removes it, and on one clip more weight makes it more frequent. The
        # reason is that this target is the human's palm in the ORIGINAL object's frame,
        # which is the same information the Laplacian already has -- see the note on `lift`
        # further down for what actually drives it.
        rt.w_hand_position = hand_weight
        # One QP row shared by the free joint and the three waist joints, so neither the
        # pelvis nor the spine can pay for the other's ceiling. See TORSO_LEAN_MAX.
        rt.torso_lean_max = torso_lean or None
        if ankle_smooth:
            # Per-joint smoothness, heavier on ankle roll. The shipped weight is a scalar
            # 0.2 on every DoF, and `solve_single_iteration` already accepts a vector.
            #
            # Ankle roll needs more than the rest for the reason `_manual_cost` in
            # config_types/robot.py records: it is a null-space direction of the interaction
            # mesh -- locking it across its whole range moves the objective under 5% -- so
            # nothing asks it to be anything, and it rings. Measured on frames 86-92 of
            # sub16_trashcan_000 it swings -7.7 -> +0.6 -> +5.3 -> -0.2 deg, 5-8 deg between
            # adjacent frames, and those frames are the ones that read as a jump.
            #
            # The existing MANUAL_COST of 0.1 cannot fix this: it penalises the ANGLE, so it
            # pulls the joint toward zero without caring how fast it gets there. Chatter is a
            # statement about consecutive frames, which is what the smoothness term is.
            w = np.full(rt.nq_a, 0.2)
            for i in (12, 18):          # left / right ankle roll
                w[i] = ankle_smooth
            rt.smooth_weight = w

        if foot_policy and fmt in ("smplx", "parahome"):
            # Take the feet out of the shape match entirely.
            #
            # SMPL-X's L_Foot/R_Foot are joint CENTRES -- ParaHome's sits a median 3.3 cm
            # off the floor with the foot planted -- while every `foot_contact_*` frame on
            # this robot is a point ON the sole. The mesh therefore spends the whole clip
            # asking the sole to hover at the height of a joint inside the foot, which is
            # exactly the pull that made the flat-foot pin infeasible: 96-588 frames per
            # GRAB clip fell back to no pin at all.
            #
            # Once the policy says what the foot must do, the mesh has nothing left to
            # contribute there and only fights it. Dropping the two rows costs nothing --
            # the ankle is still matched, so the leg's pose is still driven by the human --
            # and it is the same decision as the module docstring in foot_policy.py, just
            # applied on the other side of the objective. SMPL-H (OMOMO) keeps its rows:
            # its L_Toe IS a toe surface point and measured 93% flat already.
            for k in ("L_Foot", "R_Foot"):
                rt.laplacian_match_links.pop(k, None)
            rt.smplh_mapped_joint_indices = [
                rt.demo_joints.index(n) for n in rt.laplacian_match_links]
        if corpus in ("grab", "parahome"):
            # Piloting the consistent transform here first. OMOMO keeps the upstream call:
            # its objects rest on the ground so the drift is under 3 cm, and its solves are
            # the baseline every other result in this repo is compared against.
            human, obj_poses = preprocess_scene(
                human, obj_poses, rt.demo_joints, motion_cfg.toe_names, scale)
        else:
            human, obj_poses, _ = preprocess_motion_data(
                human, rt, motion_cfg.toe_names, scale=scale, object_poses=obj_poses)
        foot = extract_foot_sticking_sequence_velocity(human, rt.demo_joints,
                                                       motion_cfg.toe_names)
        foot[0][motion_cfg.toe_names[0]] = False
        foot[0][motion_cfg.toe_names[1]] = False

        from examples.robot_retarget import _compute_q_init_base
        mj = convert_object_poses_to_mujoco_order(obj_poses)

        # Foot policy: solve once to get a reference for the robot's OWN foot heights,
        # then re-solve with the sole pinned flat while planted and lifted while swinging.
        # The reference pass is needed because "is this foot on the ground" is a question
        # about the robot's geometry, and the human's foot joint cannot answer it -- see
        # scripts/foot_policy.py.
        if foot_policy:
            import foot_policy as fp
            ref = os.path.join(os.path.dirname(out_path), ".ref_" + os.path.basename(out_path))
            rt.retarget_motion(
                human_joint_motions=human, object_poses=mj, object_poses_augmented=mj,
                object_points_local_demo=opts_demo, object_points_local=opts,
                foot_sticking_sequences=foot,
                q_a_init=_compute_q_init_base("object_interaction", fmt, human, obj_poses,
                                              constants, rt),
                q_nominal_list=None, original=True, dest_res_path=ref)
            if human_stance is not None:
                stance = human_stance          # height AND speed; see load_parahome
            else:
                # Keys are literally "L_Toe"/"R_Toe" regardless of the format's toe_names.
                stance = {"left": np.array([bool(f["L_Toe"]) for f in foot]),
                          "right": np.array([bool(f["R_Toe"]) for f in foot])}
            wins, clr = fp.build(rt.robot_model, np.load(ref)["qpos"], stance=stance,
                                 plant_cm=foot_policy[0], clearance_cm=foot_policy[1])
            os.remove(ref)
            # window_tolerance 5 mm, not 15. At 15 the solver simply parked against the
            # upper side of the band -- measured, the sole sat at exactly 1.50 cm on every
            # pinned frame, which is the tolerance, not a solution. The band is slack for
            # the mesh to hide in, so it should be no wider than the accuracy wanted.
            rt._init_foot_lock(FootLockConfig(
                enable=True, z_floor=0.0, tolerance=5e-3, window_tolerance=5e-3,
                windows=wins, clearance=clr))
            from augment_grasp_height import pin_with_fallback
            pin_state = pin_with_fallback(rt)

        aug_mj, q_nom, is_original = mj, None, True
        if lift > 0 or aug:
            # The lift is what actually removes the NEED to bend -- measured on
            # sub3_largebox_017, raising the box 30 cm took the torso's world tilt from
            # 56.7 to 42.1 deg, where the waist cost on its own moved it 2.7 deg by
            # relocating the bend from waist to hip. Reusing augment_grasp_height's
            # implementation rather than restating it: the foot ceiling in particular is
            # not optional and its derivation is subtle.
            from augment_grasp_height import (warp_object_z, foot_ceiling,
                                              pin_with_fallback)
            q_nom = np.load(nominal)["qpos"]
            if len(q_nom) != len(obj_poses):
                raise ValueError(f"nominal {len(q_nom)} frames vs motion {len(obj_poses)}")
            # The foot ceiling belongs to the VERTICAL augmentation only.
            #
            # It caps each contact point's world z per frame at what the nominal solve did,
            # because raising the object asks the whole robot to rise and nothing else forbids
            # that -- a 30 cm lift put the pelvis at 114.7 cm without it. A HORIZONTAL offset
            # creates no such pressure; what it does need is for the robot to step across, and
            # a step means lifting a foot higher than the nominal did at that frame. The cap
            # forbids exactly that, and with the floor bound underneath and foot sticking
            # holding xy there is nowhere left to go.
            #
            # Measured on sub8_suitcase_019 with the 0.2 m forward augmentation: infeasible
            # with the ceiling, infeasible with pen_tol raised to 0.05, and a clean solve with
            # the ceiling dropped. 6 of 18 augmented solves failed this way. So the claim in
            # `FootLockConfig.ceiling` that it "can never be the reason a frame goes
            # infeasible" holds only for the case it was written for.
            if lift > 0:
                # The 1 cm margin is not always enough. Upstream's claim that this bound is
                # "satisfied by the nominal pose by construction, so it can never be why a
                # frame goes infeasible" holds only while the solve stays near the nominal,
                # and under a lift it does not: the mesh wants the whole robot higher, and on
                # a WALKING clip that pressure lands on the swing foot at the same frames the
                # step already needs it high. Measured, sub15_suitcase_054 and
                # sub7_smallbox_046 are infeasible at lift 0.20 with every pose limit,
                # self-collision and the sticking ramp switched off, and feasible the moment
                # the lift is dropped -- this bound is the only thing the lift installs.
                rt._init_foot_lock(FootLockConfig(
                    enable=True, z_floor=0.0, tolerance=5e-3,
                    ceiling=foot_ceiling(rt.robot_model, q_nom, ceil_margin)))
            pin_with_fallback(rt)
            warped = obj_poses
            if aug:
                # Upstream's own object augmentation, `utils.augment_object_poses`, driven by
                # the same six configs `examples/parallel_robot_retarget.py` ships: original
                # plus 0.2 m forward / left / right, plus +-45 deg paired with a 0.2 m lateral
                # shift. The translation is given in the HUMAN's initial frame, so "forward"
                # means forward for the subject rather than for the world.
                #
                # The shape of it is the part worth understanding. The offset is applied in
                # full only up to `object_moving_frame_idx` and then decays with tau = 50
                # frames, so it moves where the object STARTS and has faded by the time the
                # hand arrives -- the grasp is left intact. A constant offset does not work,
                # and not for a subtle reason: the objective is a function of the robot's pose
                # RELATIVE to the object, so given the whole clip to do it in the root simply
                # translates too. Measured on a constant 0.47-0.49 m push, the root followed
                # 79-84% of the way and the net camera-to-object distance changed by 4 cm.
                # Decaying it denies the solver that time.
                translation, rotation, tau = (aug if len(aug) == 3 else (*aug, 50))
                warped = augment_object_poses(
                    warped, extract_object_first_moving_frame(warped), human[0, 0, :],
                    np.asarray(translation, dtype=float), float(rotation),
                    translation_tau=tau, rotation_tau=max(tau // 2, 1))
            if lift > 0:
                # Keep this small. The warp moves the object on the ROBOT's side only --
                # `object_poses` (unwarped) builds the demo mesh and `object_poses_augmented`
                # (warped) is the scene the robot is solved against -- so the target
                # differential coordinates describe a hand on an object `lift` lower than the
                # one the robot is holding. Reconciling that has no unique answer, and the
                # ambiguity grows with the gap: a hand parks on the wrong face for a dozen
                # frames and then crosses several cm in a single step. Worst single-frame
                # palm displacement in the object frame, and frames over 6 cm, on six clips:
                #
                #     upstream nominal (no lift)   2.5-4.8 cm, 0 frames on 5 of 6
                #     lift 0.20                    1.8-3.3 on 5 of 6, one clip 11.4
                #     lift 0.30                    3 of 6 clips jump, worst 9.2
                #     lift 0.40                    3 of 6 clips jump, worst 16.7
                #
                # 0.20 is the setting that buys posture without buying this.
                warped, z_rest, off = warp_object_z(warped, lift, blend,
                                                    skip_above=lift_skip_above)
                if off.max() == 0.0:
                    print(f"  {seq}: 物体静止在 {z_rest*100:.0f} cm，已在桌面高度，跳过抬升")
            aug_mj = convert_object_poses_to_mujoco_order(warped)
            is_original = False   # augmentation pass: nominal tracking decays, as upstream

        q_init = (q_nom[0] if q_nom is not None else
                  _compute_q_init_base("object_interaction", fmt, human, obj_poses,
                                       constants, rt))
        rt.retarget_motion(
            human_joint_motions=human, object_poses=mj, object_poses_augmented=aug_mj,
            object_points_local_demo=opts_demo, object_points_local=opts,
            foot_sticking_sequences=foot, q_a_init=q_init, q_nominal_list=q_nom,
            original=is_original, dest_res_path=out_path)
        # The caption, written here because `retarget_motion` owns the file and does not
        # know about it. Without this the corpus is unconditional and nothing says so --
        # `coarsenet/dataset.py` probes for `text_emb` and silently zeroes what is absent,
        # so a text-conditioned run would degrade rather than fail. See scripts/add_text.py
        # for where the strings come from and why they are normalised.
        if text:
            try:
                import numpy as _np
                _d = dict(_np.load(out_path, allow_pickle=True))
                _d["text"] = _np.array(text[0])
                _d["text_raw"] = _np.array(text[1] or "")
                _np.savez(out_path, **_d)
            except Exception as _e:
                return seq, obj, f"text write failed: {type(_e).__name__}: {_e}"
        dropped = len(pin_state["skip"]) if foot_policy and pin_state else 0
        return seq, obj, (f"pin dropped on {dropped} frames" if dropped else None)
    except Exception as e:
        return seq, obj, f"{type(e).__name__}: {e}"
    finally:
        os.chdir(cwd)


def measure(npz, obj):
    """The quantities the limits are supposed to move, plus the ones they could break."""
    import mujoco

    q = np.load(npz)["qpos"]
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    d = mujoco.MjData(m)
    wp = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")]
    kn = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_knee_joint")]
          for s in ("left", "right")]
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}")
            for s in ("left", "right") for p in ("heel", "center", "tip")]
    sole = []
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        sole.append(min(d.xpos[i][2] for i in feet))
    wdeg = np.degrees(q[:, wp])
    return {
        "waist_mean_deg": float(wdeg.mean()),
        "waist_max_deg": float(wdeg.max()),
        "waist_over20_pct": float(100 * (wdeg > 20).mean()),
        "pelvis_min_cm": float(q[:, 2].min()) * 100,
        "knee_max_deg": float(max(np.degrees(q[:, k]).max() for k in kn)),
        "sole_min_cm": float(np.min(sole)) * 100,
        "frames": int(len(q)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("-n", type=int, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--waist-cost", type=float, default=None)
    ap.add_argument("--root-floor", type=float, default=None)
    ap.add_argument("--corpus", default=None, choices=("omomo", "grab", "parahome"))
    ap.add_argument("--pen-tol", type=float, default=0.001,
                    help="non-penetration tolerance. The shipped 1 mm default is right for "
                         "carrying; sitting motions need ~0.05 (see batch_retarget.py).")
    ap.add_argument("--lift", type=float, default=0.0,
                    help="m. Raise the object off its resting height, so the grasp happens "
                         "higher and the robot does not have to reach the floor. This is "
                         "the lever that actually works -- see the module docstring.")
    ap.add_argument("--blend", type=float, default=0.45,
                    help="m. How far above its rest height the object must rise before the "
                         "lift fades out. Must exceed --lift or the warp folds over.")
    ap.add_argument("--foot-policy", action="store_true",
                    help="pin the sole flat while planted and lift it while swinging, "
                         "instead of chasing the human's foot joints. Costs a second solve "
                         "per clip for the reference pass.")
    ap.add_argument("--plant-cm", type=float, default=3.0,
                    help="sole below this AND slow counts as planted")
    ap.add_argument("--clearance-cm", type=float, default=4.0,
                    help="how far a swinging foot must clear the floor")
    ap.add_argument("--no-limits", action="store_true",
                    help="solve with the shipped hu_d04 bounds only -- no waist cost, no "
                         "pelvis floor. This is the 'before' a constrained run is compared "
                         "against. OMOMO already has one (data/hu_d04_retargeted/*_original), "
                         "GRAB does not, because GRAB had never been retargeted at all.")
    ap.add_argument("--suffix", default="",
                    help="appended to each output filename, so a no-limits run sits beside "
                         "the constrained one instead of overwriting it")
    ap.add_argument("--aug", default=None, choices=sorted(AUG_CONFIGS),
                    help="object augmentation: SPIN the object's starting yaw, in the human's "
                         "own frame, decaying to nothing by the time the hand gets there. "
                         "Capped at +-45 deg; translation variants were measured and dropped "
                         "(see AUG_CONFIGS). Needs a nominal solve, so OMOMO only for now.")
    ap.add_argument("--self-collision", type=float, default=0.0,
                    help="m of clearance to hold between the four body pairs measured to "
                         "intersect (see SELF_COLLISION_PAIRS). 0 disables. Small values "
                         "forbid passing through; large ones rewrite the motion.")
    ap.add_argument("--ankle-smooth", type=float, default=0.0,
                    help="smoothness weight on the two ankle-roll DoFs; the rest stay at the "
                         "shipped 0.2. 0 disables the override.")
    ap.add_argument("--stick-ramp", type=int, default=3,
                    help="frames over which the foot-sticking xy box relaxes around a "
                         "planted-flag flip. 0 keeps the shipped hard switch, which puts the "
                         "clip's five largest whole-body jumps on its five flips; 3 halves "
                         "them for 11%% more sole slide, and past 3 only the slide grows.")
    ap.add_argument("--torso-lean", type=float, default=None,
                    help="deg. Ceiling on the torso's world tilt from vertical, as one QP "
                         "row over the free joint AND the waist joints together. 0 disables. "
                         "60 sits in the gap of a bimodal distribution -- five clips in six "
                         "never reach it. A box bound on either channel alone was measured "
                         "twice to relocate the lean rather than reduce it; see "
                         "scripts/robot_limits.py.")
    ap.add_argument("--posture", action=argparse.BooleanOptionalAction, default=True,
                    help="cap knee at 130 deg and hip yaw/roll at 45/35, the three joints "
                         "measured to park on their URDF limits. Companion to --torso-lean: "
                         "that one stops the folding, this one stops the folding being paid "
                         "for out of a joint that has no range left.")
    ap.add_argument("--hand-weight", type=float, default=0.0,
                    help="weight on an absolute palm target taken from the human's own palm "
                         "in the object's frame. 0 (the shipped default) leaves the hands to "
                         "the Laplacian, which places them by shape only and can park one on "
                         "the wrong face until a constraint releases.")
    ap.add_argument("--foot-ceiling-margin", type=float, default=0.02,
                    help="m of headroom above the nominal solve's own per-frame foot height, "
                         "for the ceiling --lift installs. The ceiling only exists to stop "
                         "the robot floating -- without it a 0.30 m lift put the pelvis at "
                         "114.7 cm and the feet 30 cm up -- so slack costs nothing it was "
                         "protecting. 1 cm was the original value and is too tight for "
                         "WALKING clips: 2 of 25 in t4 went infeasible at it and both solve "
                         "at every margin from 2 cm up.\n\n"
                         "DO NOT RAISE IT to buy feasibility. This margin is not headroom, "
                         "it is the float: see `foot_ceiling`. 153 of 12,180 grid solves go "
                         "infeasible at 2 cm and the right answer is to drop those 153, not "
                         "to give the other 12,027 more room to hover in.")
    ap.add_argument("--lift-skip-above", type=float, default=0.50,
                    help="m. Skip --lift entirely when the object already rests at or above "
                         "this. The lift is a RELATIVE offset on each object's own resting "
                         "height, so without this an object already on a table gets raised "
                         "off it. Measured: OMOMO objects rest at 6.5-34.3 cm and want the "
                         "lift, GRAB/ParaHome at 69-117 cm and do not. 0 disables the gate.")
    ap.add_argument("--nominal-dir", default=None,
                    help="directory of un-augmented solves to use as the nominal, instead "
                         "of upstream's data/hu_d04_retargeted/*_original.npz. This is what "
                         "lets --aug run on GRAB and ParaHome, which have no upstream "
                         "nominal: solve the task once with no --lift/--aug, then point "
                         "this at the output.")
    ap.add_argument("--nominal-suffix", default="",
                    help="suffix the files in --nominal-dir carry, e.g. _base")
    ap.add_argument("--measure-only", action="store_true")
    args = ap.parse_args()

    import robot_limits
    if args.no_limits:
        wc, rf, tl, po = 0.0, None, 0.0, False
    else:
        wc = robot_limits.WAIST_COST if args.waist_cost is None else args.waist_cost
        rf = robot_limits.ROOT_FLOOR if args.root_floor is None else args.root_floor
        tl = (robot_limits.TORSO_LEAN_MAX if args.torso_lean is None
              else np.radians(args.torso_lean))
        po = args.posture

    man = json.load(open(os.path.join(SUBSETS, args.task, "manifest.json")))
    srcs = {c: v for c, v in man["sources"].items() if v}
    corpus = args.corpus or ("omomo" if "omomo" in srcs else
                             "grab" if "grab" in srcs else None)
    if corpus not in srcs:
        raise SystemExit(
            f"{args.task} has no {corpus} segments; its sources are {sorted(srcs)}. "
            "ParaHome needs its own loader (its pkl layout is neither InterMimic nor "
            "SMPL-X params) -- not built yet.")

    rng = np.random.default_rng(args.seed)
    recs = srcs[corpus]
    # A permutation truncated to n, not rng.choice(size=n): choice draws a fresh subset for
    # every n, so -n 3 is not a subset of -n 25 and an augmented pass would land on
    # different clips than the base pass it is supposed to augment.
    order = rng.permutation(len(recs))
    picks = [recs[int(i)] for i in order[:min(args.n, len(recs))]]

    out_dir = os.path.join(OUT_ROOT, args.task)
    os.makedirs(out_dir, exist_ok=True)
    def stem_of(r):
        # ParaHome ids repeat -- one sequence contributes many segments -- so the window
        # goes in the filename or they overwrite each other.
        s = r["id"].replace("/", "__")
        if corpus == "parahome":
            s += "_%d_%d" % tuple(r["window"])
        return s

    def dest(r):
        return os.path.join(out_dir, stem_of(r) + args.suffix + ".npz")

    def nominal_of(r):
        """The un-augmented solve an augmented one is tracked against.

        Upstream ships one per OMOMO sequence. For GRAB and ParaHome there is none, and
        the fix is not to ship one -- it is that a clip's own un-augmented solve IS its
        nominal. `--nominal-dir` points at a directory of those (this driver's own output
        from a pass with no --lift and no --aug), which is what lets rotation cover the
        other two corpora at all: 2060 of the 2872 segments are GRAB or ParaHome.
        """
        if args.nominal_dir:
            # Absolute: `retarget_one` chdir's into PKG before it opens this, so a relative
            # path passes the exists() check here in the parent and then fails in the worker.
            p = os.path.abspath(
                os.path.join(args.nominal_dir, f"{stem_of(r)}{args.nominal_suffix}.npz"))
            if not os.path.exists(p):
                # Loud, because the fallback below is an upstream path that does not exist
                # for GRAB/ParaHome at all -- silently taking it turns a missing base solve
                # into a FileNotFoundError from inside a worker, twenty minutes later.
                raise SystemExit(f"nominal missing: {p}\n"
                                 f"run this task once with no --lift/--aug and the same "
                                 f"--seed/-n first.")
            return p
        return os.path.join(ROOT,
                            f"data/hu_d04_retargeted/{r['obj']}/{r['id']}_original.npz")

    if args.lift > 0 and corpus != "omomo":
        # Height augmentation is OMOMO's alone, and not for a code reason: GRAB and
        # ParaHome objects rest at 69-117 cm, on a table, and --lift-skip-above declines
        # them one by one anyway. Saying so here beats solving 2060 clips to no effect.
        raise SystemExit("--lift needs the object to be on the floor and needs a nominal "
                         "solve for the foot ceiling; only OMOMO has both. Use --aug alone "
                         "for GRAB/ParaHome, with --nominal-dir pointing at their "
                         "un-augmented solves.")
    if args.aug and not args.nominal_dir and corpus != "omomo":
        raise SystemExit("--aug needs a nominal to track against. Solve this task once with "
                         "no --lift/--aug, then re-run with --nominal-dir <that output dir>.")

    from add_text import build_index as _bi
    TEXT = {k: (v[0], v[1]) for k, v in _bi().items()}

    jobs = [(r["id"], r["obj"], dest(r), wc, rf, corpus, args.pen_tol,
             args.lift, args.blend, nominal_of(r), r.get("window"),
             (args.plant_cm, args.clearance_cm) if args.foot_policy else None,
             AUG_CONFIGS[args.aug] if args.aug and args.aug != "original" else None,
             args.stick_ramp, args.ankle_smooth, args.self_collision,
             tl, po, args.hand_weight, args.foot_ceiling_margin,
             args.lift_skip_above or None, TEXT.get(stem_of(r)))
            for r in picks if not args.measure_only and not os.path.exists(dest(r))]

    print(f"{args.task}: {len(picks)} 段抽样, {len(jobs)} 待解 "
          f"(waist_cost={wc}, root_floor={rf}, 椅类免除 root_floor)")
    if jobs:
        t0 = time.time()
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for seq, obj, err in ex.map(retarget_one, jobs):
                done += 1
                tag = ("ok" if err is None else
                       err if err.startswith("pin dropped") else "FAIL " + err[:70])
                print(f"  [{done}/{len(jobs)}] {seq:26s} {obj:14s} {tag}", flush=True)
        print(f"  解算 {time.time() - t0:.0f}s")

    print("\n测量:")
    rows = []
    for r in picks:
        p = dest(r)
        if not os.path.exists(p):
            continue
        row = {"id": r["id"], "obj": r["obj"], "new": measure(p, r["obj"])}
        # Only OMOMO has an unconstrained counterpart to compare against; GRAB is being
        # retargeted here for the first time, so there is no "before".
        # The "before": OMOMO's shipped unconstrained solve, or -- for GRAB, which had
        # none until this script made one -- a sibling produced by --no-limits.
        base = os.path.join(ROOT, f"data/hu_d04_retargeted/{r['obj']}/{r['id']}_original.npz")
        nolim = os.path.join(out_dir, r["id"].replace("/", "__") + "_nolimits.npz")
        if not args.suffix and os.path.exists(nolim):
            row["old"] = measure(nolim, r["obj"])
        elif corpus == "omomo" and os.path.exists(base):
            row["old"] = measure(base, r["obj"])
        rows.append(row)

    def agg(key, which):
        v = [x[which][key] for x in rows if which in x]
        return float(np.median(v)) if v else float("nan")

    print(f"\n{'指标':22s}{'约束前':>10s}{'约束后':>10s}")
    for k, lab in (("waist_mean_deg", "腰角均值 deg"), ("waist_max_deg", "腰角最大 deg"),
                   ("waist_over20_pct", "腰角>20度 %"), ("pelvis_min_cm", "骨盆最低 cm"),
                   ("knee_max_deg", "膝最大 deg"), ("sole_min_cm", "脚底穿透 cm")):
        print(f"{lab:22s}{agg(k, 'old'):10.2f}{agg(k, 'new'):10.2f}")
    json.dump(rows, open(os.path.join(out_dir, "measured.json"), "w"), indent=2)
    print(f"\n-> {out_dir}  ({len(rows)} 条)")


if __name__ == "__main__":
    main()
