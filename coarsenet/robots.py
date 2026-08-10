"""Per-robot definitions, so the port is not hard-wired to the G1.

Everything downstream derives its dimensions from the lists here --- `repr.py` computes
its slices from `len(JOINT_NAMES)` and `len(BODY_NAMES)`, so swapping robots changes
`REPR_DIM` and the qpos layout automatically. Select with `R2SR_ROBOT=<name>`; the
default is `hu_d04`, the robot this project targets. `R2SR_ROBOT=g1` restores the
original port.

Two things bit during the HU_D04 port and are worth stating up front:

* `JOINT_NAMES` is in **MuJoCo qpos order**, which is the order retargeting data comes
  in. For the G1 that happens to equal the URDF order, so `fk.py` could slice qpos
  straight into pytorch_kinematics. It is *not* true for HU_D04 -- MuJoCo puts head
  yaw/pitch right after the waist, the URDF puts them last -- so `fk.py` permutes.
* `BODY_NAMES` is the root plus the child link of every DoF. The child is not always the
  name you would guess: the G1's `waist_pitch_joint` drives `torso_link`.
"""

import os

G1 = {
    "model_dir": "g1",
    "urdf": "g1_29dof.urdf",
    "mjcf": "g1_29dof.xml",
    "mjcf_with_object": "g1_29dof_w_{object}.xml",
    "root_body": "pelvis",
    "joint_names": [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    "body_names": [
        "pelvis",
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
        "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
        "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "torso_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
        "right_wrist_yaw_link",
    ],
    "hand_names": ["left_rubber_hand_link", "right_rubber_hand_link"],
    # Surface points for the contact test come off the hand meshes themselves.
    "hand_points": {"kind": "mesh", "files": ["left_rubber_hand.obj", "right_rubber_hand.obj"]},
    # Every G1 limit fits inside (-180, 180], which is why the original port could decode
    # joint angles with a bare `atan2` and never notice. See HU_D04's entry.
    "joint_range_deg": None,
}

HU_D04 = {
    "model_dir": "hu_d04",
    "urdf": "hu_d04_31dof.urdf",
    "mjcf": "hu_d04_31dof.xml",
    "mjcf_with_object": "hu_d04_31dof_w_{object}.xml",
    "root_body": "base_link",
    # MuJoCo qpos order. Head yaw/pitch sit between the waist and the arms here; the
    # URDF lists them last, which is why fk.py needs a permutation for this robot.
    "joint_names": [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "head_yaw_joint", "head_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    # Root plus each DoF's child link, in the same order. Unlike the G1 every child is
    # the name you would guess, head included.
    "body_names": [
        "base_link",
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
        "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
        "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "waist_pitch_link",
        "head_yaw_link", "head_pitch_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_yaw_link", "left_wrist_pitch_link",
        "left_wrist_roll_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_yaw_link", "right_wrist_pitch_link",
        "right_wrist_roll_link",
    ],
    "hand_names": ["left_hand_contact", "right_hand_contact"],
    # No mesh to sample: the hand geometry this package ships belongs to a different
    # revision of the hand (finger roots float 4 cm off the palm, the palm plate sits
    # 82 deg off the forearm), so scripts/make_hu_d04_models.py draws nothing there.
    # The contact test falls back to a sphere of points around the hand frame.
    #
    # The radius is CALIBRATED, not measured. `preprocess_omomo.py` asks whether the
    # hand *surface* came within 2 cm of the object, so the answer scales with how far
    # the hand reaches past its own frame. Retargeting puts this robot's hand frame
    # essentially where the G1's sits (14.7 vs 14.1 cm from the box on
    # sub10_largebox_000, 5.9 vs 6.8 on _002), so the G1's own reach is the natural
    # yardstick: its rubber-hand sample points sit a median 10.7 cm from their link
    # origin. A first attempt at 4 cm -- the palm bounding box -- rejected every
    # sequence as uncontacted, because the criterion was measuring a hand less than
    # half the size of the one the data was generated with.
    #
    # A sphere is also deliberately orientation-free: this robot's hand frame is rotated
    # relative to the G1's, so borrowing the G1's point cloud outright would point the
    # fingers the wrong way. Replace all of this with {"kind": "mesh"} once the matching
    # hand meshes arrive.
    "hand_points": {"kind": "sphere", "radius": 0.10},
    # Joint limits in degrees, same order as `joint_names`. Here so that `repr.decode`
    # can put a decoded angle back into its own legal interval: `atan2` returns
    # (-180, 180], but four of this robot's shoulder limits reach past that boundary --
    #
    #     left_shoulder_roll  [  -4.98,  185.01]      right_shoulder_roll [-185.01,   4.98]
    #     left_shoulder_yaw   [-194.98,   90.01]      right_shoulder_yaw  [ -90.01, 194.98]
    #
    # -- and the retargeted data really does go there (max 180.7 deg), so a true 185 deg
    # comes back as -175 and lands 180 deg outside its own lower bound.
    #
    # Kept as literal data rather than read from the MJCF because `manip/coarsenet` is a
    # symlink locally and a real directory on the server (rsync -L), so any relative walk
    # to `holosoma/.../models/` is correct on exactly one of the two machines.
    #
    #     python -c "import mujoco,numpy as np; m=mujoco.MjModel.from_xml_path(
    #       'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04/hu_d04_31dof.xml')
    #       ; [print(np.degrees(m.jnt_range[j])) for j in range(1, m.njnt)]"
    "joint_range_deg": [
        (-150.00, 150.00), (-50.00, 119.98), (-150.00, 150.00),     # left hip
        (-4.98, 147.99), (-57.98, 35.01), (-24.98, 24.98),          # left knee, ankle
        (-150.00, 150.00), (-119.98, 50.00), (-150.00, 150.00),     # right hip
        (-4.98, 147.99), (-57.98, 35.01), (-24.98, 24.98),          # right knee, ankle
        (-150.00, 150.00), (-30.02, 30.02), (-30.02, 44.98),        # waist
        (-44.98, 44.98), (-30.02, 44.98),                           # head
        (-159.97, 159.97), (-4.98, 185.01), (-194.98, 90.01),       # left shoulder
        (-139.97, 90.01), (-134.99, 44.98), (-90.01, 90.01), (-90.01, 90.01),
        (-159.97, 159.97), (-185.01, 4.98), (-90.01, 194.98),       # right shoulder
        (-139.97, 90.01), (-44.98, 134.99), (-90.01, 90.01), (-90.01, 90.01),
    ],
}

ROBOTS = {"g1": G1, "hu_d04": HU_D04}

# Default is hu_d04: it is the robot this project targets, and the failure mode of
# defaulting to the other one is silent. G1 qpos is 43 wide, HU_D04 is 45; feeding a
# 45-wide dataset to a model built for 43 does not raise, it just trains on garbage.
# That already cost a debugging session once, when sampling quietly read ./data/g1_omomo.
# The G1 path is still one env var away: R2SR_ROBOT=g1.
NAME = os.environ.get("R2SR_ROBOT", "hu_d04")
if NAME not in ROBOTS:
    raise SystemExit(f"unknown R2SR_ROBOT={NAME!r}; have {sorted(ROBOTS)}")
SPEC = ROBOTS[NAME]
