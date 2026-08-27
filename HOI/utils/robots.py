"""Per-robot definitions, so the port is not hard-wired to the G1.

Everything downstream derives its dimensions from the lists here. Select with
`R2SR_ROBOT=<name>`; the default is `hu_d04`. Two traps worth stating up front:

* `JOINT_NAMES` is in MuJoCo qpos order. For the G1 that equals the URDF order;
  for HU_D04 it does not (head yaw/pitch sit after the waist in qpos, last in
  the URDF), so fk.py permutes.
* `BODY_NAMES` is the root plus the child link of every DoF, and the child is
  not always the name you would guess (G1's waist_pitch_joint drives torso_link).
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
    # Every G1 limit fits inside (-180, 180], so a bare atan2 decode is safe.
    "joint_range_deg": None,
}

HU_D04 = {
    "model_dir": "hu_d04",
    "urdf": "hu_d04_31dof.urdf",
    "mjcf": "hu_d04_31dof.xml",
    "mjcf_with_object": "hu_d04_31dof_w_{object}.xml",
    "root_body": "base_link",
    # MuJoCo qpos order: head yaw/pitch sit between the waist and the arms here,
    # the URDF lists them last -- fk.py permutes for this robot.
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
    # Root plus each DoF's child link, in the same order.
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
    # No matching hand mesh shipped for this revision of the hand, so the contact
    # test uses an orientation-free sphere of points around the hand frame. The
    # 10 cm radius is CALIBRATED to the G1's reach (its hand sample points sit a
    # median 10.7 cm from their link origin), because the contact labels were
    # generated with a G1-sized hand; a palm-sized radius rejects every sequence.
    # Replace with {"kind": "mesh"} once the matching meshes arrive.
    "hand_points": {"kind": "sphere", "radius": 0.10},
    # Joint limits in degrees, same order as `joint_names`, extracted from the
    # MJCF's jnt_range (kept literal: the MJCF's relative path is machine-
    # dependent). Needed because four shoulder limits reach past atan2's
    # (-180, 180] -- e.g. left_shoulder_roll [-4.98, 185.01] -- and the data
    # really goes there, so repr.decode must fold angles back into their own
    # legal interval.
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

# Default is hu_d04, the robot this project targets. The wrong-robot failure is
# silent (G1 qpos is 43 wide, HU_D04 is 45; a mismatch trains on garbage rather
# than raising), so the default matters.
NAME = os.environ.get("R2SR_ROBOT", "hu_d04")
if NAME not in ROBOTS:
    raise SystemExit(f"unknown R2SR_ROBOT={NAME!r}; have {sorted(ROBOTS)}")
SPEC = ROBOTS[NAME]
