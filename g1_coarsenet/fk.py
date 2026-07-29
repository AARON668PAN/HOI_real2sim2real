"""Differentiable forward kinematics for the Unitree G1 (29 DoF).

This is the G1 counterpart of `quat_fk_torch()` in `manip/data/cano_traj_dataset.py`,
which walks the SMPL kintree. CoarseNet needs global body positions/rotations for its
motion representation and for the FK loss (`--loss_w_fk`), but the OmniRetarget
trajectories only store joint *angles* -- so everything global has to be FK'd here.

Joint ordering: `pytorch_kinematics`' order over `g1_29dof.urdf` happens to match
MuJoCo's qpos order over `g1_29dof.xml` exactly, so `joint_angles` can be sliced
straight out of a retargeting `qpos` with no remapping. `from_qpos()` does that.

Everything is differentiable w.r.t. both `joint_angles` and the root transform.
"""

import os

import pytorch_kinematics as pk
import torch
import torch.nn as nn
from pytorch_kinematics.urdf_parser_py.xml_reflection import core as urdf_xml_core

# Order is MuJoCo qpos order == URDF order, verified against g1_29dof.xml.
G1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Root + the child link of each DoF: the direct analogue of SMPL's 24 joints, 30 total.
# Listed explicitly because waist_pitch_joint's child is `torso_link`, not
# `waist_pitch_link` -- the name substitution you'd expect does not hold.
G1_BODY_NAMES = [
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
]

# End effectors. Box interaction is driven by wrist placement, so geometric losses
# usually want these on top of G1_BODY_NAMES.
G1_HAND_NAMES = ["left_rubber_hand_link", "right_rubber_hand_link"]

NUM_JOINTS = len(G1_JOINT_NAMES)


def quat_wxyz_to_matrix(quat):
    """[..., 4] scalar-first quaternion (MuJoCo convention) -> [..., 3, 3]."""
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(quat.shape[:-1] + (3, 3))


class G1ForwardKinematics(nn.Module):
    """FK over a G1 URDF, batched over arbitrary leading dimensions.

    Args:
        urdf_path: path to `g1_29dof.urdf`.
        body_names: bodies to return, in order. Defaults to `G1_BODY_NAMES`.
    """

    def __init__(self, urdf_path, body_names=None, device="cpu", dtype=torch.float32):
        super().__init__()
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(urdf_path)

        # urdf_parser_py writes a line straight to stderr for every <collision
        # name=...> attribute it doesn't recognise. Harmless, but it's ~50 lines of
        # noise per construction, so silence it for the duration of the parse.
        prev_on_error = urdf_xml_core.on_error
        urdf_xml_core.on_error = lambda msg: None
        try:
            with open(urdf_path, "rb") as f:
                chain = pk.build_chain_from_urdf(f.read())
        finally:
            urdf_xml_core.on_error = prev_on_error

        chain_joints = chain.get_joint_parameter_names()
        if chain_joints != G1_JOINT_NAMES:
            raise ValueError(
                "URDF joint order does not match the expected MuJoCo qpos order.\n"
                f"  urdf: {chain_joints}\n  expected: {G1_JOINT_NAMES}"
            )

        self.chain = chain.to(device=device, dtype=dtype)
        self.body_names = list(body_names) if body_names is not None else list(G1_BODY_NAMES)

        missing = [b for b in self.body_names if b not in chain.get_link_names()]
        if missing:
            raise ValueError(f"links not in URDF: {missing}")

        self.device, self.dtype = device, dtype

    @property
    def num_bodies(self):
        return len(self.body_names)

    def _apply(self, fn, *args, **kwargs):
        """Keep the kinematic chain with the module across `.to()` / `.cuda()`.

        `self.chain` is a `pytorch_kinematics.Chain`, not a submodule or buffer, so
        nn.Module's own device handling never sees it. Without this, moving the model
        to GPU leaves the chain on CPU and FK dies mid-training.
        """
        out = super()._apply(fn, *args, **kwargs)
        probe = fn(torch.zeros(1, device=self.device, dtype=self.dtype))
        self.device, self.dtype = probe.device, probe.dtype
        self.chain = self.chain.to(device=self.device, dtype=self.dtype)
        return out

    def forward(self, root_pos, root_quat, joint_angles):
        """Global body poses.

        Args:
            root_pos: [..., 3] pelvis position in world.
            root_quat: [..., 4] pelvis orientation, scalar-first (w, x, y, z).
            joint_angles: [..., 29] in `G1_JOINT_NAMES` order.

        Returns:
            pos: [..., J, 3] world positions.
            rot: [..., J, 3, 3] world rotation matrices.
        """
        lead = joint_angles.shape[:-1]
        if joint_angles.shape[-1] != NUM_JOINTS:
            raise ValueError(f"expected {NUM_JOINTS} joint angles, got {joint_angles.shape[-1]}")

        th = joint_angles.reshape(-1, NUM_JOINTS).to(self.dtype)
        tf = self.chain.forward_kinematics(th)

        # [N, J, 4, 4] in the pelvis frame.
        local = torch.stack([tf[b].get_matrix() for b in self.body_names], dim=1)
        local_pos, local_rot = local[..., :3, 3], local[..., :3, :3]

        root_R = quat_wxyz_to_matrix(root_quat.reshape(-1, 4).to(self.dtype))  # [N,3,3]
        root_t = root_pos.reshape(-1, 3).to(self.dtype)  # [N,3]

        pos = torch.einsum("nij,nkj->nki", root_R, local_pos) + root_t[:, None, :]
        rot = torch.einsum("nij,nkjl->nkil", root_R, local_rot)

        J = len(self.body_names)
        return pos.reshape(lead + (J, 3)), rot.reshape(lead + (J, 3, 3))

    def from_qpos(self, qpos):
        """FK straight off a retargeting `qpos` in MuJoCo layout.

        Args:
            qpos: [..., >=36] laid out as [x, y, z, qw, qx, qy, qz, 29 joints, ...].
                Trailing dims (e.g. the 7-D object pose) are ignored.

        Note:
            Files from the published OmniRetarget_Dataset use the *opposite* base
            layout ([qw, qx, qy, qz, x, y, z]) and must be reordered first --- see
            `render_retarget.py:reorder_published_to_mujoco`.
        """
        if qpos.shape[-1] < 7 + NUM_JOINTS:
            raise ValueError(f"qpos needs at least {7 + NUM_JOINTS} dims, got {qpos.shape[-1]}")
        return self.forward(
            qpos[..., 0:3],
            qpos[..., 3:7],
            qpos[..., 7 : 7 + NUM_JOINTS],
        )
