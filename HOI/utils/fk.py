"""Differentiable forward kinematics for a humanoid, selected by `R2SR_ROBOT`.

This is the robot counterpart of `quat_fk_torch()` in `manip/data/cano_traj_dataset.py`,
which walks the SMPL kintree. CoarseNet needs global body positions/rotations for its
motion representation and for the FK loss (`--loss_w_fk`), but the OmniRetarget
trajectories only store joint *angles* -- so everything global has to be FK'd here.

Joint ordering: `JOINT_NAMES` is MuJoCo qpos order, which is the order retargeting data
arrives in. `pytorch_kinematics` uses the URDF's own order instead. For the G1 the two
coincide, so the original port sliced qpos straight into the chain. They do *not*
coincide for HU_D04 -- MuJoCo places head yaw/pitch right after the waist while the URDF
lists them last -- so a permutation is built at construction and applied on every call.
Getting this wrong is silent: the arms would simply be fed the head's angles.

Everything is differentiable w.r.t. both `joint_angles` and the root transform.
"""

import os

import pytorch_kinematics as pk
import torch
import torch.nn as nn
from pytorch_kinematics.urdf_parser_py.xml_reflection import core as urdf_xml_core

from .robots import SPEC

# MuJoCo qpos order (see robots.py).
JOINT_NAMES = list(SPEC["joint_names"])
BODY_NAMES = list(SPEC["body_names"])
HAND_NAMES = list(SPEC["hand_names"])
ROOT_BODY = SPEC["root_body"]


NUM_JOINTS = len(JOINT_NAMES)


def quat_wxyz_to_matrix(quat):
    """[..., 4] scalar-first quaternion (MuJoCo convention) -> [..., 3, 3]."""
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0)
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(quat.shape[:-1] + (3, 3))


class ForwardKinematics(nn.Module):
    """FK over a robot URDF, batched over arbitrary leading dimensions.

    Args:
        urdf_path: path to the robot URDF.
        body_names: bodies to return, in order. Defaults to `BODY_NAMES`.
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
        if sorted(chain_joints) != sorted(JOINT_NAMES):
            raise ValueError(
                "URDF joints do not match the robot spec.\n"
                f"  urdf: {chain_joints}\n  spec: {JOINT_NAMES}"
            )
        # qpos order -> chain order. Identity for the G1; a real permutation for HU_D04.
        self.register_buffer(
            "qpos_to_chain",
            torch.as_tensor([JOINT_NAMES.index(n) for n in chain_joints], dtype=torch.long),
            persistent=False,
        )
        self.permuted = chain_joints != JOINT_NAMES

        self.chain = chain.to(device=device, dtype=dtype)
        self.body_names = list(body_names) if body_names is not None else list(BODY_NAMES)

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
            joint_angles: [..., NUM_JOINTS] in `JOINT_NAMES` (MuJoCo qpos) order.

        Returns:
            pos: [..., J, 3] world positions.
            rot: [..., J, 3, 3] world rotation matrices.
        """
        lead = joint_angles.shape[:-1]
        if joint_angles.shape[-1] != NUM_JOINTS:
            raise ValueError(f"expected {NUM_JOINTS} joint angles, got {joint_angles.shape[-1]}")

        th = joint_angles.reshape(-1, NUM_JOINTS).to(self.dtype)
        th = th[:, self.qpos_to_chain]  # into the URDF's own joint order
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
            qpos: [..., >=7+NUM_JOINTS] as [x, y, z, qw, qx, qy, qz, joints, ...].
                Trailing dims (e.g. the 7-D object pose) are ignored.

        Note:
            Files from the published OmniRetarget_Dataset use the *opposite* base
            layout ([qw, qx, qy, qz, x, y, z]) and must be reordered first --- see
            `preprocess_omomo.py:reorder_published_to_mujoco` (--base-layout).
        """
        if qpos.shape[-1] < 7 + NUM_JOINTS:
            raise ValueError(f"qpos needs at least {7 + NUM_JOINTS} dims, got {qpos.shape[-1]}")
        return self.forward(
            qpos[..., 0:3],
            qpos[..., 3:7],
            qpos[..., 7 : 7 + NUM_JOINTS],
        )


# ---- Indices derived from BODY_NAMES (moved from train_coarsenet.py 39-48; the constitution follows the skeleton) ----
HAND_BODIES = [24, 31]   # left/right wrist_roll_link in BODY_NAMES -- the arm chain's end
FOOT_BODIES = [6, 12]    # left/right ankle_roll_link
# The four feet-contact labels are (L-heel, L-tip, R-heel, R-tip), but FK only gives body
# origins, and there is no separate heel/tip body -- both sit on the same ankle_roll_link.
# So the velocity term reads that one body twice per foot, once against each of its two
# labels: heel-planted and tip-planted are different frames of the same gait, and a foot
# with either in contact should not be translating.
FOOT_FRAME_BODIES = [6, 6, 12, 12]

FPS = 30.0
