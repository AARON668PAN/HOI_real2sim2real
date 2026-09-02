"""Task-definition language: the condition mask. 0 = given, 1 = to be generated;
the condition itself is `x * (1 - cond_mask)`.

The adopted scheme (2026-09-04, `configs.waypoint_pos`): sparse POSITION waypoints
-- the object position at frame 0, every 30th frame and the last real frame; the
object rotation only at frame 0 (its rot6d is the identity reference there). The
rotation between waypoints, and the whole body, are the model's to generate.
"""
import torch

from dataset import representation as R


def build_cond_mask(x, valid, waypoint_every=30, start_pose=False, start_pose_drop=0.0,
                    waypoint_rot=True):
    """Which entries of the representation are *given* (0) vs generated (1).

    waypoint       object position [0:3] given at frame 0, every `waypoint_every`-th
                   frame and the last valid frame; the rotation [3:9] at the same
                   frames when `waypoint_rot`, else at frame 0 only.
    start_pose     the robot's root + joints given at frame 0, dropped per sample
                   with probability `start_pose_drop` so one checkpoint also serves
                   the unconditioned start.

    Waypoints never land on padded frames: windows are zero-padded, and
    conditioning on padding would teach the model that the object goes to the
    origin whenever a clip runs out.
    """
    m = torch.ones_like(x)
    bs, T, _ = x.shape
    ar = torch.arange(T, device=x.device)
    rows = torch.arange(bs, device=x.device)
    # The last REAL frame, not T-1 (windows are zero-padded).
    last = (valid.sum(dim=1).long() - 1).clamp_min(0)

    if start_pose:
        # Root and joints, not the contact labels -- those are consequences of the
        # pose, and handing them over would let the model read off its own stance.
        pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)
        keep = (torch.rand(bs, device=x.device) >= start_pose_drop).float()[:, None]
        m[:, 0, pose] = m[:, 0, pose] * (1.0 - keep)

    goal = slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop)  # [0:9], translation + rot6d
    wp = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
    wp[:, ar[waypoint_every - 1::waypoint_every]] = True
    wp &= valid.bool()
    m[..., goal] = torch.where(wp[..., None], torch.zeros_like(m[..., goal]), m[..., goal])
    m[:, 0, goal] = 0
    m[rows, last, goal] = 0
    if not waypoint_rot:
        m[:, 1:, R.OBJ_ROT6D] = 1.0
    return m
