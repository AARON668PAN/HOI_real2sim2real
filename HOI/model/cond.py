"""Task-definition language: the condition mask. 0 = given, 1 = to be generated;
the condition itself is `x * (1 - cond_mask)`.

Two waypoint regimes:
  fixed   (`configs.waypoint_pos`)  object POSITION at frame 0, every 30th frame and
          the last real frame; rotation at frame 0 only.
  random  (`configs.waypoint_rand`, 2026-09-04 the user's ask) per-sample random
          keyframe sets of random density -- scattered frames, dense runs with gaps,
          strides, every frame, or none -- so the model learns "the object is where it
          is given, whenever it is given" instead of the frames 29/59/89. The last
          frame's position is given with probability `end_obj_p`, and its ROTATION
          too with probability `end_rot_p`, so a final attitude can be demanded.
Both: the rotation at frame 0 is always given (identity reference), and the robot's
start pose at frame 0 with probability 1 - start_pose_drop.
"""
import torch

from dataset import representation as R


def _random_keyframes(n):
    """Random keyframe set on frames 1..n-1 (frame 0 is always given): bool [n].
    30% scattered frames (2-12), 25% dense runs with gaps (1-3 runs of 3-30 frames),
    20% a stride of 5/10/15/30, 15% every frame, 10% none."""
    wp = torch.zeros(n, dtype=torch.bool)
    u = float(torch.rand(()))
    if u < 0.30:
        k = min(int(torch.randint(2, 13, ())), n - 1)
        wp[torch.randperm(n - 1)[:k] + 1] = True
    elif u < 0.55:
        for _ in range(int(torch.randint(1, 4, ()))):
            L = min(int(torch.randint(3, 31, ())), n - 1)
            s = int(torch.randint(1, max(n - L, 1) + 1, ()))
            wp[s:s + L] = True
    elif u < 0.75:
        s = (5, 10, 15, 30)[int(torch.randint(0, 4, ()))]
        wp[s - 1::s] = True
    elif u < 0.90:
        wp[1:] = True
    return wp


def build_cond_mask(x, valid, waypoint_every=30, start_pose=False, start_pose_drop=0.0,
                    waypoint_rot=True, waypoint_random=False, end_obj_p=1.0, end_rot_p=0.0):
    """Which entries of the representation are *given* (0) vs generated (1).

    waypoint       object position [0:3] at the keyframes: frame 0, every
                   `waypoint_every`-th frame and the last valid frame (fixed regime),
                   or a random set (`waypoint_random`, see _random_keyframes). The
                   rotation [3:9] at the same frames when `waypoint_rot`, else at
                   frame 0 only (+ the last frame with probability `end_rot_p`).
    end_obj_p      random regime only: probability that the last frame's position is
                   given (the fixed regime always gives it).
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
    nv = valid.sum(dim=1).long()
    last = (nv - 1).clamp_min(0)

    if start_pose:
        # Root and joints, not the contact labels -- those are consequences of the
        # pose, and handing them over would let the model read off its own stance.
        pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)
        keep = (torch.rand(bs, device=x.device) >= start_pose_drop).float()[:, None]
        m[:, 0, pose] = m[:, 0, pose] * (1.0 - keep)

    goal = slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop)  # [0:9], translation + rot6d
    wp = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
    if waypoint_random:
        for b in range(bs):
            n = max(int(nv[b].item()), 2)
            wp[b, :n] = _random_keyframes(n).to(x.device)
        end_pos = torch.rand(bs, device=x.device) < end_obj_p
        end_rot = end_pos & (torch.rand(bs, device=x.device) < end_rot_p)
        wp[rows, last] |= end_pos
    else:
        wp[:, ar[waypoint_every - 1::waypoint_every]] = True
        wp[rows, last] = True
        end_rot = torch.zeros(bs, dtype=torch.bool, device=x.device)
    wp &= valid.bool()
    rot = goal if waypoint_rot else R.OBJ_TRANS
    m[..., rot] = torch.where(wp[..., None], torch.zeros_like(m[..., rot]), m[..., rot])
    m[:, 0, goal] = 0
    m[rows[end_rot], last[end_rot], R.OBJ_ROT6D] = 0
    return m


def anchor_cond_mask(x, anchors, start_pose=True, end_rot=False):
    """Sampling-side mask for a designed task: object position given at `anchors`
    (frame indices), rotation at frame 0 (and at the last frame when `end_rot`),
    the robot's start pose at frame 0."""
    m = torch.ones_like(x)
    if start_pose:
        m[:, 0, R.ROOT_POS.start:R.JOINT_COS.stop] = 0.0
    m[:, 0, R.OBJ_TRANS.start:R.OBJ_ROT6D.stop] = 0.0
    m[:, list(anchors), R.OBJ_TRANS] = 0.0
    if end_rot:
        m[:, -1, R.OBJ_ROT6D] = 0.0
    return m
