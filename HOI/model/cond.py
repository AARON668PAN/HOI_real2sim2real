"""Task-definition language: the condition mask. Every conditioning switch of a
recipe lives here. 0 = given, 1 = to be generated; the condition itself is
`x * (1 - cond_mask)`.
"""
import torch

from dataset import representation as R


def build_cond_mask(x, valid, waypoint_every=30, static=None,
                    start_pose=False, start_pose_drop=0.0,
                    end_pose=False, end_pose_drop=0.0, root_waypoint_every=0,
                    waypoint_random=False, waypoint_drop=0.0, waypoint_rot=True):
    """Which entries of the representation are *given* (0) vs generated (1).

    waypoint         object pose [0:9] given at frame 0, every `waypoint_every`-th
                     frame, and the last valid frame. Anchors carry orientation as
                     well as position -- the model cannot learn orientation from
                     position alone.
    start_pose /     the robot's root+joints given at frame 0 / the last real
    end_pose         frame, each dropped per sample so one checkpoint also serves
                     the unconditioned case. Both endpoints given makes windows
                     chain exactly (one window's end pose is the next one's start).
    root_waypoint_every   navigation anchors: root position AND heading, [9:18].
    static           CHOIS's --add_object_static: a resting object's position is
                     given wherever no hand touches it and it is not moving.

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
    # Root and joints, not the contact labels -- those are consequences of the pose,
    # and handing them over would let the model read off its own stance.
    pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)

    if start_pose:
        keep = (torch.rand(bs, device=x.device) >= start_pose_drop).float()[:, None]
        m[:, 0, pose] = m[:, 0, pose] * (1.0 - keep)

    if end_pose:
        keep = (torch.rand(bs, device=x.device) >= end_pose_drop).float()[:, None]
        m[rows, last, pose] = m[rows, last, pose] * (1.0 - keep)

    if root_waypoint_every:
        rw = slice(R.ROOT_POS.start, R.ROOT_ROT6D.stop)
        sel = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
        sel[:, ar[root_waypoint_every - 1::root_waypoint_every]] = True
        sel &= valid.bool()
        m[..., rw] = torch.where(sel[..., None], torch.zeros_like(m[..., rw]), m[..., rw])

    goal = slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop)  # [0:9], translation + rot6d

    wp = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
    if waypoint_random:
        # Random keyframe set per sample (2026-09-02): the model must learn
        # "object given at frame t => hand there at frame t" as a rule, not
        # as a property of frames 29/59/89. 40% k random frames (k in 3..12),
        # 30% a stride of 5/10/30, 30% every frame. The last frame is NOT
        # forced; frame 0 is (the grasp, next to the start pose).
        nv = valid.sum(dim=1).long()
        for b in range(bs):
            n = max(int(nv[b].item()), 2)
            u = float(torch.rand(()))
            if u < 0.4:
                k = min(int(torch.randint(3, 13, ())), n - 1)
                wp[b, (torch.randperm(n - 1)[:k] + 1).to(x.device)] = True
            elif u < 0.7:
                s = (5, 10, 30)[int(torch.randint(0, 3, ()))]
                wp[b, ar[s - 1::s]] = True
            else:
                wp[b, :] = True
        wp &= valid.bool()
        m[..., goal] = torch.where(wp[..., None], torch.zeros_like(m[..., goal]), m[..., goal])
        m[:, 0, goal] = 0
    else:
        wp[:, ar[waypoint_every - 1::waypoint_every]] = True
        wp &= valid.bool()
        m[..., goal] = torch.where(wp[..., None], torch.zeros_like(m[..., goal]), m[..., goal])
        m[:, 0, goal] = 0
        m[rows, last, goal] = 0
    if not waypoint_rot:
        # Position-only waypoints (2026-09-03, the user's next version): the
        # object ROTATION is the model's to predict on every frame but frame 0
        # (whose rot6d is the identity reference anyway). Free rotation between
        # waypoints, supervised to GT by L_diff / L_obj_pts / L_in_hand.
        m[:, 1:, R.OBJ_ROT6D] = 1.0
    if waypoint_drop > 0:
        # Condition dropout for classifier-free guidance ON THE WAYPOINTS: the
        # unconditional branch keeps only the frame-0 grasp.
        idx = (torch.rand(bs, device=x.device) < waypoint_drop).nonzero().flatten()
        if len(idx):
            m[idx, 1:, goal] = 1.0

    if static is not None:
        s = static.bool()
        m[..., R.OBJ_TRANS] = torch.where(
            s[..., None], torch.zeros_like(m[..., R.OBJ_TRANS]), m[..., R.OBJ_TRANS])
        # Orientation only on a random half of the static clips, matching upstream:
        # always giving it would let the model lean on a channel a novel task
        # cannot supply.
        keep = (torch.rand(bs, 1, device=x.device) > 0.5).float()[..., None]
        so = (static * keep.squeeze(-1)).bool()
        m[..., R.OBJ_ROT6D] = torch.where(
            so[..., None], torch.zeros_like(m[..., R.OBJ_ROT6D]), m[..., R.OBJ_ROT6D])
    return m
