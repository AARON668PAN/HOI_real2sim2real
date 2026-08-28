"""Geometric loss terms added on top of the diffusion L1 (CHOIS's auxiliary losses).

A term runs only if its weight `w_<name>` in the recipe's weights dict is > 0.
None of them adds information the diffusion L1 does not already cover; they add
*weight* on specific failure modes, measured in their own units (metres of
end-effector error rather than channel-space L1). Keys starting with "_" are
diagnostics, not part of the objective.
"""
import torch
import torch.nn.functional as F

from dataset import representation as R
from HOI.utils.fk import FOOT_BODIES, HAND_BODIES

HEAD_BODY = 17  # head_pitch_link in BODY_NAMES
# Palm centre in the wrist frame (hand mesh spans z -0.156..-0.06; measured
# 2026-08-27). The palm, not the wrist, is the grasp: fk prices this point.
PALM_OFF = torch.tensor([0.0, 0.0, -0.115])


def aux_losses(net, x0, x_start, mask, ds, obj_kpts, w, obj_ref_rot=None,
           wrist_contact=None, sample_w=None):
    """Returns {L_<name>: value}; the caller weights and sums them
    (weight key stays w_<name>). Keys starting with "_" are diagnostics.

    `sample_w` is an optional [B] gate (0/1 or a soft weight). Geometric
    terms are only meaningful on a nearly-clean x0; the caller zeros this
    on high-noise diffusion steps so FK/obj losses cannot fight L_diff.

    fk               every body's FK position vs GT, position only, with the
                     PALM points appended and weighted 3x (ankles/head 2x). World
                     orientation is the repr-v2 global-R channels' job (L_diff);
                     until that representation lands, training with this config
                     leaves world orientation priced only in local angle space.
    obj_pts          object keypoints in world, predicted pose vs GT: rotation
                     error priced in metres at the object's extremities.
    in_hand          rigid lock: the object's pose in each wrist frame -- origin
                     position AND relative rotation -- must stay what it was at
                     that hand's first contact frame of the window. Anchored to
                     the trajectory's own grasp, so a different-but-rigid hold
                     is legal.
    """
    out = {}
    if ds is None or not any(w.get(f"w_{k}", 0) > 0
                             for k in ("obj_pts", "in_hand", "fk")):
        return out
    raw, gt = ds.denormalize(x0), ds.denormalize(x_start)
    m = mask[:, :, None]
    n = m.sum().clamp_min(1)

    need_fk = w.get("w_in_hand", 0) > 0 or w.get("w_fk", 0) > 0
    need_gt_fk = w.get("w_fk", 0) > 0
    if need_fk:
        fk_pos, fk_rot = net._fk_from_repr(raw)
        palm = fk_pos[..., HAND_BODIES, :] + torch.einsum(
            "...ij,j->...i", fk_rot[..., HAND_BODIES, :, :],
            PALM_OFF.to(fk_pos))

    if need_gt_fk:
        gt_pos, gt_rot = net._fk_from_repr(gt)
        gt_palm = gt_pos[..., HAND_BODIES, :] + torch.einsum(
            "...ij,j->...i", gt_rot[..., HAND_BODIES, :, :],
            PALM_OFF.to(gt_pos))

    if w.get("w_fk", 0) > 0:
        # Position only, end effectors weighted up; ankles/head 2x. The 3x
        # hand weight sits on the PALM point (wrist + R.PALM_OFF), appended as
        # two virtual bodies -- pricing the palm makes wrist ORIENTATION cost
        # metres through the 11.5 cm lever, which the old wrist-position
        # weighting never charged (review 2026-08-28: the palm is the grasp).
        # Wrists drop to 1x; they are covered through the palm. Overshoot
        # signal unchanged: end error falling while mid-chain rises means the
        # chain is compensating -- back the weight off.
        pos_ext = torch.cat([fk_pos, palm], dim=-2)
        gt_ext = torch.cat([gt_pos, gt_palm], dim=-2)
        wb = pos_ext.new_ones(pos_ext.shape[-2])
        wb[FOOT_BODIES + [HEAD_BODY]] = 2.0
        wb[-2:] = 3.0
        wb = wb[:, None]
        dp = F.l1_loss(pos_ext, gt_ext, reduction="none") * wb
        out["L_fk"] = (dp * m[..., None]).sum() / n / (float(wb.sum()) * 3)

    if obj_kpts is not None and w.get("w_obj_pts", 0) > 0:
        pk = net._object_points(raw, obj_kpts, obj_ref_rot)
        gk = net._object_points(gt, obj_kpts, obj_ref_rot)
        d = F.l1_loss(pk, gk, reduction="none")
        out["L_obj_pts"] = (d * m[..., None]).sum() / n / (pk.shape[-2] * 3)

    if w.get("w_in_hand", 0) > 0:
        # CarryNet's rigid lock. Within a hold, the object's pose in the wrist's
        # own frame -- origin position AND relative rotation -- must stay what it
        # was at that hand's FIRST contact frame of the window. Anchored to the
        # trajectory's own grasp, not GT's grip, so a different-but-rigid hold
        # is legal.
        #
        # The anchor is detached: the grasp defines the hold and later frames
        # follow it; the anchor frame itself answers to pose/L1 alone.
        # Gate and anchor come from GT labels -- which hand carries varies per
        # clip (one-handed carries exist), but nothing asks the model to predict
        # contact. A release-and-regrasp inside one window would anchor to the
        # first grasp; carry-trimmed windows hold one segment, so acceptable.
        obj_t = raw[..., R.OBJ_TRANS]                             # [B,T,3]
        # Anchored at the PALM point. Numerically this only shifts x by the
        # constant PALM_OFF (the difference to the anchor is identical), but
        # the code now reads as what it means: the palm holds the object.
        wp = palm                                                 # [B,T,2,3]
        wr = fk_rot[..., HAND_BODIES, :, :]                       # [B,T,2,3,3]
        x = torch.einsum("bthj,bthjm->bthm",
                         obj_t[:, :, None] - wp, wr)              # [B,T,2,3]
        # Relative rotation, object in wrist frame: R_w^T R_obj. Individually
        # pinning R_w (the global-R channels, once repr v2 lands) and R_obj (channels / given) does not pin their
        # RELATIVE orientation -- the palm can tilt off the box face while both
        # residuals stay small. Measured on matrices, not geodesic: the arccos
        # is numerically sharp near identity (the arccos is sharp near identity).
        r_obj = R._6d_to_mat(raw[..., R.OBJ_ROT6D])
        if obj_ref_rot is not None:
            r_obj = r_obj @ obj_ref_rot[:, None]
        r_rel = torch.einsum("bthji,btjk->bthik", wr, r_obj)      # [B,T,2,3,3]
        if wrist_contact is None:
            raise ValueError("w_in_hand > 0 needs the wrist_contact batch field: "
                             "hold labels are pack data, not a model channel")
        gate = wrist_contact * m                                  # [B,T,2]
        t0 = gate.argmax(dim=1)                                   # first held frame
        anchor = x.gather(1, t0[:, None, :, None].expand(-1, 1, -1, 3)).detach()
        anchor_r = r_rel.gather(
            1, t0[:, None, :, None, None].expand(-1, 1, -1, 3, 3)).detach()
        d = (x - anchor).abs() * gate[..., None]
        dr = (r_rel - anchor_r).abs() * gate[..., None, None]
        out["L_in_hand"] = (d.sum() / gate.sum().clamp_min(1) / 3
                          + dr.sum() / gate.sum().clamp_min(1) / 9)

    return out
