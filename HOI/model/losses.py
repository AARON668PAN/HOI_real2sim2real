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
           wrist_contact=None, sample_w=None, cond_mask=None, t_frac=None):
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
                             for k in ("obj_pts", "in_hand", "fk", "anchor", "bound")):
        return out
    raw, gt = ds.denormalize(x0), ds.denormalize(x_start)
    m = mask[:, :, None]
    n = m.sum().clamp_min(1)

    need_fk = any(w.get(k, 0) > 0 for k in ("w_in_hand", "w_fk", "w_anchor", "w_fk_vel"))
    need_gt_fk = any(w.get(k, 0) > 0 for k in ("w_fk", "w_anchor", "w_fk_vel"))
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

    if w.get("w_fk", 0) > 0 or w.get("w_fk_vel", 0) > 0:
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
        if w.get("w_fk", 0) > 0:
            dp = F.l1_loss(pos_ext, gt_ext, reduction="none") * wb
            out["L_fk"] = (dp * m[..., None]).sum() / n / (float(wb.sum()) * 3)
        if w.get("w_fk_vel", 0) > 0:
            # Body VELOCITY against GT velocity, m/s, same body weights. Added
            # 2026-09-01 after L_anchor taught the model to snap into the given
            # frames (joint velocity 20-30 rad/s at frames 28/29, 58/59, ...):
            # a frame-local term prices the anchor, nothing priced the jump.
            # GT has no jump, so matching its velocity forbids one.
            dv = F.l1_loss(pos_ext[:, 1:] - pos_ext[:, :-1],
                           gt_ext[:, 1:] - gt_ext[:, :-1], reduction="none") * wb
            mv = m[:, 1:] * m[:, :-1]
            if t_frac is not None and w.get("vel_tmax", 1.0) < 1.0:
                # Only on low-noise steps: at high noise the x0 prediction is a
                # conditional mean whose velocity is nothing like one sample's
                # (global vel1/vel5 cost L_diff 0.21/0.38 vs 0.14). The snap is
                # decided late in denoising, so that is where it is priced.
                mv = mv * (t_frac < w["vel_tmax"]).float()[:, None, None]
            out["L_fk_vel"] = 30.0 * (dv * mv[..., None]).sum() / mv.sum().clamp_min(1) / (float(wb.sum()) * 3)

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

    # L_hand (global palm/wrist pose vs GT) DISABLED 2026-09-03 by the user: it made the
    # whole body translate after the object (root error 6 -> 12 cm). Only the RELATIVE
    # in-hand term stays. Kept for the record:
    # if w.get("w_hand", 0) > 0:
    #     # Global hand pose of the HOLDING hand on every frame (2026-09-03,
    #     # user's call, replaces L_in_hand): palm point vs GT palm in metres +
    #     # hand_rot x wrist rotation vs GT (matrix L1 / 9; 30 deg ~ 5 cm).
    #     # With the object given on every frame GT palm == where the given
    #     # object puts the grasp, so this is "the hand is on the given object",
    #     # priced at a weight that beats L_diff (5 cm x w5 = 0.25).
    #     if wrist_contact is None:
    #         raise ValueError("w_hand > 0 needs the wrist_contact batch field")
    #     gate_h = wrist_contact * m                                     # [B,T,2]
    #     dpos = (palm - gt_palm).norm(dim=-1)                           # [B,T,2] metres
    #     drot = F.l1_loss(fk_rot[..., HAND_BODIES, :, :], gt_rot[..., HAND_BODIES, :, :],
    #                      reduction="none").sum((-1, -2)) / 9.0         # [B,T,2]
    #     hr = float(w.get("hand_rot", 0.3))
    #     out["L_hand"] = ((dpos + hr * drot) * gate_h).sum() / gate_h.sum().clamp_min(1)
    #     out["_hand_pos"] = ((dpos * gate_h).sum() / gate_h.sum().clamp_min(1)).detach()
    #     out["_hand_rot"] = ((drot * gate_h).sum() / gate_h.sum().clamp_min(1)).detach()

    if w.get("w_bound", 0) > 0:
        # Boundary continuity (2026-09-02): the flash. Under inpainting the
        # object is exact ON a given frame and the model's own object sits in
        # its hand on the frames around it, so the object jumps in and out.
        # Price the STEP into and out of every given frame against GT's step
        # (object keypoints, metres). The object is welded to the hand, so a
        # continuous object means the hand arrived. Zero wherever both frames
        # are given (dense masks).
        if cond_mask is None or obj_kpts is None:
            raise ValueError("w_bound > 0 needs cond_mask and obj_kpts")
        given_b = ((cond_mask[..., R.OBJ_TRANS] == 0).all(-1).float() * mask)   # [B,T]
        pk_b = net._object_points(raw, obj_kpts, obj_ref_rot)
        gk_b = net._object_points(gt, obj_kpts, obj_ref_rot)
        e = F.l1_loss(pk_b[:, 1:] - pk_b[:, :-1], gk_b[:, 1:] - gk_b[:, :-1],
                      reduction="none").sum((-1, -2)) / (pk_b.shape[-2] * 3)     # [B,T-1]
        both = mask[:, 1:] * mask[:, :-1]
        gate = torch.clamp(given_b[:, 1:] + given_b[:, :-1], max=1.0) * both
        out["L_bound"] = (e * gate).sum() / gate.sum().clamp_min(1)

    if w.get("w_anchor", 0) > 0:
        # The waypoints are the task. The L1 prices a given anchor at 9 of
        # 363 channels on 5 of 120 frames (0.1% of L_diff; 7 cm of object
        # error is ~1% of it after the 0.35-0.75 m channel std), and L_fk's
        # palm share is ~0.13 -- measured 2026-09-01: 7 cm anchor miss on the
        # TRAINING clips, response 0.6-0.7 to a shifted anchor. This term
        # prices, in metres and only at the frames where the object is GIVEN:
        # (1) the object keypoints against the given pose, (2) the holding
        # palm against where the given pose puts it (GT palm at that frame --
        # the hold is rigid, so GT palm == given object + frame-0 grasp).
        if cond_mask is None:
            raise ValueError("w_anchor > 0 needs cond_mask: it is a term on the GIVEN frames")
        given = ((cond_mask[..., R.OBJ_TRANS] == 0).all(-1).float() * mask)  # [B,T]
        if w.get("anchor_win", 0) > 0:
            # Widen each given frame to +-anchor_win frames (GT is smooth there),
            # so the anchor cannot be met by a one-frame snap.
            k = int(w["anchor_win"])
            given = F.max_pool1d(given[:, None], 2 * k + 1, 1, padding=k)[:, 0] * mask
        n_g = given.sum().clamp_min(1)
        if w.get("anchor_tri", 0) > 0:
            # Triangular window: weight 1 at the given frame, linear to 0 at
            # +-anchor_tri. Normalised by the COUNT of given frames, so the
            # given frame keeps the point term's pull and the neighbours add
            # to it -- the uniform window (anchor_win) split the pull across
            # 2k+1 frames and lost the anchor precision (5.5 cm vs 1.1).
            k = int(w["anchor_tri"])
            ker = (1.0 - torch.arange(-k, k + 1, device=given.device).abs() / (k + 1.0))
            given = F.conv1d(given[:, None], ker[None, None].to(given), padding=k)[:, 0].clamp(max=1.0) * mask
        if obj_kpts is not None:
            pk_a = net._object_points(raw, obj_kpts, obj_ref_rot)
            gk_a = net._object_points(gt, obj_kpts, obj_ref_rot)
            d_obj = F.l1_loss(pk_a, gk_a, reduction="none").sum((-1, -2)) / (pk_a.shape[-2] * 3)
        else:
            d_obj = F.l1_loss(raw[..., R.OBJ_TRANS], gt[..., R.OBJ_TRANS],
                              reduction="none").sum(-1) / 3
        l_obj = (d_obj * given).sum() / n_g
        if wrist_contact is None:
            raise ValueError("w_anchor > 0 needs the wrist_contact batch field")
        g_hand = wrist_contact * given[..., None]                          # [B,T,2]
        d_palm = F.l1_loss(palm, gt_palm, reduction="none").sum(-1) / 3    # [B,T,2]
        l_palm = (d_palm * g_hand).sum() / g_hand.sum().clamp_min(1)
        out["L_anchor"] = l_obj + l_palm
        out["_anc_obj"] = l_obj.detach()
        out["_anc_palm"] = l_palm.detach()

    return out
