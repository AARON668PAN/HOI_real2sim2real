"""Training recipe: waypoint object planning for carve-certified carry.

The object is given only at frame 0, the last real frame and every 30th frame
in between (translation + rot6d per anchor). Between anchors the object is
model output, and the diffusion loss scores the object channels. The model
learns to PLAN the object and INVENT the body.

Training data arrives carve-certified carry-only (retargeting.utils.carve), so
the static flag stays off.
"""

RECIPES = {
    "waypoint": dict(
        model=dict(conditional=True, clip_dim=512, bps_dim=1024 * 3, bps_feat=256,
                   obj_ref_dim=6),
        cond=dict(waypoint_every=30, start_pose=True, start_pose_drop=0.2),
        # w_obj_pts: the object between anchors is generated here, so price its
        # rotation error in metres (weight = upstream's default).
        weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5),
    ),
}
# The waypoints are the task: price the object AND the holding palm at the
# given frames, in metres (losses.aux_losses L_anchor). Same conditioning as
# "waypoint" so the checkpoints are interchangeable at sampling time.
# 2.0: 7 cm of anchor miss costs 0.14 -- on the scale of L_diff itself.
for _w in (2.0, 5.0):
    RECIPES[f"waypoint_anchor{int(_w)}"] = dict(
        model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
        weights=dict(RECIPES["waypoint"]["weights"], w_anchor=_w))

# Training-time inpainting (2026-09-01, user's call: "waypoints are given, not
# regressed"): the given entries of x0 are replaced by their given values before
# any loss (process.training_losses), so the L1 covers only what is generated
# and the geometric terms see the exact given object. Sample with replace_known.
# "_palm2" keeps L_anchor, which under inpainting is the palm term alone: the
# holding hand must be where the given object puts it.
RECIPES["waypoint_inpaint"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], inpaint=True))
RECIPES["waypoint_inpaint_palm2"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], inpaint=True, w_anchor=2.0))

# Anti-snap variants of anchor2 (2026-09-01): the anchor term alone produced
# 20-30 rad/s joint velocity at the given frames. "win4" widens the anchor term
# to +-4 frames; "vel5" adds L_fk_vel (body velocity vs GT velocity, m/s).
RECIPES["waypoint_anchor2_win4"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], w_anchor=2.0, anchor_win=4))
RECIPES["waypoint_anchor2_vel5"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], w_anchor=2.0, w_fk_vel=5.0))
# vel5 over-regularises (held-out L_diff 0.39 vs 0.19 at 11k): try 1.0.
RECIPES["waypoint_anchor2_vel1"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], w_anchor=2.0, w_fk_vel=1.0))
# win4 at w=2 kills the snap (vel 10 rad/s) but gives back following (anchor
# miss 5.5 cm vs 1.6): the window at the strong weight, two widths.
for _k in (4, 2):
    RECIPES[f"waypoint_anchor5_win{_k}"] = dict(
        model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
        weights=dict(RECIPES["waypoint"]["weights"], w_anchor=5.0, anchor_win=_k))

# Triangular anchor window (2026-09-02): the uniform window traded precision
# for smoothness (win4/win2 @ w=5: 5.5/4.2 cm, no snap); the point term kept
# 1.1 cm but snapped. Weight 1 at the given frame, decaying to +-k.
for _k in (4, 6):
    RECIPES[f"waypoint_anchor5_tri{_k}"] = dict(
        model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
        weights=dict(RECIPES["waypoint"]["weights"], w_anchor=5.0, anchor_tri=_k))
# tri at w=5 sums to ~5x the point term (L_anchor 2.0 at step 1); hedge at w=2.
RECIPES["waypoint_anchor2_tri4"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], w_anchor=2.0, anchor_tri=4))

# Gated velocity term (2026-09-02): the point term's precision (anchor5) with
# a velocity-vs-GT term priced only on the low-noise 30% of steps.
RECIPES["waypoint_anchor5_gvel1"] = dict(
    model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
    weights=dict(RECIPES["waypoint"]["weights"], w_anchor=5.0, w_fk_vel=1.0, vel_tmax=0.3))
# User's call (2026-09-02): no anchor term -- the hold must be rigid on EVERY
# frame; with training-time inpainting the replaced waypoint then pulls the
# hand through the SAME in-hand term. Test at two strengths.
for _w in (5.0, 20.0):
    RECIPES[f"waypoint_inpaint_inhand{int(_w)}"] = dict(
        model=RECIPES["waypoint"]["model"], cond=RECIPES["waypoint"]["cond"],
        weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=_w, inpaint=True))

# 2026-09-02, user's design. "rk": random keyframe masks (cond.waypoint_random)
# + the mask indicator as input (model.mask_ind=2) + boundary continuity on
# the object (w_bound), on the training-time-inpainting base, no anchor term.
# "rk_cfg": the same plus waypoint-condition dropout for classifier-free
# guidance at sampling (sample(wp_guidance=...)).
RECIPES["waypoint_inpaint_rk"] = dict(
    model=dict(RECIPES["waypoint"]["model"], mask_ind=2),
    cond=dict(waypoint_every=30, waypoint_random=True, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True, w_bound=2.0))
RECIPES["waypoint_inpaint_rk_cfg"] = dict(
    model=dict(RECIPES["waypoint"]["model"], mask_ind=2),
    cond=dict(waypoint_every=30, waypoint_random=True, waypoint_drop=0.1, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True, w_bound=2.0))

# 2026-09-02, user's minimal experiment: the object trajectory (position +
# rotation) is GIVEN on every frame and never predicted -- waypoint_every=1
# marks all frames given, inpaint=True replaces the object channels before any
# loss, so they carry no gradient. The model generates the body only.
RECIPES["waypoint_dense"] = dict(
    model=RECIPES["waypoint"]["model"],
    cond=dict(waypoint_every=1, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True))

# 2026-09-03, user's call: same as waypoint_dense, relative in-hand term x10.
RECIPES["waypoint_dense_ih5"] = dict(
    model=RECIPES["waypoint"]["model"],
    cond=dict(waypoint_every=1, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=5.0, inpaint=True))

# 2026-09-03, the user's next version: POSITION-only waypoints (frame 0, every
# 30th, last), object rotation predicted on every frame; training-time inpainting
# of the given positions. Same weights as waypoint_dense.
RECIPES["waypoint_pos"] = dict(
    model=RECIPES["waypoint"]["model"],
    cond=dict(waypoint_every=30, waypoint_rot=False, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True))

# 2026-09-04, user's correction: the object PATH is given on EVERY frame (a line,
# as in waypoint_dense_ih5), only the rotation is left to the model (frame 0 only).
# waypoint_pos above sampled it every 30 frames -- not what was asked. Weights = ih5.
RECIPES["waypoint_dense_pos"] = dict(
    model=RECIPES["waypoint"]["model"],
    cond=dict(waypoint_every=1, waypoint_rot=False, start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=5.0, inpaint=True))

# waypoint_dense_hand (global hand term, L_in_hand off) RETIRED 2026-09-03: the body
# translated after the object. The checkpoints stay on py_limx for the record.
# # 2026-09-03, user's call: drop L_in_hand, constrain the holding hand's GLOBAL
# # pose (palm position + wrist rotation vs GT) on every frame, object given on
# # every frame and never predicted.
# RECIPES["waypoint_dense_hand"] = dict(
#     model=RECIPES["waypoint"]["model"],
#     cond=dict(waypoint_every=1, start_pose=True, start_pose_drop=0.2),
#     weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.0, w_hand=5.0, hand_rot=0.3, inpaint=True))
