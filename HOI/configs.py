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
