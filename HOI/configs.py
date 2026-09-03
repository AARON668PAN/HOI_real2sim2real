"""Training recipe (adopted 2026-09-04): sparse POSITION-only waypoints.

The object POSITION is given at frame 0, every 30th frame and the last real
frame; the object ROTATION only at frame 0. Between waypoints the object path
and rotation are model output, and the whole body is generated. The given
entries are inpainted at training time (process.training_losses replaces them
before any loss) and re-imposed on every DDIM step at sampling, so the model
learns to PLAN the object between waypoints and INVENT a body consistent with an
object the sampler pins the same way. The hand stays on the object through
L_in_hand (training) and the in-loop lock term (sampling, process.guidance_loss).

Training data arrives carve-certified carry-only (retargeting.utils.carve); every
clip carries one object (the 8 cm cube, retargeting/scripts/cubify_carve.py).
"""

RECIPES = {
    "waypoint_pos": dict(
        model=dict(conditional=True, clip_dim=512, bps_dim=1024 * 3, bps_feat=256,
                   obj_ref_dim=6),
        cond=dict(waypoint_every=30, waypoint_rot=False, start_pose=True, start_pose_drop=0.2),
        # w_obj_pts prices the generated rotation in metres at the object's
        # extremities; w_in_hand ties that rotation (and position) to the palm.
        weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True),
    ),
}
# 2026-09-04, the user's ask: waypoints of random position and density (scattered
# frames, dense runs with gaps, strides, every frame, none -- cond._random_keyframes),
# and the END frame's object given with position AND rotation (a final attitude
# requirement): end position with p 0.7, its rotation with p 0.5 on top. Same model
# and weights as waypoint_pos.
RECIPES["waypoint_rand"] = dict(
    model=RECIPES["waypoint_pos"]["model"],
    cond=dict(waypoint_random=True, waypoint_rot=False, end_obj_p=0.7, end_rot_p=0.5,
              start_pose=True, start_pose_drop=0.2),
    weights=dict(w_fk=0.5, w_obj_pts=1.0, w_in_hand=0.5, inpaint=True))
