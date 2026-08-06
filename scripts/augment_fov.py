"""Move the object until the head camera can see it, instead of dropping the clip.

The first-frame FoV gate fails on 254 of 812 OMOMO segments, and measured, every single one
fails the same way: the object is too far BELOW the optical axis, never off to the side (0
clips fail on azimuth alone). The instinct is to raise the object -- and it is wrong. The
geometry says the opposite:

    camera height 1.44 m,  object centre 0.16 m  ->  camera 1.28 m above it
    horizontal distance   0.42 m                 ->  depression 71.8 deg
    optical axis pitches down 46.3 deg, half-FoV adds 21.2  ->  covers 67.5 deg

The robot is standing almost on top of the box. A head that can look 67 deg down cannot see
something 72 deg down, and the cure is distance, not height: the required horizontal distance
is a median 0.54 m, so the object needs pushing back a median 10 cm (p90 27 cm). All 254 land
inside the plan's 2 m budget -- the furthest needs 0.88 m.

Why a translation of the OBJECT does anything at all: a rigid translation applied to both
sides would move the robot with the object and change no relative geometry, FoV included. It
bites because the robot is pinned -- foot sticking holds planted feet in xy and the floor
bound holds z -- so the object moves and the robot largely does not, which is exactly the
lever `augment_object_poses` upstream uses, and why that function ramps its translation in
rather than applying it instantly.

Here the offset has to be present at frame 0, since frame 0 is what the gate tests, so it is
constant over the clip rather than ramped. The feet start planted where the human's were and
the robot reaches 10-30 cm further; `foot_ceiling` from the nominal solve is what stops it
from floating up to close the gap, the same guard the lift augmentation needs.
"""

import numpy as np

HFOV_HALF = 54.7 / 2
VFOV_HALF = 42.4 / 2
MAX_RANGE = 2.0


def _cam(model, data, cam_body, offset):
    R = data.xmat[cam_body].reshape(3, 3)
    return data.xpos[cam_body] + R @ offset, R


def fov_push(model, q_nominal, obj_xyz, cam_body, cam_offset, head_pitch_adr,
             head_pitch_range, margin_deg=3.0, max_range=MAX_RANGE):
    """Horizontal world offset that brings `obj_xyz[0]` inside the camera's cone at frame 0.

    Returns (dx, dy, reason). `reason` is None when a push was computed, or a string when
    none is needed or none is possible -- the caller should keep the clip unaugmented in the
    first case and gate it out in the second.

    The head is put at whichever end of its pitch range aims furthest down before measuring,
    so the distance asked for is the distance a fully-nodded head still needs. `margin_deg`
    buys a little slack against the object's own extent, which this treats as a point.
    """
    import mujoco

    data = mujoco.MjData(model)
    q = q_nominal[0].copy()
    best = None
    for v in head_pitch_range:
        q[head_pitch_adr] = v
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        cam, R = _cam(model, data, cam_body, cam_offset)
        axis_down = -np.degrees(np.arcsin(np.clip(R[:, 0][2], -1.0, 1.0)))
        if best is None or axis_down > best[0]:
            best = (axis_down, cam)
    axis_down, cam = best

    target = np.asarray(obj_xyz[0], dtype=float)
    dh = float(cam[2] - target[2])
    flat = (target - cam)[:2]
    r_h = float(np.linalg.norm(flat))
    if dh <= 0:
        return 0.0, 0.0, "物体不低于相机，俯角不是问题"

    cover = min(axis_down + VFOV_HALF - margin_deg, 89.0)
    need = dh / np.tan(np.radians(cover))
    if r_h >= need:
        return 0.0, 0.0, None if False else "首帧已在视场内"
    if need > max_range:
        return 0.0, 0.0 , f"需要 {need:.2f} m 超过 {max_range:.1f} m 预算"

    # Push straight out along the existing bearing: it changes distance without changing
    # azimuth, and azimuth was never the failing axis.
    u = flat / max(r_h, 1e-6)
    d = need - r_h
    return float(u[0] * d), float(u[1] * d), None


def push_object_poses(object_poses, dx, dy):
    """Constant horizontal offset on every frame. `object_poses` is [n, 7] quat + xyz."""
    out = object_poses.copy()
    out[:, -3] += dx
    out[:, -2] += dy
    return out
