import os
def frame0_clear(xml_path, q0, hold_side):
    """Geometric start-pose gate: the welded box must sit in FRONT of the
    body and clear of its axis at t=0. Contact-based checking is useless
    here -- the scene XMLs keep most robot geoms visual-only -- so this is
    a body-frame test: forward component > 0.10 m and horizontal distance
    from the root axis > 0.16 m ("behind the back" starts are exactly the
    box-through-thigh renders review caught)."""
    import numpy as np
    from scipy.spatial.transform import Rotation as _R
    root_xy = q0[0:2]
    yaw, pitch, roll = _R.from_quat([q0[4], q0[5], q0[6], q0[3]]).as_euler("zyx")
    rel = q0[38:40] - root_xy
    fwd = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
    # stance gate: shelf windows start mid-action (twisted low reaches);
    # demand an upright neutral stand -- root at standing height, torso
    # near-level -- so the task opens from a natural pose.
    upright = q0[2] > 0.82 and abs(pitch) < 0.18 and abs(roll) < 0.18
    return upright and fwd > 0.10 and np.linalg.norm(rel) > 0.16

