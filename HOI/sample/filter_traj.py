"""Post-filter a task_pass output: zero-phase Butterworth low-pass on the body (joint
angles, root position, root rotation), then the object is re-welded to the palm with
its frame-0 relative pose (the in-loop lock stays exact after filtering).

    python HOI/sample/filter_traj.py <in.npz> <out.npz> [--hz 4] [--order 2]

Frame 0 is kept exactly (the given start pose): the filtered-minus-original offset at
frame 0 is faded out over the first `--pin` frames. Prints before/after metrics.
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rt

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
from HOI.utils.fk import ForwardKinematics, HAND_BODIES, FOOT_BODIES as ANKLE_ROLL   # noqa: E402
from HOI.utils.paths import URDF                                       # noqa: E402
from retargeting.utils.fakebox import PALM_OFF                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--hz", type=float, default=4.0); ap.add_argument("--order", type=int, default=2)
ap.add_argument("--fps", type=float, default=30.0); ap.add_argument("--pin", type=int, default=8)
args = ap.parse_args()

z = dict(np.load(args.src, allow_pickle=True))
q = z["q_raw"].astype(np.float64); T = len(q)
hold = 0 if str(z.get("hold", "left")) == "left" else 1
b, a = butter(args.order, args.hz / (args.fps / 2))


def lp(x):
    return filtfilt(b, a, x, axis=0, padlen=min(3 * max(len(a), len(b)), T - 1))


def pin0(orig, filt):
    # keep frame 0 exactly: fade the frame-0 correction out over `pin` frames
    d = (orig[0] - filt[0])[None]
    w = np.clip(1.0 - np.arange(T) / max(args.pin, 1), 0.0, 1.0)[:, None]
    return filt + d * w


qf = q.copy()
qf[:, 7:38] = pin0(q[:, 7:38], lp(q[:, 7:38]))                       # joints
qf[:, 0:3] = pin0(q[:, 0:3], lp(q[:, 0:3]))                          # root position
R0 = Rt.from_quat(q[:, [4, 5, 6, 3]])                                # root rotation: filter the rotvec relative to frame 0
rv = (R0[0].inv() * R0).as_rotvec()
rvf = pin0(rv, lp(rv))
Rf = R0[0] * Rt.from_rotvec(rvf)
qf[:, 3:7] = Rf.as_quat()[:, [3, 0, 1, 2]]

fk = ForwardKinematics(URDF)


def palm_pose(qq):
    t = torch.as_tensor(qq, dtype=torch.float32)
    with torch.no_grad():
        pos, rot = fk(t[:, :3], t[:, 3:7], t[:, 7:38])
    wr = rot[:, HAND_BODIES[hold]].numpy().astype(np.float64)
    pp = (pos[:, HAND_BODIES[hold]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[hold]], PALM_OFF)).numpy().astype(np.float64)
    feet = pos[:, ANKLE_ROLL].numpy().astype(np.float64)
    return pp, wr, feet


# re-weld the object: frame-0 relative pose (object in palm frame) applied to the filtered palm
pp0, wr0, feet0 = palm_pose(q)
Rb0 = Rt.from_quat(q[0, [42, 43, 44, 41]]).as_matrix()
x_rel = wr0[0].T @ (q[0, 38:41] - pp0[0]); R_rel = wr0[0].T @ Rb0
ppf, wrf, feetf = palm_pose(qf)
qf[:, 38:41] = ppf + np.einsum("tij,j->ti", wrf, x_rel)
qf[:, 41:45] = Rt.from_matrix(np.einsum("tij,jk->tik", wrf, R_rel)).as_quat()[:, [3, 0, 1, 2]]


def metrics(qq, pp, wr, feet):
    jv = np.abs(np.diff(qq[:, 7:38], axis=0)) * args.fps; ja = np.abs(np.diff(jv, axis=0)) * args.fps
    Rp = Rt.from_quat(qq[:, [4, 5, 6, 3]]); pv = (Rp[:-1].inv() * Rp[1:]).magnitude() * args.fps * 57.3
    d = np.linalg.norm(pp - qq[:, 38:41], axis=1) * 100 - 4.5
    fd = np.linalg.norm(feet - feet[:1], axis=-1).max() * 100
    anchors = z["anchors"] if "anchors" in z else np.array([0, 29, 59, 89, T - 1])
    miss = np.linalg.norm(qq[anchors, 38:41] - z["task_obj"][anchors], axis=1) * 100 if "task_obj" in z else np.zeros(1)
    return (f"vel max {jv.max(1).max():4.1f} mean {jv.max(1).mean():3.1f} | acc max {ja.max(1).max():4.0f} mean {ja.max(1).mean():3.0f} | "
            f"pelvis rot vel p50 {np.median(pv):3.0f} max {pv.max():4.0f} | palm off-face max {d.max():4.1f} cm | feet drift {fd:4.1f} cm | waypoint miss max {miss.max():4.1f} cm")


print(f"[filter] {os.path.basename(os.path.dirname(args.src))}: butter order {args.order} @ {args.hz} Hz")
print("  before:", metrics(q, pp0, wr0, feet0))
print("  after :", metrics(qf, ppf, wrf, feetf))
z["q_raw"] = qf.astype(np.float32); z["q"] = qf.astype(np.float32); z["q_unfiltered"] = q.astype(np.float32)
os.makedirs(os.path.dirname(args.dst), exist_ok=True)
np.savez(args.dst, **z)
print(f"[filter] wrote {args.dst}")
