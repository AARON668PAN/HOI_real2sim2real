"""Metrics of task_pass outputs (the sampled q): hand-object lock, box attitude, waist,
root drift, smoothness. One line per run.
    python HOI/sample/traj_metrics.py <anchor_eval/tag> <run> [<run> ...]
"""
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rt

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
from HOI.utils.fk import ForwardKinematics, HAND_BODIES   # noqa: E402
from HOI.utils.paths import URDF                          # noqa: E402
from retargeting.utils.fakebox import PALM_OFF            # noqa: E402

fk = ForwardKinematics(URDF)
tag = sys.argv[1]
for g in sys.argv[2:]:
    z = np.load(os.path.join(tag, g, "task_pass_fakebox_cube.npz"), allow_pickle=True)
    qn = z["q_raw"]; hs = 0 if str(z["hold"]) == "left" else 1
    q = torch.as_tensor(qn, dtype=torch.float32)
    with torch.no_grad():
        pos, rot = fk(q[:, :3], q[:, 3:7], q[:, 7:38])
    wr = rot[:, HAND_BODIES[hs]].numpy()
    palm = (pos[:, HAND_BODIES[hs]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[hs]], PALM_OFF)).numpy()
    d = np.linalg.norm(palm - qn[:, 38:41], axis=1) * 100 - 4.5                 # palm to the 8 cm cube's face (+ offset)
    anchors = [int(a) for a in z["anchors"]]
    miss = np.linalg.norm(qn[anchors, 38:41] - z["task_obj"][anchors], axis=1) * 100
    Rb = Rt.from_quat(qn[:, [42, 43, 44, 41]]).as_matrix()
    end_err = ""
    if "task_rot_world" in z.files and bool(z["end_rot"]):
        e = Rt.from_matrix(z["task_rot_world"][-1].T @ Rb[-1]).magnitude() * 57.3
        end_err = f"end attitude err {e:4.1f} deg | "
    xl = np.einsum("tj,tjm->tm", qn[:, 38:41] - palm, wr); rrel = np.einsum("tji,tjk->tik", wr, Rb)
    dpos = np.linalg.norm(xl - xl[0], axis=1) * 100
    drot = Rt.from_matrix(np.einsum("ji,tjk->tik", rrel[0], rrel)).magnitude() * 57.3
    tilt = np.degrees(np.arccos(np.abs(Rb[:, 2, :]).max(1)))
    w = np.abs(qn[:, 19:22]).mean(0) * 57.3                                   # waist yaw / roll / pitch
    root = np.linalg.norm(qn[:, :2] - qn[0, :2], axis=1).max() * 100
    jv = np.abs(np.diff(qn[:, 7:38], axis=0)) * 30; ja = np.abs(np.diff(jv, axis=0)) * 30
    Rp = Rt.from_quat(qn[:, [4, 5, 6, 3]]); pv = (Rp[:-1].inv() * Rp[1:]).magnitude() * 30 * 57.3
    print(f"{g:12s} waypoint miss max {miss.max():4.1f} cm | {end_err}palm off-face p50 {np.median(d):4.1f} max {d.max():4.1f} cm | "
          f"box-in-palm drift pos {dpos.max():4.1f} cm rot {drot.max():4.1f} deg | box tilt p50 {np.median(tilt):3.0f} max {tilt.max():3.0f} deg | "
          f"waist y/r/p {w[0]:3.0f}/{w[1]:3.0f}/{w[2]:3.0f} deg | root drift {root:4.1f} cm | "
          f"joint vel max {jv.max(1).max():4.1f} mean {jv.max(1).mean():3.1f} | acc max {ja.max(1).max():4.0f} mean {ja.max(1).mean():3.0f} | "
          f"pelvis rot vel p50 {np.median(pv):3.0f} max {pv.max():4.0f} deg/s")
