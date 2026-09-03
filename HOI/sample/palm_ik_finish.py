"""Finish a task_pass output with an arm-IK ramp that turns the holding palm to a demanded
direction over the last frames, the box welded to the palm and its centre kept on the
model's object path (the waypoints stay met).

    python HOI/sample/palm_ik_finish.py <in.npz> <out.npz> [--normal 0,0,-1] [--frames 40]

Over the last `--frames` frames the target palm rotation is slerped (smoothstep) from the
model's own wrist rotation to the one whose palm normal is `--normal` (minimal rotation),
and the palm position is placed so the box centre stays where the model put it. The 7
arm joints of the holding side are re-solved by Adam against that target (position,
orientation, joint limits, smoothness, small deviation from the model); other joints and
the root are untouched. Prints before/after metrics.
"""
import argparse
import os
import sys

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rt

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from HOI.utils.fk import ForwardKinematics, HAND_BODIES, JOINT_NAMES   # noqa: E402
from HOI.utils.paths import URDF                                       # noqa: E402
from retargeting.utils.fakebox import PALM_OFF                         # noqa: E402
from hoid_common import XML_DIR                                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--normal", default="0,0,-1", help="demanded palm normal at the last frame (world)")
ap.add_argument("--frames", type=int, default=40, help="length of the ramp (frames)")
ap.add_argument("--iters", type=int, default=400); ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--fps", type=float, default=30.0)
args = ap.parse_args()

z = dict(np.load(args.src, allow_pickle=True))
q = z["q_raw"].astype(np.float32); T = len(q)
hold = 0 if str(z.get("hold", "left")) == "left" else 1
hb = HAND_BODIES[hold]; psign = -1.0 if hold == 0 else 1.0
ARM = list(range(17, 24)) if hold == 0 else list(range(24, 31))
n_tgt = np.array([float(v) for v in args.normal.split(",")]); n_tgt /= np.linalg.norm(n_tgt)

fk = ForwardKinematics(URDF)
PALM = PALM_OFF.clone()
nvec = torch.zeros(3); nvec[1] = psign


def palm(qq):
    t = torch.as_tensor(qq, dtype=torch.float32)
    with torch.no_grad():
        pos, rot = fk(t[:, :3], t[:, 3:7], t[:, 7:38])
    wr = rot[:, hb]
    return (pos[:, hb] + torch.einsum("tij,j->ti", wr, PALM)).numpy(), wr.numpy()


# frame-0 relative pose of the box in the palm frame (the lock the sampler kept)
pp0, wr0 = palm(q)
Rb0 = Rt.from_quat(q[0, [42, 43, 44, 41]]).as_matrix()
x_rel = wr0[0].T @ (q[0, 38:41] - pp0[0]); R_rel = wr0[0].T @ Rb0

# target wrist rotation per frame: minimal rotation taking the model's palm normal to n_tgt,
# scaled by a smoothstep ramp over the last `frames` frames
K = min(args.frames, T - 1); s = np.zeros(T)
u = np.clip((np.arange(T) - (T - 1 - K)) / K, 0.0, 1.0); s = u * u * (3 - 2 * u)
R_tgt = wr0.copy()
for t in range(T):
    if s[t] <= 0:
        continue
    n = wr0[t] @ np.array([0.0, psign, 0.0])
    ax = np.cross(n, n_tgt); sn = np.linalg.norm(ax); c = float(np.clip(n @ n_tgt, -1, 1))
    if sn < 1e-6:
        continue
    R_tgt[t] = Rt.from_rotvec(ax / sn * np.arctan2(sn, c) * s[t]).as_matrix() @ wr0[t]
# palm position that keeps the box centre on the model's object path
p_tgt = q[:, 38:41] - np.einsum("tij,j->ti", R_tgt, x_rel)

# joint limits of the arm from the MuJoCo file
mdl = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, f"hu_d04_31dof_w_{z.get('obj', 'fakebox_cube')}.xml"))
lo = torch.tensor([mdl.jnt_range[mdl.joint(JOINT_NAMES[j]).id][0] for j in ARM], dtype=torch.float32)
hi = torch.tensor([mdl.jnt_range[mdl.joint(JOINT_NAMES[j]).id][1] for j in ARM], dtype=torch.float32)

qt = torch.as_tensor(q); root_p, root_q, j0 = qt[:, :3], qt[:, 3:7], qt[:, 7:38]
idx = torch.tensor(ARM); gate = torch.as_tensor(s > 0)
delta = torch.zeros(T, len(ARM), requires_grad=True)
opt = torch.optim.Adam([delta], lr=args.lr)
Rt_t = torch.as_tensor(R_tgt, dtype=torch.float32); pt_t = torch.as_tensor(p_tgt, dtype=torch.float32)
w_t = torch.as_tensor(s, dtype=torch.float32)
for it in range(args.iters):
    jj = j0.index_copy(1, idx, j0[:, idx] + delta)
    pos, rot = fk(root_p, root_q, jj)
    wr = rot[:, hb]; pp = pos[:, hb] + torch.einsum("tij,j->ti", wr, PALM)
    l_pos = ((pp - pt_t) ** 2).sum(-1)[gate].mean() * 100.0
    # geodesic-ish orientation error: 1 - cos(angle) via the trace of R_tgt^T R
    tr = torch.einsum("tji,tji->t", Rt_t, wr)
    l_ori = ((3.0 - tr) / 2.0)[gate].mean() * 5.0
    qa = jj[:, idx]
    l_lim = (torch.relu(lo - qa) ** 2 + torch.relu(qa - hi) ** 2).sum(-1).mean() * 100.0
    l_reg = 0.5 * ((delta ** 2).sum(-1) * (1.0 - w_t)).mean() + 0.01 * (delta ** 2).mean()
    l_sm = 20.0 * ((delta[1:] - delta[:-1]) ** 2).mean()
    loss = l_pos + l_ori + l_lim + l_reg + l_sm
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        delta[~gate] = 0.0
with torch.no_grad():
    jj = j0.index_copy(1, idx, j0[:, idx] + delta)
qf = q.copy(); qf[:, 7:38] = jj.numpy()
qf[:, 7:38][:, ARM] = np.clip(qf[:, 7:38][:, ARM], lo.numpy(), hi.numpy())

# re-weld the box to the new palm
ppf, wrf = palm(qf)
qf[:, 38:41] = ppf + np.einsum("tij,j->ti", wrf, x_rel)
qf[:, 41:45] = Rt.from_matrix(np.einsum("tij,jk->tik", wrf, R_rel)).as_quat()[:, [3, 0, 1, 2]]


def report(tag, qq, pp, wr):
    n_end = wr[-1] @ np.array([0.0, psign, 0.0])
    ang = np.degrees(np.arccos(np.clip(n_end @ n_tgt, -1, 1)))
    anchors = z["anchors"] if "anchors" in z else np.array([0, 29, 59, 89, T - 1])
    miss = np.linalg.norm(qq[anchors, 38:41] - z["task_obj"][anchors], axis=1) * 100
    jv = np.abs(np.diff(qq[:, 7:38], axis=0)) * args.fps; ja = np.abs(np.diff(jv, axis=0)) * args.fps
    d = np.linalg.norm(pp - qq[:, 38:41], axis=1) * 100 - 4.5
    qa = qq[:, 7:38][:, ARM]; at_lim = int(((qa <= lo.numpy() + 1e-3) | (qa >= hi.numpy() - 1e-3)).any(1).sum())
    print(f"  {tag}: end palm normal {np.round(n_end, 2)} ({ang:4.1f} deg off) | waypoint miss max {miss.max():4.1f} cm | "
          f"palm off-face max {d.max():4.1f} cm | vel max {jv.max():4.1f} | acc max {ja.max():4.0f} | arm frames at limit {at_lim}")


print(f"[palm_ik] {os.path.basename(os.path.dirname(args.src))}: normal {n_tgt} over last {K} frames")
report("before", q, pp0, wr0)
report("after ", qf, ppf, wrf)
z["q_raw"] = qf; z["q"] = qf; z["q_before_ik"] = q
os.makedirs(os.path.dirname(args.dst) or ".", exist_ok=True)
np.savez(args.dst, **z)
print(f"[palm_ik] wrote {args.dst}")
