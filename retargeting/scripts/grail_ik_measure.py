"""GRAIL grasp-IK measurement: palm->target, palm normal, slab/hull penetration, speed, smoothness, elbow swivel, wrist bend.
usage (cwd = HOID/): MUJOCO_GL=disable python retargeting/scripts/grail_ik_measure.py <solve.npz>   (needs <solve>_meta.json beside it)"""
import numpy as np, sys, json, mujoco, torch
from scipy.spatial.transform import Rotation
import os
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID); os.chdir(HOID)
from retargeting.utils.hand_ik import _hand_collision_geoms, _object_geom_id, _hand_penetration
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
import importlib.util
spec = importlib.util.spec_from_file_location("pilot", os.path.join(HOID, "retargeting/scripts/grail_ik_pilot.py")); pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)
npz = sys.argv[1]; z = np.load(npz); q = np.asarray(z["qpos"], float); tg = z["ik_target"]; face = z["ik_face"]
meta = json.load(open(npz[:-4] + "_meta.json")); a, b = meta["window"]; half = 0.5 * np.asarray(meta["dims"]); xml = f"retargeting/models/hu_d04/hu_d04_31dof_w_{meta['proxy']}.xml"; PROXY = meta["proxy"]; print("lock (face axis, sign, finger axis, sign):", face.tolist())
fk = ForwardKinematics(URDF)
with torch.no_grad(): pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
pos, rot = pos.numpy(), rot.numpy(); palm = pos[:, 31] + np.einsum("tij,j->ti", rot[:, 31], [0, 0, -0.115])
err = np.linalg.norm(palm - tg, axis=1) * 100
print("palm->target (cm):", " ".join(f"{t}:{err[t]:.1f}" for t in range(a-12, b, 8) if not np.isnan(err[t])))
print(f"in-window palm->target: median {np.nanmedian(err[a:b]):.2f} p90 {np.nanpercentile(err[a:b], 90):.2f} max {np.nanmax(err[a:b]):.2f}")
bR = Rotation.from_quat(q[:, [42, 43, 44, 41]]).as_matrix(); ax, sg, fax, fsg = int(face[0]), face[1], int(face[2]), face[3]
n = rot[:, 31] @ np.array([0, 1.0, 0]); n_des = -np.einsum("tij,j->ti", bR, sg * np.eye(3)[ax]); ang = np.degrees(np.arccos(np.clip((n * n_des).sum(1), -1, 1)))
f = rot[:, 31] @ np.array([0, 0, -1.0]); f_des = np.einsum("tij,j->ti", bR, fsg * np.eye(3)[fax]); fang = np.degrees(np.arccos(np.clip((f * f_des).sum(1), -1, 1)))
print(f"palm normal vs locked face: median {np.median(ang[a:b]):.0f} deg (p90 {np.percentile(ang[a:b],90):.0f}) | finger dir vs box long axis: median {np.median(fang[a:b]):.0f} deg")
loc = np.einsum("tji,tj->ti", bR, palm - q[:, 38:41]); out = np.abs(loc) - half; sd = np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(1), 0)
print(f"palm POINT -> box surface: median {np.median(sd[a:b])*100:.2f} cm p90 {np.percentile(sd[a:b],90)*100:.2f}  (palm surface is 1.7 cm in front of the point)")
m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m); gids = _hand_collision_geoms(m, "right"); obj = _object_geom_id(m, PROXY)
pm, sg_ = pilot.build_pen_model(xml, pilot.PALM_Z); pd = mujoco.MjData(pm); pobj = _object_geom_id(pm, PROXY)
hull, slab = [], []
for t in range(len(q)):
    d.qpos[:] = q[t]; mujoco.mj_forward(m, d); hull.append(_hand_penetration(m, d, gids, obj, 0.0) * 100)
    pd.qpos[:] = q[t]; mujoco.mj_forward(pm, pd); slab.append(_hand_penetration(pm, pd, sg_["right"], pobj, 0.0) * 100)
hull, slab = np.array(hull), np.array(slab); dq = np.abs(np.diff(q[:, 7:], axis=0)).max(1) * 30
print(f"penetration: palm/finger slabs max {slab.max():.2f} cm | whole-hand hull (thumb incl.) max {hull.max():.2f} cm median in-window {np.median(hull[a:b]):.2f}")
print(f"max joint speed {dq.max():.2f} rad/s at t={dq.argmax()} | in-window max {dq[a:b].max():.2f} | ramp frames max {dq[max(a-12,0):a].max():.2f}")
sh = pos[:, 25]; print(f"reach: shoulder->target median {np.nanmedian(np.linalg.norm(tg - sh, axis=1)[a:b])*100:.1f} cm, max {np.nanmax(np.linalg.norm(tg - sh, axis=1)[a:b])*100:.1f} | shoulder->palm median {np.median(np.linalg.norm(palm - sh, axis=1)[a:b])*100:.1f} (arm ~58)")
# ---- smoothness & grasp-pose drift ----
acc = np.abs(np.diff(q[:, 31:38], n=2, axis=0)).max(1) * 900; q0_ = np.asarray(z["qpos_pre_ik"], float); acc0 = np.abs(np.diff(q0_[:, 31:38], n=2, axis=0)).max(1) * 900
dq_ = np.diff(q[a:b, 31:38], axis=0); flips = ((dq_[1:] * dq_[:-1]) < 0).sum(0)
Rrel = np.einsum("tji,tjk->tik", bR, rot[:, 31])
dang = [np.degrees(np.linalg.norm(Rotation.from_matrix(Rrel[t - 1].T @ Rrel[t]).as_rotvec())) for t in range(a + 1, b)]
drift = [np.degrees(np.linalg.norm(Rotation.from_matrix(Rrel[a].T @ Rrel[t]).as_rotvec())) for t in range(a, b)]
print(f"smoothness: arm |acc| in-window median {np.median(acc[a:b-2]):.0f} p90 {np.percentile(acc[a:b-2],90):.0f} max {acc[a:b-2].max():.0f} rad/s² (SQP p90 {np.percentile(acc0[a:b-2],90):.0f}) | velocity sign flips/joint: {flips.tolist()}")
print(f"grasp pose: hand-vs-box rotation per frame median {np.median(dang):.2f}° p90 {np.percentile(dang,90):.2f}° | drift from t={a}: {[round(drift[t-a]) for t in (a+36, (a+b)//2, b-40, b-1)]}° at a+36/mid/b-40/b-1")
# ---- rotation target residual / box rotation / joint limits ----
if "ik_rot_target" in z.files:
    Rt = z["ik_rot_target"]; ga = [np.degrees(np.linalg.norm(Rotation.from_matrix(rot[t, 31].T @ Rt[t]).as_rotvec())) for t in range(a, b)]
    boxrot = [np.degrees(np.linalg.norm(Rotation.from_matrix(bR[a].T @ bR[t]).as_rotvec())) for t in range(a, b)]
    lo_ = np.array([-2.79, -3.23, -1.57, -2.44, -0.78, -1.57, -1.57]); hi_ = np.array([2.79, 0.09, 3.4, 1.57, 2.36, 1.57, 1.57])
    atb = ((q[a:b, 31:38] - lo_ < 0.02) | (hi_ - q[a:b, 31:38] < 0.02)).sum(0)
    print(f"rotation: hand vs R_target geodesic median {np.median(ga):.0f}° p90 {np.percentile(ga,90):.0f}° | box rotation since t={a}: {[round(boxrot[t-a]) for t in (a+36,(a+b)//2,b-40,b-1)]}° | frames at joint limit per arm joint: {atb.tolist()}")
# ---- elbow swivel ----
def _sw(S, E, P):
    d = P - S; d /= np.linalg.norm(d); C = S + np.dot(E - S, d) * d; u = E - C; u /= (np.linalg.norm(u) + 1e-9)
    dn = np.array([0, 0, -1.0]); dn = dn - np.dot(dn, d) * d; dn /= (np.linalg.norm(dn) + 1e-9); return np.degrees(np.arccos(np.clip(np.dot(u, dn), -1, 1)))
sw = np.array([_sw(pos[t, 25], pos[t, 28], palm[t]) for t in range(len(q))])
print(f"elbow swivel from straight-down (0 = hanging, 90 = out, 180 = up): in-window median {np.median(sw[a:b]):.0f}° p90 {np.percentile(sw[a:b],90):.0f}° | at a/a+36/mid/b-40/b-1: {[round(sw[t]) for t in (a,a+36,(a+b)//2,b-40,b-1)]}")
# ---- wrist bend ----
fore = pos[:, 31] - pos[:, 28]; fore /= np.linalg.norm(fore, axis=1, keepdims=True); fing = np.einsum("tij,j->ti", rot[:, 31], [0, 0, -1.0])
wb = np.degrees(np.arccos(np.clip((fore * fing).sum(1), -1, 1)))
print(f"wrist bend (forearm vs fingers): in-window median {np.median(wb[a:b]):.0f}° p90 {np.percentile(wb[a:b],90):.0f}° max {wb[a:b].max():.0f}° | at a/a+36/mid/b-40/b-1: {[round(wb[t]) for t in (a,a+36,(a+b)//2,b-40,b-1)]} | wrist yaw/pitch at limit frames: {int((np.abs(q[a:b,35]+0.78)<0.02).sum())}/{int((np.abs(np.abs(q[a:b,36])-1.57)<0.02).sum())}")
