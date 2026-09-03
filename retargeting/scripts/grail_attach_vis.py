"""Human-side attach_hand before/after render (matplotlib). usage: python retargeting/scripts/grail_attach_vis.py <seq> <out.png>"""
import numpy as np, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
import os
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID); os.chdir(HOID)
from retargeting.loaders import grail
seq = sys.argv[1]; out = sys.argv[2]
d0 = grail.load(seq, 1.613, hand_point="palm"); d1 = grail.load(seq, 1.613, hand_point="palm", attach_hand_to_object=True)
J0, J1, op, info = d0["human_joints"], d1["human_joints"], d1["obj_pose"], d1["attach"]
name, dims, c_local = grail.proxy_box(grail.read_raw(seq)); half = dims / 2
Rm = Rotation.from_quat(op[:, [1, 2, 3, 0]]).as_matrix(); tb = op[:, 4:7] + np.einsum("tij,j->ti", Rm, c_local)
par = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
mask = info["mask"]; tgt = info["target"]
def dist_face(P, t):
    loc = Rm[t].T @ (P - tb[t]); o = np.abs(loc) - half; return np.linalg.norm(np.maximum(o, 0)) + min(o.max(), 0)
frames = [85, 97, 133, 169, 205, 235]
fig = plt.figure(figsize=(4.2 * len(frames), 9))
for k, t in enumerate(frames):
    for row, (elev, az_off, ttl) in enumerate([(12, 0, "side"), (60, 90, "top-ish")]):
        ax = fig.add_subplot(2, len(frames), row * len(frames) + k + 1, projection="3d")
        for J, c, lw, lab in ((J0, "0.55", 1.2, "original"), (J1, "tab:blue", 2.0, "attached")):
            for j, pj in enumerate(par):
                if pj >= 0: ax.plot(*zip(J[t, j], J[t, pj]), c=c, lw=lw)
            ax.scatter(*J[t, 21], c=c, s=30)
        C = (Rm[t] @ corners.T).T + tb[t]
        for i, j in edges: ax.plot(*zip(C[i], C[j]), c="orange", lw=1.5)
        if not np.isnan(tgt[t]).any(): ax.scatter(*tgt[t], c="magenta", s=40)
        fwd = tb[t] - J0[t, 0]; az = np.degrees(np.arctan2(fwd[1], fwd[0])) + 90 + az_off
        ax.view_init(elev=elev, azim=az); ctr = tb[t]; r = 0.55
        ax.set_xlim(ctr[0] - r, ctr[0] + r); ax.set_ylim(ctr[1] - r, ctr[1] + r); ax.set_zlim(ctr[2] - r, ctr[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        if row == 0: ax.set_title(f"t={t} {'CONTACT' if mask[t] else 'off'}\npalm->box surface: orig {dist_face(J0[t,21],t)*100:.1f} cm -> new {dist_face(J1[t,21],t)*100:.1f} cm", fontsize=9)
        else: ax.set_title(ttl, fontsize=8)
fig.suptitle(f"{seq}: human palm attached to the object face (grey=original SMPL-X J22, blue=corrected, orange=proxy box, magenta=palm target)  face {info['face']} palm moved {info['palm_move_cm']:.1f} cm", fontsize=10)
plt.tight_layout(); plt.savefig(out, dpi=80); print("wrote", out)
# numbers
a = int(np.flatnonzero(mask)[0]); L1_0 = np.linalg.norm(J0[:, 19] - J0[:, 17], axis=1); L1_1 = np.linalg.norm(J1[:, 19] - J1[:, 17], axis=1); L2_0 = np.linalg.norm(J0[:, 21] - J0[:, 19], axis=1); L2_1 = np.linalg.norm(J1[:, 21] - J1[:, 19], axis=1)
sd0 = np.array([dist_face(J0[t, 21], t) for t in range(len(J0))]) * 100; sd1 = np.array([dist_face(J1[t, 21], t) for t in range(len(J1))]) * 100
acc0 = np.abs(np.diff(J0[:, [19, 21]], n=2, axis=0)).max((1, 2)) * 900; acc1 = np.abs(np.diff(J1[:, [19, 21]], n=2, axis=0)).max((1, 2)) * 900
print(f"palm->box surface (contact frames) median: orig {np.median(sd0[mask]):.1f} cm -> new {np.median(sd1[mask]):.1f} cm (p90 {np.percentile(sd1[mask],90):.1f}) | target = surface + {(grail.PALM_SURF+grail.ATTACH_GAP)*100:.1f} cm")
print(f"bone lengths kept: upper arm max|Δ| {np.abs(L1_1-L1_0).max()*100:.2f} cm, forearm {np.abs(L2_1-L2_0).max()*100:.2f} cm | elbow moved median {np.median(np.linalg.norm(J1[mask,19]-J0[mask,19],axis=1))*100:.1f} cm | reach_med {info['reach_med']:.2f} clamped {info['clamped']}")
print(f"human elbow/palm accel p90 (m/s²): orig {np.percentile(acc0,90):.1f} -> new {np.percentile(acc1,90):.1f}; max new {acc1.max():.1f} at t={acc1.argmax()}")
