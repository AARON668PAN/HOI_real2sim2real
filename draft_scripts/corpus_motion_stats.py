"""What object motions (relative to the body) do the carve corpora contain? Per 120-frame window (stride 30):
root travel, object displacement in the per-frame root frame (x fwd, y left, z up), box tilt, chest-front coverage."""
import glob, sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
def rel_obj(q):
    R = Rot.from_quat(q[:, [4, 5, 6, 3]]).as_matrix(); yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0]); c, s = np.cos(yaw), np.sin(yaw)
    d = q[:, 38:41] - q[:, 0:3]; return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
def tilt(q): return np.degrees(np.arccos(np.abs(Rot.from_quat(q[:, [42, 43, 44, 41]]).as_matrix()[:, 2, :]).max(1)))
for name, pat in [("OMOMO", "data/processed/carry/omomo/*/*.npz"), ("BONES", "data/processed/carry/bones/*/*.npz"), ("GRAIL", "data/processed/carry/grail/*/*.npz")]:
    fs = sorted(glob.glob(pat)); W, S = 120, 30; rows = []; lev = []; chest = []; rz = []
    for f in fs:
        q = np.load(f)["qpos"].astype(float); T = len(q)
        if T < 30: continue
        r = rel_obj(q); tl = tilt(q); lev.append((tl < 10).mean()); chest.append(((r[:, 0] > 0.2) & (r[:, 0] < 0.6) & (r[:, 2] > 0.1) & (r[:, 2] < 0.5) & (np.abs(r[:, 1]) < 0.35)).mean()); rz.append(np.median(r[:, 2]))
        for t0 in range(0, max(T - W, 0) + 1, S):
            w = slice(t0, min(t0 + W, T)); travel = np.linalg.norm(q[w][-1, :2] - q[w][0, :2]); dr = r[w][-1] - r[w][0]
            yawturn = abs(np.degrees(np.unwrap(np.arctan2(Rot.from_quat(q[w][:, [4,5,6,3]]).as_matrix()[:, 1, 0], Rot.from_quat(q[w][:, [4,5,6,3]]).as_matrix()[:, 0, 0]))[-1] - np.unwrap(np.arctan2(Rot.from_quat(q[w][:, [4,5,6,3]]).as_matrix()[:, 1, 0], Rot.from_quat(q[w][:, [4,5,6,3]]).as_matrix()[:, 0, 0]))[0]))
            rows.append((travel, dr[0], dr[1], dr[2], yawturn, np.abs(np.diff(r[w][:, 1])).sum()))
    A = np.array(rows); inplace = A[:, 0] < 0.15
    lat = np.abs(A[:, 2]) >= 0.20; vert = np.abs(A[:, 3]) >= 0.20; fwd = np.abs(A[:, 1]) >= 0.20
    print(f"{name}: {len(fs)} clips, {len(A)} windows(120f) | root travel med {np.median(A[:,0]):.2f} m, in-place(<0.15 m) {inplace.mean()*100:.0f}% | body-relative object move >=20 cm: lateral {lat.mean()*100:.1f}% (in-place & lateral {(lat&inplace).mean()*100:.1f}%), vertical {vert.mean()*100:.1f}%, forward {fwd.mean()*100:.1f}% | in-place & no turn(<20°) & lateral>=20cm: {(lat&inplace&(A[:,4]<20)).mean()*100:.1f}%")
    print(f"        box tilt<10° frames: {np.mean(lev)*100:.0f}% of clips' frames (median clip {np.median(lev)*100:.0f}%) | chest-front hold frames (x 0.2–0.6, z +0.1–0.5, |y|<0.35): {np.mean(chest)*100:.0f}% | object height rel pelvis med {np.median(rz):+.2f} m")
