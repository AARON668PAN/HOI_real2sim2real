"""Constraint dashboard: 3D scene + three constraint plots, framed into an mp4.

Left: robot skeleton + largebox wireframe + ground + root_floor plane (red, 0.75 m).
Right: (1) pelvis height vs root_floor; (2) both feet contact-frame z vs floor;
(3) hip yaw (baseline vs anti-toe-out) vs the ±45° posture hard band.
One-shot, lives in draft_scripts/. Usage:
    python draft_scripts/vis_constraints.py <seq>   # reads experiments/drafts/omomo_retarget/
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(HOID, "retargeting")
OUT = os.path.join(HOID, "experiments/drafts/omomo_retarget")
ROOT_FLOOR = 0.75
HIP_YAW_LIM = 0.79


def body_chain(m):
    segs = []
    for b in range(2, m.nbody):                     # 0=world 1=root
        p = m.body_parentid[b]
        if p > 0:
            segs.append((p, b))
    return segs


def fk_all(m, d, qpos):
    T = len(qpos)
    xb = np.zeros((T, m.nbody, 3))
    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        xb[t] = d.xpos
    return xb


def named_qpos_idx(m, jname):
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert j >= 0, f"joint {jname} not found"
    return int(m.jnt_qposadr[j])


def main(seq):
    xml = os.path.join(PKG, "models/hu_d04/hu_d04_31dof_w_largebox.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    qa = {tag: np.load(f"{OUT}/{seq}__{tag}.npz")["qpos"] for tag in ("base", "noext")}
    T = len(qa["noext"])
    print(f"{seq}: {T} frames")
    iyL = named_qpos_idx(m, "left_hip_yaw_joint") if mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_yaw_joint") >= 0 else None
    # Name probe (fallback across naming conventions)
    def find_j(pat):
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if pat in n:
                return int(m.jnt_qposadr[j])
        raise KeyError(pat)
    iyL, iyR = find_j("left_hip_yaw"), find_j("right_hip_yaw")
    feet_bodies = [b for b in range(m.nbody)
                   if "ankle_roll" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
    segs = body_chain(m)
    xb = fk_all(m, d, qa["noext"])
    # largebox wireframe (bbox 8 corners)
    bv = trimesh.load(os.path.join(PKG, "models/largebox/largebox.obj"), force="mesh")
    lo, hi = bv.bounds
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    edges = [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]
    # Plot series
    pelv = {k: v[:, 2] for k, v in qa.items()}
    hipL = {k: v[:, iyL] for k, v in qa.items()}
    hipR = {k: v[:, iyR] for k, v in qa.items()}
    footz = xb[:, feet_bodies, 2]
    tt = np.arange(T) / 30.0
    ctr = (xb[:, 1:2, :].mean(1))
    r = 1.5
    frames_dir = f"/tmp/claude-1000/visf_{seq}"
    os.makedirs(frames_dir, exist_ok=True)
    for t in range(T):
        fig = plt.figure(figsize=(12.8, 6.4), dpi=75)
        gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.45)
        ax = fig.add_subplot(gs[:, 0], projection="3d")
        c = ctr[t]
        ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(0, 2*r*0.8)
        for p, b in segs:
            ax.plot(*zip(xb[t, p], xb[t, b]), c="#2b6cb0", lw=1.6)
        # root_floor red plane + ground grid
        gx, gy = np.meshgrid(np.linspace(c[0]-r, c[0]+r, 2), np.linspace(c[1]-r, c[1]+r, 2))
        ax.plot_surface(gx, gy, np.full_like(gx, ROOT_FLOOR), color="red", alpha=0.10)
        ax.plot_surface(gx, gy, np.zeros_like(gx), color="gray", alpha=0.15)
        ax.scatter(*qa["noext"][t, 0:3], c="red", s=30)          # pelvis
        q = qa["noext"][t]
        Rb = Rotation.from_quat(q[[42, 43, 44, 41]]).as_matrix()
        cw = (Rb @ corners.T).T + q[38:41]
        for e0, e1 in edges:
            ax.plot(*zip(cw[e0], cw[e1]), c="#d99a2b", lw=1.5)
        ax.set_title(f"{seq}  [anti-toe-out]  frame {t}/{T}", fontsize=10)
        ax.view_init(elev=14, azim=135)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        def cursor(a):
            a.axvline(tt[t], c="k", lw=0.8, alpha=0.6)
            a.tick_params(labelsize=7); a.legend(fontsize=6, loc="upper right")
        a1 = fig.add_subplot(gs[0, 1])
        a1.plot(tt, pelv["base"], c="#999", lw=1, label="base")
        a1.plot(tt, pelv["noext"], c="#2b6cb0", lw=1.2, label="anti-toe-out")
        a1.axhline(ROOT_FLOOR, c="red", lw=1, ls="--", label="root_floor 0.75")
        a1.set_title("pelvis height [m]", fontsize=8); cursor(a1)
        a2 = fig.add_subplot(gs[1, 1])
        for i in range(footz.shape[1]):
            a2.plot(tt, footz[:, i], lw=1, label=f"foot{i}")
        a2.axhline(0.0, c="red", lw=1, ls="--", label="floor z=0")
        a2.set_title("ankle-roll link z [m]", fontsize=8); cursor(a2)
        a3 = fig.add_subplot(gs[2, 1])
        a3.plot(tt, np.degrees(hipL["base"]), c="#bbb", lw=1, label="L base")
        a3.plot(tt, np.degrees(hipR["base"]), c="#999", lw=1, ls=":", label="R base")
        a3.plot(tt, np.degrees(hipL["noext"]), c="#2b6cb0", lw=1.2, label="L anti")
        a3.plot(tt, np.degrees(hipR["noext"]), c="#d99a2b", lw=1.2, ls=":", label="R anti")
        for s_ in (1, -1):
            a3.axhline(s_*np.degrees(HIP_YAW_LIM), c="red", lw=0.8, ls="--")
        a3.set_title("hip yaw [deg]  (+ = toe-out)", fontsize=8)
        a3.set_xlabel("t [s]", fontsize=7); cursor(a3)
        fig.savefig(f"{frames_dir}/{t:04d}.png")
        plt.close(fig)
    os.system(f"ffmpeg -y -loglevel error -framerate 30 -i {frames_dir}/%04d.png "
              f"-c:v libx264 -pix_fmt yuv420p -crf 26 {OUT}/{seq}__dashboard.mp4")
    # Acceptance numbers
    print(f"  pelvis min: base {pelv['base'].min():.3f}  anti {pelv['noext'].min():.3f}  (floor 0.75)")
    print(f"  foot z min: {footz.min():.4f} (floor 0)")
    for k in ("base", "noext"):
        hy = np.abs(np.concatenate([hipL[k], hipR[k]]))
        print(f"  |hip yaw| {k}: mean {np.degrees(hy.mean()):.1f}° p95 {np.degrees(np.percentile(hy,95)):.1f}°")


if __name__ == "__main__":
    main(sys.argv[1])
