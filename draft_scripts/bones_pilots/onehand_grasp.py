"""单手假箱 v3:ik_pnp 原版抓握几何 + 手臂 IK(手被解进标准抓握系)。

grasp_frame:指轴(-z)沿"机器人->箱"水平接近向,掌心(±y)侧对,指尖下倾 25°;
hand_pos_for 逆关系放箱(沿指向半宽 + 8.5cm 语料间隙)。carry 段内手臂 IK 把腕
转进该系(位置目标 = 原手路径平滑,delta 集中在腕);段外原样,±6 帧权重坡道。

    python scripts/onehand_grasp.py --npz <retarget npz> --span c0 c1 --side right
"""
import argparse
import sys

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402
from manip.coarsenet.robots import SPEC                             # noqa: E402

OFF = torch.tensor([0.0, 0.0, -0.058])
V_LOCAL = {"right": np.array([0.0, 0.26, -0.96]),
           "left": np.array([0.0, -0.26, -0.96])}
CLEARANCE = 0.085
GRIP_PITCH = 25.0
SX, SY, SZ = 0.18, 0.12, 0.10
HE = np.array([SX / 2, SY / 2, SZ / 2])
jn = SPEC["joint_names"]


def grasp_frame(approach_xy, side):
    a = np.array([approach_xy[0], approach_xy[1], 0.0])
    a /= np.linalg.norm(a) + 1e-9
    up = np.array([0.0, 0.0, 1.0])
    z_h = -a
    y_h = np.cross(up, a) if side == "right" else np.cross(a, up)
    x_h = np.cross(y_h, z_h)
    Rh = np.stack([x_h, y_h, z_h], axis=1)
    th = np.deg2rad(GRIP_PITCH)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0],
                   [-np.sin(th), 0, np.cos(th)]])
    return Rh @ Ry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--span", type=int, nargs=2, required=True)
    ap.add_argument("--side", default="right")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    c0, c1 = args.span
    hb = 31 if args.side == "right" else 24
    ARM = [jn.index(f"{args.side}_{p}_joint") for p in
           ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
            "wrist_yaw", "wrist_pitch", "wrist_roll")]
    RNG = torch.deg2rad(torch.tensor(SPEC["joint_range_deg"], dtype=torch.float32))[ARM]
    z = np.load(args.npz, allow_pickle=True)
    qpos = np.asarray(z["qpos"], np.float64).copy()
    T = len(qpos)
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos, rot = fk.from_qpos(torch.as_tensor(qpos[:, :45].astype(np.float32)))
    ph = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy()
    ph_s = uniform_filter1d(ph, 5, axis=0)
    a0 = (c0 + c1) // 2
    appr = ph_s[a0, :2] - qpos[a0, :2]
    Rg = grasp_frame(appr, args.side)
    v = V_LOCAL[args.side] / np.linalg.norm(V_LOCAL[args.side])
    half_along = float(np.abs(HE @ np.abs(Rg[:, 2])))
    d = half_along + CLEARANCE
    # 箱轨迹:锚帧按逆关系摆箱,段内随平滑手路径平移;姿态 = 水平、锚帧定死
    c_anchor = ph_s[a0] + Rg @ (v * d)
    c_box = c_anchor[None] + (ph_s - ph_s[a0][None])
    xb = Rg[:, 2] * -1.0
    xb = np.array([xb[0], xb[1], 0.0]); xb /= np.linalg.norm(xb) + 1e-9
    zb = np.array([0.0, 0.0, 1.0]); yb = np.cross(zb, xb)
    R_box = np.stack([xb, yb, zb], 1)
    q_box = Rotation.from_matrix(R_box).as_quat()[[3, 0, 1, 2]]
    pose = np.zeros((T, 7))
    pose[:, :3] = c_box
    pose[:, 3:] = q_box
    pose[:c0] = pose[c0]
    pose[c1:] = pose[c1 - 1]
    qpos[:, 38:45] = pose

    # 手目标:与箱刚性(位置 = 箱心 - Rg v d,姿态 = Rg),段外无目标
    p_tgt = torch.as_tensor((c_box - (Rg @ (v * d))[None]).astype(np.float32))
    R_tgt = torch.as_tensor(np.repeat(Rg[None], T, 0).astype(np.float32))
    W = torch.zeros(T)
    W[c0:c1] = 1.0
    for k in range(6):                                   # 边缘坡道
        if c0 - 1 - k >= 0:
            W[c0 - 1 - k] = max(W[c0 - 1 - k], (5 - k) / 6)
        if c1 + k < T:
            W[c1 + k] = max(W[c1 + k], (5 - k) / 6)
    j_gen = torch.as_tensor(qpos[:, 7:38].astype(np.float32))
    q_arm = j_gen[:, ARM].clone().requires_grad_(True)
    root_p = torch.as_tensor(qpos[:, :3].astype(np.float32))
    root_q = torch.as_tensor(qpos[:, 3:7].astype(np.float32))
    opt = torch.optim.Adam([q_arm], lr=2e-2)
    for i in range(500):
        opt.zero_grad()
        joints = j_gen.clone()
        joints[:, ARM] = q_arm
        pos2, rot2 = fk.forward(root_p, root_q, joints)
        ph2 = pos2[:, hb] + torch.einsum("tij,j->ti", rot2[:, hb], OFF)
        e_p = (W[:, None] * (ph2 - p_tgt).pow(2)).sum() * 800
        e_r = (W[:, None, None] * (rot2[:, hb] - R_tgt).pow(2)).sum() * 30
        dev = (q_arm - j_gen[:, ARM]).pow(2).sum() * 0.4
        smo = (q_arm[1:] - q_arm[:-1]).pow(2).sum() * 25
        (e_p + e_r + dev + smo).backward()
        opt.step()
        with torch.no_grad():
            q_arm.clamp_(RNG[:, 0], RNG[:, 1])
    with torch.no_grad():
        joints = j_gen.clone()
        joints[:, ARM] = q_arm
        pos2, rot2 = fk.forward(root_p, root_q, joints)
        ph2 = (pos2[:, hb] + torch.einsum("tij,j->ti", rot2[:, hb], OFF)).numpy()
        ins = slice(c0, c1)
        perr = np.linalg.norm(ph2[ins] - p_tgt.numpy()[ins], axis=1) * 1000
        Rerr = np.degrees(np.arccos(np.clip(
            (np.einsum("tij,ij->t", rot2[:, hb].numpy()[ins], Rg) - 1) / 2, -1, 1)))
        dq = torch.rad2deg((q_arm - j_gen[:, ARM]).abs())
        print(f"段内: 位置残差 med {np.median(perr):.0f}mm  朝向差 med {np.median(Rerr):.0f}°"
              f"  手臂 delta p50/p95 {dq.median():.1f}/{dq.quantile(0.95):.1f}°"
              f"  跳变 max {torch.rad2deg((q_arm[1:]-q_arm[:-1]).abs().max()):.1f}°")
        out = qpos.copy()
        out[:, 7:38] = joints.numpy()
        np.savez(args.out, qpos=out.astype(np.float32), fps=np.float32(30),
                 object="fakebox1h", spans=np.array([[c0, c1]], np.int32))
    print("->", args.out)


if __name__ == "__main__":
    main()
