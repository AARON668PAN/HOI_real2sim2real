"""装箱三段式（试点）：重定向 qpos -> carry 段检测 -> 长方体位姿轨迹 -> 写回物体槽。

carry 判据（与 P0 语料体检同款,换到机器人手上）: 手距变化率 <6cm/s 且
双手相对速度 <0.35m/s,闭合 5 帧,段 >=15 帧。箱宽 = 段内手距中位（接触点即
箱面）。箱心 = 双手中点;y 轴 = 手对方向,z 轴 = 重力对齐;段外冻结在最近
段端位姿。输出 npz + 合身箱 MJCF。

    python scripts/boxfit.py --npz in.npz --tag crate270 [--depth 0.35 --height 0.28]
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.spatial.transform import Rotation

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402

HB = [24, 31]
OFF = torch.tensor([0.0, 0.0, -0.058])
MJ = ("holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--depth", type=float, default=0.35)
    ap.add_argument("--height", type=float, default=0.28)
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    qpos = np.asarray(z["qpos"], np.float64).copy()
    T = len(qpos)
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos, rot = fk.from_qpos(torch.as_tensor(qpos[:, :45], dtype=torch.float32))
        ph = (pos[:, HB] + torch.einsum("thij,j->thi", rot[:, HB], OFF)).numpy()
    L, R_ = ph[:, 0], ph[:, 1]
    gap = np.linalg.norm(L - R_, axis=1)
    vL = np.zeros_like(L); vL[1:] = np.diff(L, axis=0) * 30
    vR = np.zeros_like(R_); vR[1:] = np.diff(R_, axis=0) * 30
    vL = uniform_filter1d(vL, 5, axis=0); vR = uniform_filter1d(vR, 5, axis=0)
    dgap = np.abs(np.gradient(uniform_filter1d(gap, 5))) * 30
    comove = np.linalg.norm(vL - vR, axis=1)
    m = binary_closing((dgap < 0.06) & (comove < 0.35), structure=np.ones(5, bool))
    cmid = (L + R_) / 2
    yaw_all = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]
    fwd_all = (np.cos(yaw_all) * (cmid[:, 0] - qpos[:, 0])
               + np.sin(yaw_all) * (cmid[:, 1] - qpos[:, 1]))
    # 复合"在持姿态"门:前伸 >10cm(取放/远持)或 手高 >95cm(贴胸搬运,
    # 前伸量小)。单一前伸门曾误杀贴胸段,致箱子段间冻结再入时瞬移 63cm。
    holdish = (fwd_all > 0.10) | (cmid[:, 2] > 0.95)
    spans, t = [], 0
    while t < T:
        if not m[t]:
            t += 1
            continue
        u = t
        while u < T and m[u]:
            u += 1
        if u - t >= 10 and 0.10 < np.median(gap[t:u]) < 0.85:
            # 端箱必前伸：手心中点在根部 yaw 系前方 >15cm；垂手站立过不了这门
            if np.median(holdish[t:u].astype(float)) > 0.5:
                spans.append((t, u))
        t = u
    assert spans, "no carry span"
    ins = np.zeros(T, bool)
    for a, b in spans:
        ins[a:b] = True
    W = float(np.median(gap[ins]))
    # 第二遍:手距贴住 W 且前伸即为在持——剧烈段(起步/转弯)平台检测会掉线,
    # 但只要手没离开箱宽就是同一次持握;不焊合,段间冻结箱会在再入帧瞬移
    # (实测单帧 63cm)。
    m2 = binary_closing((np.abs(gap - W) < 0.035) & holdish,
                        structure=np.ones(15, bool))
    spans2, t = [], 0
    while t < T:
        if not m2[t]:
            t += 1
            continue
        u = t
        while u < T and m2[u]:
            u += 1
        if u - t >= 10:
            spans2.append((t, u))
        t = u
    if spans2:
        spans = spans2
        ins = np.zeros(T, bool)
        for a, b in spans:
            ins[a:b] = True
        W = float(np.median(gap[ins]))
    print(f"{args.tag}: carry 段 {[(round(a/30,2), round(b/30,2)) for a,b in spans]} "
          f"箱宽 {W*100:.1f}cm  段内 |gap-W| p95 {np.percentile(np.abs(gap[ins]-W),95)*100:.1f}cm")

    ctr = (L + R_) / 2
    yb = (R_ - L) / np.linalg.norm(R_ - L, axis=1, keepdims=True)
    zw = np.array([0.0, 0.0, 1.0])
    zb = zw[None] - (yb @ zw)[:, None] * yb
    zb /= np.linalg.norm(zb, axis=1, keepdims=True)
    xb = np.cross(yb, zb)
    Rm = np.stack([xb, yb, zb], axis=-1)
    quat = Rotation.from_matrix(Rm).as_quat()          # xyzw
    ctr = uniform_filter1d(ctr, 5, axis=0)
    # 段外冻结
    pose = np.concatenate([ctr, quat[:, [3, 0, 1, 2]]], axis=1)   # wxyz
    for i, (a, b) in enumerate(spans):
        if i == 0:
            pose[:a] = pose[a]
        if i == len(spans) - 1:
            pose[b:] = pose[b - 1]
        else:
            nxt = spans[i + 1][0]
            pose[b:nxt] = pose[b - 1]
    qpos[:, 38:45] = pose
    out = args.npz.replace(".npz", f"_box.npz")
    np.savez(out, qpos=qpos.astype(np.float32), fps=np.float32(z["fps"]),
             object=f"fitbox_{args.tag}")
    # 合身箱 XML
    src = open(f"{MJ}/hu_d04_31dof_w_largebox.xml").read()
    src = src.replace('<mesh name="largebox_mesh" file="../../largebox/largebox.obj" scale="1 1 1" />', "")
    src = src.replace(
        '<geom name="largebox" type="mesh" mesh="largebox_mesh" contype="1" conaffinity="1" '
        'pos="0 0 0" quat="1 0 0 0" rgba="0.7 0.8 0.9 0.7" friction="0.9 0.5 0.5" '
        'solref="0.02 1" solimp="0.9 0.95 0.001" />',
        f'<geom name="fitbox" type="box" size="{args.depth/2:.3f} {W/2:.3f} {args.height/2:.3f}" '
        f'contype="0" conaffinity="0" rgba="0.85 0.65 0.3 0.85" />')
    assert "fitbox" in src
    xml = f"{MJ}/hu_d04_31dof_w_fitbox_{args.tag}.xml"
    open(xml, "w").write(src)
    print("->", out, "\n->", xml)


if __name__ == "__main__":
    main()
