"""单手假箱试点:箱子刚性挂掌(掌面贴箱面按构造),合格帧 = 身前 + 不撞身体 + 高度带。

    python scripts/onehand_fakebox.py --npz x.npz --side right --size 0.16
"""
import argparse
import sys

import numpy as np
import torch
import mujoco
from scipy.spatial.transform import Rotation

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402

OFF = torch.tensor([0.0, 0.0, -0.058])
MJ = "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--side", default="right")
    ap.add_argument("--size", type=float, default=0.16)
    args = ap.parse_args()
    hb = 31 if args.side == "right" else 24
    palm_sign = 1.0 if args.side == "right" else -1.0
    z = np.load(args.npz, allow_pickle=True)
    qpos = np.asarray(z["qpos"], np.float64).copy()
    T = len(qpos)
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos, rot = fk.from_qpos(torch.as_tensor(qpos[:, :45], dtype=torch.float32))
    p_hc = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy().astype(np.float64)
    R_hc = rot[:, hb].numpy().astype(np.float64)
    s = args.size
    # 锚帧(取全程手最前伸帧)上把箱摆平:掌法线(±y 局部)对准箱面内法线
    yaw = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]
    fwd = (np.cos(yaw) * (p_hc[:, 0] - qpos[:, 0])
           + np.sin(yaw) * (p_hc[:, 1] - qpos[:, 1]))
    a0 = int(np.argmax(fwd))
    n_w = R_hc[a0] @ np.array([0.0, palm_sign, 0.0])       # 掌心法线(世界)
    yb = -n_w / np.linalg.norm(n_w)                        # 箱面内法线 = 掌法线反向...箱 y 轴
    zb = np.array([0.0, 0.0, 1.0]) - yb * yb[2]
    zb /= np.linalg.norm(zb)
    xb = np.cross(yb, zb)
    R_box0 = np.stack([xb, yb, zb], axis=1)
    R_rel = R_hc[a0].T @ R_box0                            # 箱在手系的固定姿态
    p_rel = R_hc[a0].T @ (n_w * (s / 2 + 0.005))           # 箱心在手系(掌外半宽)
    p_box = p_hc + np.einsum("tij,j->ti", R_hc, p_rel)
    R_box = R_hc @ R_rel
    q_box = Rotation.from_matrix(R_box).as_quat()[:, [3, 0, 1, 2]]
    qpos[:, 38:41] = p_box
    qpos[:, 41:45] = q_box

    # 碰撞判定:contype=1 的箱 vs 机器人(排除持箱臂腕/手)
    src = open(f"{MJ}/hu_d04_31dof_w_largebox.xml").read()
    src = src.replace('<mesh name="largebox_mesh" file="../../largebox/largebox.obj" scale="1 1 1" />', "")
    src = src.replace(
        '<geom name="largebox" type="mesh" mesh="largebox_mesh" contype="1" conaffinity="1" '
        'pos="0 0 0" quat="1 0 0 0" rgba="0.7 0.8 0.9 0.7" friction="0.9 0.5 0.5" '
        'solref="0.02 1" solimp="0.9 0.95 0.001" />',
        f'<geom name="fitbox" type="box" size="{s/2:.3f} {s/2:.3f} {s/2:.3f}" '
        f'contype="1" conaffinity="1" rgba="0.85 0.65 0.3 0.85" />')
    xml = f"{MJ}/hu_d04_31dof_w_fakebox1h.xml"
    open(xml, "w").write(src)
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    box_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fitbox")
    skip_bodies = set()
    for n in range(m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, n) or ""
        if f"{args.side}_wrist" in nm or f"{args.side}_hand" in nm or f"{args.side}_elbow" in nm:
            skip_bodies.add(n)
    hit = np.zeros(T, bool)
    for t in range(T):
        d.qpos[:45] = qpos[t, :45]
        mujoco.mj_forward(m, d)
        for c in range(d.ncon):
            g1, g2 = d.contact[c].geom1, d.contact[c].geom2
            if box_geom in (g1, g2):
                other = g2 if g1 == box_geom else g1
                ob = m.geom_bodyid[other]
                if ob != 0 and ob not in skip_bodies:
                    hit[t] = True
                    break
    # "离身"用径向距离(root xy 系):垂手 ~0.18m,侧/前伸够 0.3m+;
    # 纯前伸分量会误杀侧向取放(right_side 家族实测 71% 被枉杀)。
    radial = np.linalg.norm(p_box[:, :2] - qpos[:, :2], axis=1)
    ok = (radial > 0.22) & ~hit & (p_box[:, 2] > 0.3) & (p_box[:, 2] < 1.4)
    from scipy.ndimage import binary_closing
    ok = binary_closing(ok, structure=np.ones(5, bool))
    spans, t = [], 0
    while t < T:
        if not ok[t]:
            t += 1
            continue
        u = t
        while u < T and ok[u]:
            u += 1
        if u - t >= 15:
            spans.append((t, u))
        t = u
    print(f"合格帧 {ok.mean()*100:.0f}%  段: {[(round(a/30,2), round(b/30,2)) for a,b in spans]}")
    print(f"淘汰原因分布: 贴身 {(radial<=0.28).mean()*100:.0f}%  撞身体 {hit.mean()*100:.0f}%  "
          f"高度出带 {((p_box[:,2]<=0.3)|(p_box[:,2]>=1.4)).mean()*100:.0f}%")
    np.savez(args.npz.replace(".npz", "_fake1h.npz"), qpos=qpos.astype(np.float32),
             fps=np.float32(z["fps"]), object="fakebox1h",
             spans=np.array(spans, np.int32))
    print("->", args.npz.replace(".npz", "_fake1h.npz"), "\n->", xml)


if __name__ == "__main__":
    main()
