"""脚部压平后处理（grip-lock 的脚部版）：求解器输出 + 腿部最小 delta。

站相（趾接触点低且慢）时：heel/center/tip z -> 贴地、接触点 xy 钉在原位
（防滑硬目标）；其余帧只受偏离正则。变量 = 双腿 12 关节，其余冻结。

    python scripts/footflat.py --npz in.npz --out out.npz
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402
from manip.coarsenet.robots import SPEC                             # noqa: E402

FOOT_B = [6, 12]                                    # left/right ankle_roll_link
OFFS = torch.tensor([[-0.106, 0.0, -0.0625],
                     [0.0, 0.0, -0.0625],
                     [0.154, 0.0, -0.0625]])
jn = SPEC["joint_names"]
LEG = [jn.index(f"{s}_{p}_joint") for s in ("left", "right")
       for p in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                 "ankle_pitch", "ankle_roll")]
RNG = torch.deg2rad(torch.tensor(SPEC["joint_range_deg"], dtype=torch.float32))[LEG]


def contacts(pos, rot):
    """[T,2,3,3]: 每脚 3 个接触点世界坐标。"""
    a = pos[:, FOOT_B]                                   # [T,2,3]
    Ra = rot[:, FOOT_B]                                  # [T,2,3,3]
    return a[:, :, None] + torch.einsum("tfij,kj->tfki", Ra, OFFS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    qpos = torch.as_tensor(np.asarray(z["qpos"], np.float32))
    T = len(qpos)
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos0, rot0 = fk.from_qpos(qpos)
        c0 = contacts(pos0, rot0)                        # [T,2,3,3]
    tipz = c0[:, :, 2, 2]
    v = torch.zeros(T, 2)
    v[1:] = (c0[1:, :, 2, :2] - c0[:-1, :, 2, :2]).norm(dim=-1) * 30
    stance = (tipz < 0.02) & (v < 0.25)                  # [T,2]
    print(f"站相帧比 L {stance[:,0].float().mean():.2f} R {stance[:,1].float().mean():.2f}")

    j_gen = qpos[:, 7:38].clone()
    q_leg = j_gen[:, LEG].clone().requires_grad_(True)
    root_p, root_q = qpos[:, :3], qpos[:, 3:7]
    xy0 = c0[..., :2].detach()
    opt = torch.optim.Adam([q_leg], lr=1e-2)
    W = stance.float()[:, :, None]                       # [T,2,1]
    for i in range(400):
        opt.zero_grad()
        joints = j_gen.clone()
        joints[:, LEG] = q_leg
        pos, rot = fk.forward(root_p, root_q, joints)
        c = contacts(pos, rot)
        e_z = (W * c[..., 2].clamp_min(0.0).pow(2)).sum() * 2000
        e_pen = c[..., 2].clamp_max(0.0).pow(2).sum() * 2000
        e_xy = (W[..., None] * (c[..., :2] - xy0).pow(2)).sum() * 2000
        dev = (q_leg - j_gen[:, LEG]).pow(2).sum() * 1.0
        smo = (q_leg[1:] - q_leg[:-1]).pow(2).sum() * 30
        loss = e_z + e_pen + e_xy + dev + smo
        loss.backward()
        opt.step()
        with torch.no_grad():
            q_leg.clamp_(RNG[:, 0], RNG[:, 1])
    with torch.no_grad():
        joints = j_gen.clone()
        joints[:, LEG] = q_leg
        pos, rot = fk.forward(root_p, root_q, joints)
        c = contacts(pos, rot)
        heel = c[:, :, 0, 2]; tip = c[:, :, 2, 2]
        st = stance
        print(f"修后: 站相 heel-tip p50 "
              f"{np.median((heel-tip)[st].numpy())*100:.1f}cm  heel p50 "
              f"{np.median(heel[st].numpy())*100:.1f}cm  "
              f"腿 delta p95 {torch.rad2deg((q_leg - j_gen[:, LEG]).abs()).quantile(0.95):.1f}°")
        out = qpos.clone()
        out[:, 7:38] = joints
        np.savez(args.out, qpos=out.numpy(), fps=np.float32(z["fps"]),
                 object="largebox")
    print("FOOTFLAT DONE ->", args.out)


if __name__ == "__main__":
    main()
