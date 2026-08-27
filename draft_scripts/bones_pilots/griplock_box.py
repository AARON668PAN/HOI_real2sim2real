"""箱版 grip-lock:掌贴箱面、零穿透、箱系抓点全程固定(=不换位不滑移)。

carry 段 = 箱子在动的帧(装箱阶段段外冻结,天然可辨)。锚帧解每手 SE3:
贴面(掌点落在其侧面 ±0.5cm)+ 面内含边距 + 掌向锥(物心方向)+ 不穿透 +
最小偏离;此后 T*(箱系)刚性随动。手臂 [T,14] 联合 IK,段内追目标、
全程偏离正则+平滑,段外自然回原。

    python scripts/griplock_box.py --npz x_box.npz --depth 0.38 --height 0.30
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402
from manip.coarsenet.robots import SPEC                             # noqa: E402

HB = [24, 31]
OFF = torch.tensor([0.0, 0.0, -0.058])
V_LOCAL = {0: torch.tensor([0.0, -0.26, -0.96]), 1: torch.tensor([0.0, 0.26, -0.96])}
for k in V_LOCAL:
    V_LOCAL[k] = V_LOCAL[k] / V_LOCAL[k].norm()
PROXY = torch.tensor([[0, 0, 0], [0, 0, -0.04], [0, 0, -0.08],
                      [0.03, 0, -0.04], [-0.03, 0, -0.04]], dtype=torch.float32)
jn = SPEC["joint_names"]
ARM = [jn.index(f"{s}_{p}_joint") for s in ("left", "right")
       for p in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_yaw", "wrist_pitch", "wrist_roll")]
RNG = torch.deg2rad(torch.tensor(SPEC["joint_range_deg"], dtype=torch.float32))[ARM]

def qmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
        torch.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
        torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], -2)

def aa_mat(aa):
    th = aa.norm() + 1e-9
    k = aa / th
    K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return torch.eye(3) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--depth", type=float, required=True)
    ap.add_argument("--height", type=float, required=True)
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    qpos = torch.as_tensor(np.asarray(z["qpos"], np.float32))
    T = len(qpos)
    p_obj, q_obj = qpos[:, 38:41], qpos[:, 41:45]
    R_obj = qmat(q_obj)
    mv = torch.zeros(T)
    mv[1:] = (p_obj[1:] - p_obj[:-1]).norm(dim=-1) * 30
    carry = mv > 0.01
    spans, t = [], 0
    while t < T:
        if not carry[t]:
            t += 1; continue
        u = t
        while u < T and carry[u]:
            u += 1
        if u - t >= 8:
            spans.append((t, u))
        t = u
    print("carry 段:", [(round(a/30,2), round(b/30,2)) for a, b in spans])
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos0, rot0 = fk.from_qpos(qpos)
    hw = lambda pos, rot: (pos[:, HB] + torch.einsum("thij,j->thi", rot[:, HB], OFF),
                           rot[:, HB])
    p_gen, R_gen = hw(pos0, rot0)
    hx, hy, hz = args.depth / 2, None, args.height / 2

    # 箱宽从 XML 同源:直接量锚帧两手 y 差
    a0 = spans[0][0]
    ply = (R_obj[a0].T @ (p_gen[a0, 0] - p_obj[a0]))[1]
    pry = (R_obj[a0].T @ (p_gen[a0, 1] - p_obj[a0]))[1]
    hy = float((pry - ply) / 2)
    print(f"锚帧手距/2 = {hy*100:.1f}cm(=箱半宽)")

    def sd(pb):                                        # 箱系点 -> 有符号距离(负在内)
        d = torch.stack([pb[..., 0].abs() - hx, pb[..., 1].abs() - hy,
                         pb[..., 2].abs() - hz], -1)
        return d.max(-1).values

    Tstar = []
    for h in (0, 1):
        sgn = -1.0 if h == 0 else 1.0
        t3 = torch.zeros(3, requires_grad=True)
        a3 = (torch.randn(3) * 1e-2).requires_grad_(True)
        opt = torch.optim.Adam([t3, a3], lr=1e-2)
        p0, R0 = p_gen[a0, h], R_gen[a0, h]
        for i in range(300):
            opt.zero_grad()
            Rh = aa_mat(a3) @ R0
            ph = p0 + t3
            pb = R_obj[a0].T @ (ph - p_obj[a0])
            face = (pb[1] - sgn * (hy + 0.005)).pow(2) * 800       # 掌点贴自己那面
            edge = (torch.relu(pb[0].abs() - (hx - 0.03)).pow(2)
                    + torch.relu(pb[2].abs() - (hz - 0.03)).pow(2)) * 400
            pw = ph[None] + (Rh @ PROXY.T).T
            s = sd((pw - p_obj[a0]) @ R_obj[a0])
            pen = torch.relu(0.002 - s).pow(2).sum() * 1e4
            # 掌心法线(右+y/左-y 局部)对准该面【内】法线——宽箱侧握的正确朝向判据
            palm_n = Rh @ torch.tensor([0.0, 1.0 if h == 1 else -1.0, 0.0])
            nf_in = R_obj[a0] @ torch.tensor([0.0, -sgn, 0.0])
            cone = (1 - torch.dot(palm_n, nf_in)) * 6.0
            dev = t3.pow(2).sum() * 30 + a3.pow(2).sum() * 3
            (face + edge + pen + cone + dev).backward()
            opt.step()
        with torch.no_grad():
            Rh = aa_mat(a3) @ R0
            ph = p0 + t3
            pb = R_obj[a0].T @ (ph - p_obj[a0])
            palm_n = Rh @ torch.tensor([0.0, 1.0 if h == 1 else -1.0, 0.0])
            nf_in = R_obj[a0] @ torch.tensor([0.0, -sgn, 0.0])
            ang = torch.rad2deg(torch.arccos(torch.clamp(torch.dot(palm_n, nf_in), -1, 1)))
            print(f"  锚[{'LR'[h]}] Δp={t3.norm()*100:.1f}cm 掌点y={pb[1]*100:+.1f}cm "
                  f"(面±{hy*100:.1f}) 锥角={ang:.0f}°")
            Tstar.append(((R_obj[a0].T @ (ph - p_obj[a0])).clone(),
                          (R_obj[a0].T @ Rh).clone()))

    p_tgt = torch.stack([p_obj + torch.einsum("tij,j->ti", R_obj, Tstar[h][0])
                         for h in (0, 1)], 1)
    R_tgt = torch.stack([R_obj @ Tstar[h][1] for h in (0, 1)], 1)
    W = torch.zeros(T, 2, 1)
    for a, b in spans:
        W[a:b] = 1.0

    j_gen = qpos[:, 7:38].clone()
    q_arm = j_gen[:, ARM].clone().requires_grad_(True)
    opt = torch.optim.Adam([q_arm], lr=2e-2)
    for i in range(600):
        opt.zero_grad()
        joints = j_gen.clone()
        joints[:, ARM] = q_arm
        pos, rot = fk.forward(qpos[:, :3], qpos[:, 3:7], joints)
        ph, Rh = hw(pos, rot)
        e_p = (W * (ph - p_tgt).pow(2)).sum() * 800
        e_r = (W[..., None] * (Rh - R_tgt).pow(2)).sum() * 10
        dev = (q_arm - j_gen[:, ARM]).pow(2).sum() * 0.5
        smo = (q_arm[1:] - q_arm[:-1]).pow(2).sum() * 20
        (e_p + e_r + dev + smo).backward()
        opt.step()
        with torch.no_grad():
            q_arm.clamp_(RNG[:, 0], RNG[:, 1])
    with torch.no_grad():
        joints = j_gen.clone()
        joints[:, ARM] = q_arm
        pos, rot = fk.forward(qpos[:, :3], qpos[:, 3:7], joints)
        ph, Rh = hw(pos, rot)
        ins = W[:, 0, 0] > 0
        def rep(tag, p, Rm):
            pb = torch.einsum("tij,thj->thi", R_obj.transpose(1, 2), p - p_obj[:, None])
            drift = (pb - torch.stack([Tstar[0][0], Tstar[1][0]])[None]).norm(dim=-1)
            pw = p[:, :, None] + torch.einsum("thij,kj->thki", Rm, PROXY)
            po = torch.einsum("tij,thkj->thki", R_obj.transpose(1, 2),
                              pw - p_obj[:, None, None])
            s = sd(po)
            print(f"{tag}: 段内穿透 max {(-(s[ins].min())*100).clamp_min(0):.2f}cm  "
                  f"箱系抓点漂移 max {drift[ins].max()*100:.1f}cm")
        rep("BEFORE", p_gen, R_gen)
        rep("AFTER ", ph, Rh)
        dq = torch.rad2deg((q_arm - j_gen[:, ARM]).abs())
        print(f"手臂 delta p50/p95 {dq.median():.1f}/{dq.quantile(0.95):.1f}°  "
              f"逐帧跳变 max {torch.rad2deg((q_arm[1:]-q_arm[:-1]).abs().max()):.1f}°"
              f"(原 {torch.rad2deg((j_gen[1:, ARM]-j_gen[:-1, ARM]).abs().max()):.1f}°)")
        out = qpos.clone()
        out[:, 7:38] = joints
        np.savez(args.npz.replace("_box.npz", "_boxlock.npz"),
                 qpos=out.numpy(), fps=np.float32(z["fps"]), object=str(z["object"]))
    print("BOXLOCK DONE")

if __name__ == "__main__":
    main()
