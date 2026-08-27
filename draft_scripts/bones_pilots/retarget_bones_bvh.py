"""BONES SOMA-Uniform BVH -> HU_D04 重定向（试点）。

BVH 实测格式：120fps、厘米、Y-up、通道序 Xpos Ypos Zpos Zrot Yrot Xrot（欧拉
ZYX 内旋）。流程：解析+FK -> [T,J,3] -> 取 22 个 SMPL-X 约定关节 -> 米制 z-up
30fps -> 复用 retarget_amass_walk 的求解工人（占位物体 8m 外，纯身体）。

    python scripts/retarget_bones_bvh.py --bvh <path> [--bvh <path> ...]
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

SOMA2SMPLX = [  # SMPL-X demo_joints 顺序 -> SOMA 关节名
    ("Pelvis", "Hips"), ("L_Hip", "LeftLeg"), ("R_Hip", "RightLeg"),
    ("Spine1", "Spine1"), ("L_Knee", "LeftShin"), ("R_Knee", "RightShin"),
    ("Spine2", "Spine2"), ("L_Ankle", "LeftFoot"), ("R_Ankle", "RightFoot"),
    ("Spine3", "Chest"), ("L_Foot", "LeftToeBase"), ("R_Foot", "RightToeBase"),
    ("Neck", "Neck1"), ("L_Collar", "LeftShoulder"), ("R_Collar", "RightShoulder"),
    ("Head", "Head"), ("L_Shoulder", "LeftArm"), ("R_Shoulder", "RightArm"),
    ("L_Elbow", "LeftForeArm"), ("R_Elbow", "RightForeArm"),
    ("L_Wrist", "LeftHand"), ("R_Wrist", "RightHand"),
]


def parse_bvh(path):
    toks = open(path).read().split()
    i = 0
    names, parents, offsets, chans = [], [], [], []
    stack = []
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            names.append(toks[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            chans.append([])
            stack.append(len(names) - 1)
            i += 2
        elif t == "End":
            stack.append(-2)          # End Site 占位
            i += 2
        elif t == "OFFSET":
            if stack[-1] >= 0:
                offsets[stack[-1]] = [float(x) for x in toks[i + 1:i + 4]]
            i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1])
            chans[stack[-1]] = toks[i + 2:i + 2 + n]
            i += 2 + n
        elif t == "}":
            stack.pop()
            i += 1
        else:
            i += 1
    assert toks[i + 1] == "Frames:"
    T = int(toks[i + 2])
    ft = float(toks[i + 5])
    vals = np.array([float(x) for x in toks[i + 6:]], np.float64)
    width = sum(len(c) for c in chans)
    frames = vals[:T * width].reshape(T, width)
    return names, parents, np.array(offsets), chans, frames, ft


def fk_positions(names, parents, offsets, chans, frames):
    T = len(frames)
    J = len(names)
    pos = np.zeros((T, J, 3))
    rot = np.zeros((T, J, 3, 3))
    col = np.cumsum([0] + [len(c) for c in chans])
    for j in range(J):
        ch = chans[j]
        v = frames[:, col[j]:col[j + 1]]
        tr = offsets[j][None].repeat(T, 0).copy()
        Rl = np.tile(np.eye(3), (T, 1, 1))
        rk = [c for c in ch if c.endswith("rotation")]
        if rk:
            order = "".join(c[0].upper() for c in rk)      # e.g. ZYX
            idx = [ch.index(c) for c in rk]
            Rl = Rotation.from_euler(order, v[:, idx], degrees=True).as_matrix()
        pk = [c for c in ch if c.endswith("position")]
        if len(pk) == 3:
            # 位置通道是完整局部平移，【替代】OFFSET 而非叠加——加两遍会把
            # 骨盆抬到 1.9m（首跑实测），自检就是防这个的。
            axm = {"X": 0, "Y": 1, "Z": 2}
            tr = np.zeros((T, 3))
            for c in pk:
                tr[:, axm[c[0]]] = v[:, ch.index(c)]
        p = parents[j]
        if p == -1:
            pos[:, j] = tr
            rot[:, j] = Rl
        else:
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], tr)
            rot[:, j] = rot[:, p] @ Rl
    return pos


def bvh_to_j22(path, fps_out=30.0):
    names, parents, offsets, chans, frames, ft = parse_bvh(path)
    fps_in = 1.0 / ft
    step = int(round(fps_in / fps_out))
    frames = frames[::step]
    pos = fk_positions(names, parents, offsets, chans, frames) / 100.0   # cm->m
    pos = pos[:, :, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])             # y-up -> z-up
    ni = {n: k for k, n in enumerate(names)}
    J = np.stack([pos[:, ni[s]] for _, s in SOMA2SMPLX], 1)
    print(f"  {os.path.basename(path)}: {len(J)}f@30 骨盆z均值 {J[:,0,2].mean():.2f} "
          f"头z峰 {J[:,15,2].max():.2f} 脚z谷 {J[:,[10,11],2].min():.2f}")
    assert 0.6 < J[:, 0, 2].mean() < 1.3, "上轴/量纲不对"
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", action="append", required=True)
    ap.add_argument("--out-dir", default="data/hu_d04_tasks/t6_bones_pilot")
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    import retarget_amass_walk as rw
    rw._init_worker()
    from examples.robot_retarget import (_compute_q_init_base,
                                         extract_foot_sticking_sequence_velocity)
    from holosoma_retargeting.src.utils import preprocess_motion_data
    c, mc, tc = rw._W["constants"], rw._W["mc"], rw._W["tc"]

    for path in args.bvh:
        t0 = time.time()
        out_probe = os.path.join(out_dir, os.path.basename(path).replace(".bvh", "") + ".npz")
        if os.path.exists(out_probe):
            print(f"  skip {os.path.basename(path)}")
            continue
        J = bvh_to_j22(os.path.join(ROOT, path) if not os.path.isabs(path) else path)
        # 缩放不用头关节估身高：SOMA 的 Head 关节比 SMPL-X 低一截（实测把
        # 169cm 演员估成 151cm，机器人被迫踮脚 17cm）。改用骨盆自标定：
        # 机器人站立骨盆 0.90m（ik_pnp 标称）/ 演员站相骨盆高度（p90）。
        pelv = float(np.percentile(J[:, 0, 2], 90))
        scale = 0.90 / pelv
        # 踝目标下移到管线口径：AMASS 健康基线里站相踝 z=2.2cm，SOMA 的踝
        # 关节解剖位高 ~6cm，直接喂会让机器人提跟追踝（实测踮 7cm）。
        # 脚部目标整体校准到 AMASS 口径（求解器被验证过的统计位）：
        # 站相趾 z -> 1.8cm、踝 z -> 趾+0.4cm（缩放前值按 scale 折算）。
        toe = np.minimum(J[:, 10, 2], J[:, 11, 2])
        st = toe < np.percentile(toe, 30) + 0.01
        toe_med = float(np.median(toe[st]))
        d_toe = 0.018 / scale - toe_med
        J[:, [10, 11], 2] += d_toe
        ank_med = float(np.median(np.minimum(J[st, 7, 2], J[st, 8, 2])))
        d_ank = (toe_med + d_toe + 0.004 / scale) - ank_med
        J[:, [7, 8], 2] += d_ank
        print(f"  校准: 骨盆->scale {scale:.3f}; 趾 {d_toe*100:+.1f}cm 踝 {d_ank*100:+.1f}cm")

        # 站相帧窗 -> FootLock 硬钉（脚趾低且慢即站相；窗内接触点 z 钉在 0±2cm）
        def stance_windows(toe):
            zt = toe[:, 2]
            v = np.zeros(len(toe))
            v[1:] = np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1) * 30
            low = (zt < np.percentile(zt, 30) + 0.015) & (v < 0.35)
            wins, t = [], 0
            while t < len(low):
                if not low[t]:
                    t += 1
                    continue
                u = t
                while u < len(low) and low[u]:
                    u += 1
                if u - t >= 12:
                    wins.append((t + 3, u - 4))
                t = u
            return wins
        wl = stance_windows(J[:, 10]); wr = stance_windows(J[:, 11])
        print(f"  站相窗: L {len(wl)} 个 / R {len(wr)} 个")
        lp, lpd, ourdf = rw._W["setup_object_data"]("object_interaction", c, None,
                                                    scale, tc, augmentation=False)
        from holosoma_retargeting.config_types.retargeter import FootLockConfig
        # 硬地板（windows=None => 仅逐帧 z 下界，不约束步态）——默认竟是关的，
        # 校准把脚目标压低后没有它就往地下沉（实测 -4.7cm）。
        fl = FootLockConfig(enable=True)
        kw = rw._W["build_kwargs"](rw._W["RetargeterConfig"](foot_lock=fl), c, ourdf,
                                   "object_interaction")
        rt = rw._W["Retargeter"](**kw)
        op = np.tile(np.array([8., 8., 0.5, 0., 0., 0., 1.]), (len(J), 1))
        hj, op = preprocess_motion_data(J, rt, mc.toe_names, scale=scale,
                                        object_poses=op)[:2]
        hj = np.asarray(hj[0] if isinstance(hj, tuple) else hj)
        op = np.asarray(op)
        stick = extract_foot_sticking_sequence_velocity(hj, rt.demo_joints, mc.toe_names)
        qi = _compute_q_init_base("object_interaction", "smplx", hj, op, c, rt)
        out = os.path.join(out_dir,
                           os.path.basename(path).replace(".bvh", "") + ".npz")
        rt.retarget_motion(human_joint_motions=hj, object_poses=op,
                           object_poses_augmented=op,
                           object_points_local_demo=lpd, object_points_local=lp,
                           foot_sticking_sequences=stick, q_a_init=qi,
                           q_nominal_list=None, original=True, dest_res_path=out)
        print(f"  -> {out}  ({time.time()-t0:.0f}s)", flush=True)
    print("PILOT DONE")


if __name__ == "__main__":
    main()
