"""把导航模型生成的 SMPL 行走写成 omomo_source 那种 .pt，好走已有的重定向路径。

为什么绕这一圈：重定向有三条任务分支，我们跑过 21,964 次的只有 object_interaction +
smplh + .pt 这一条。robot_only 分支在这台机器上从未跑过，试下来 QP 里出 NaN；
object_interaction 配 smplx 格式又只认 .pt。与其调试没走过的分支，不如把数据写成
已知能用的形状。

.pt 的布局（见 holosoma src/utils.py:load_intermimic_data）：

    data[:, 162 : 162+52*3]   52 个关节，smplh 顺序
    data[:, 318:325]          物体位姿，前 3 平移，后 4 四元数且是 [qx,qy,qz,qw]

其余列不被这条路径读取，填零即可。

手指没有数据 —— 导航模型只输出身体 22 个关节。它们被放在同侧腕关节上：这段动作里
没有抓取，手指不参与任何约束，而留 0 会让它们落在世界原点，把交互网格拉得很奇怪。

    python scripts/nav_walk_to_pt.py --npz navi_official.npz --out walk.pt
"""

import argparse
import os

import numpy as np
import torch

# smplx 的 22 个（= SMPL 前 22 个）→ smplh 的 52 个。
SMPLX_TO_SMPLH = {
    "Pelvis": 0, "L_Hip": 1, "L_Knee": 4, "L_Ankle": 7, "L_Toe": 10,
    "R_Hip": 2, "R_Knee": 5, "R_Ankle": 8, "R_Toe": 11,
    "Torso": 3, "Spine": 6, "Chest": 9, "Neck": 12, "Head": 15,
    "L_Thorax": 13, "L_Shoulder": 16, "L_Elbow": 18, "L_Wrist": 20,
    "R_Thorax": 14, "R_Shoulder": 17, "R_Elbow": 19, "R_Wrist": 21,
}
SMPLH = ["Pelvis", "L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle",
         "R_Toe", "Torso", "Spine", "Chest", "Neck", "Head", "L_Thorax", "L_Shoulder",
         "L_Elbow", "L_Wrist",
         "L_Index1", "L_Index2", "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3",
         "L_Pinky1", "L_Pinky2", "L_Pinky3", "L_Ring1", "L_Ring2", "L_Ring3",
         "L_Thumb1", "L_Thumb2", "L_Thumb3",
         "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist",
         "R_Index1", "R_Index2", "R_Index3", "R_Middle1", "R_Middle2", "R_Middle3",
         "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1", "R_Ring2", "R_Ring3",
         "R_Thumb1", "R_Thumb2", "R_Thumb3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="导航输出，含 jnts (T,24,3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--obj-xyz", nargs=3, type=float, default=[8.0, 8.0, 0.5],
                    help="占位物体的位置。放远处，让它不参与任何约束。")
    args = ap.parse_args()

    J = np.load(args.npz)["jnts"][:, :22, :].astype(np.float32)   # SMPL 前 22 = smplx 顺序
    T = len(J)
    out = np.zeros((T, 52, 3), dtype=np.float32)
    for k, name in enumerate(SMPLH):
        if name in SMPLX_TO_SMPLH:
            out[:, k] = J[:, SMPLX_TO_SMPLH[name]]
        else:                                    # 手指跟着同侧手腕
            out[:, k] = J[:, SMPLX_TO_SMPLH["L_Wrist" if name.startswith("L_") else "R_Wrist"]]

    d = np.zeros((T, 591), dtype=np.float32)
    d[:, 162:162 + 52 * 3] = out.reshape(T, -1)
    d[:, 318:321] = np.asarray(args.obj_xyz, dtype=np.float32)
    d[:, 321:325] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)   # [qx,qy,qz,qw]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    torch.save(torch.from_numpy(d), args.out)
    print(f"{T} 帧  骨盆高 {np.median(out[:, 0, 2]):.3f} m  "
          f"水平位移 {np.linalg.norm(out[-1, 0, :2] - out[0, 0, :2]):.2f} m")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
