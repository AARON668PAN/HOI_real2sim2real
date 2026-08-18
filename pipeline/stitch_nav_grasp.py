"""把一段行走接到一段抓取上：导航 → 关键帧 → CoarseNet。

三处接缝，各有各的处理方式，而且顺序不能反：

  位置   刚性变换。平地行走对「平移 + 绕竖轴旋转」不变，所以整段平移过去不改变动作
         本身。只能钉一端 —— 变换只有 3 个自由度 —— 钉终点（抓取位置），起点跟着挪。
  姿势   条件化。不是让行走去命中某个姿势（那要同时约束落脚点和步态相位，很难），
         而是把行走自然收在的姿势告诉 CoarseNet 当起手姿势。这正是 --start-pose
         训出来的能力：硬覆盖一个没训过的模型，第 0 帧照做而第 1 帧差 187 度。
  速度   inertialize。位置和姿势都精确对上之后，只剩速度不连续，那是弹簧阻尼混合
         设计出来解决的问题。

重定向的漂移是这条链的精度下限：人骨盆对机器人 base_link，去掉常数偏置后中位
2.5 cm、p90 4.4、最大 11.7。刚性对齐消掉的是常数偏置，消不掉这一项。

    python scripts/stitch_nav_grasp.py --walk walk.npz --grasp grasp.npz --out joined.npz
"""

import argparse
import os

import numpy as np


def yaw_of(quat_wxyz):
    """绕竖轴的偏航角。"""
    w, x, y, z = quat_wxyz
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def align_end_to(walk_q, target_xy, target_yaw):
    """整段刚性变换，让最后一帧的根落在 target 上。返回变换后的 qpos。

    钉终点而不是起点: 终点决定机器人相对物体的位置，那是抓取成败的量；起点在部署时
    由规划器负责，把误差留在那里可以再规划一次，留在终点则直接变成抓空。
    """
    q = walk_q.copy()
    end_xy = q[-1, :2].copy()
    end_yaw = yaw_of(q[-1, 3:7])
    da = target_yaw - end_yaw
    R = rot_z(da)
    q[:, :3] = (q[:, :3] - np.r_[end_xy, 0.0]) @ R.T + np.r_[target_xy, 0.0]
    half = da / 2.0
    dq = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    for t in range(len(q)):
        q[t, 3:7] = quat_mul(dq, q[t, 3:7])
    return q


def land_on_pose(walk_q, target_q, frames=15):
    """把行走的尾部弯到精确落在 target_q 上。

    方向是「让行走去命中关键帧」，不是「让抓取从行走结束的地方开始」。后者更容易
    —— 一个 cond_mask 就够 —— 但抓取模型的起手姿势是学出来的一个有意义的预抓取姿态，
    让它从一个任意的行走中间姿势起步等于把它推到分布外。

    做法不是在采样时硬钉最后一帧：那条路在 v9d 上试过，模型照做那一帧，前一帧差
    46-61 度，接缝只是被挪了位置。这里改在【重定向之后的机器人空间】做，纯几何，
    不经过任何模型，所以不存在「模型没训过这种条件」的问题。

    姿势差沿尾部 `frames` 帧按 smoothstep 分摊：权重从 0 平滑升到 1，末帧精确为 1，
    而且首末两端的一阶导都是 0，所以既不会在混合区起点出现折角，也不会在末帧冲过头。

    代价是尾部那半秒不再是干净的行走 —— 脚会跟着姿势一起被拧。这个代价是可测的，
    量它的滑行比就知道，别假设它小。
    """
    q = walk_q.copy()
    k = min(frames, len(q) - 1)
    if k <= 0:
        return q
    d = target_q[7:] - q[-1, 7:]                 # 只弯关节，根位姿由刚性变换负责
    t = np.linspace(0.0, 1.0, k + 1)[1:]
    w = t * t * (3.0 - 2.0 * t)                  # smoothstep，两端导数为 0
    q[-k:, 7:] += np.outer(w, d)
    return q


def inertialize(prev, window, blend_frames=6, fps=30.0):
    """速度连续的混合。位置和姿势已经对齐，剩下的只有速度。

    临界阻尼的弹簧：偏移量从接缝处的速度差起步，指数衰减到零。半衰期取 blend/2 帧，
    所以 blend_frames 帧之后残留不到 3%。
    """
    out = window.copy()
    if len(prev) < 2 or len(window) < 2:
        return out
    dt = 1.0 / fps
    v_prev = (prev[-1] - prev[-2]) / dt
    v_next = (window[1] - window[0]) / dt
    dv = v_prev - v_next
    hl = max(blend_frames / 2.0, 1.0)
    y = 4.0 * np.log(2.0) / (hl / fps)          # 临界阻尼系数
    for t in range(min(blend_frames * 3, len(out))):
        s = t * dt
        out[t] += (dv * s) * np.exp(-y * s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", required=True, help="行走段 npz，含 qpos")
    ap.add_argument("--grasp", required=True, help="抓取段 npz，CoarseNet 的输出")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blend", type=int, default=6, help="速度混合的帧数")
    ap.add_argument("--land", type=int, default=15,
                    help="把行走尾部多少帧弯向抓取的起手姿势。0 表示不弯，"
                         "那样接缝由抓取模型的 --start-pose 负责。")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    w = dict(np.load(args.walk, allow_pickle=True))
    g = dict(np.load(args.grasp, allow_pickle=True))
    gq = g["qpos"][: int(g["seq_len"])] if "seq_len" in g else g["qpos"]
    wq = w["qpos"][: int(w["seq_len"])] if "seq_len" in w else w["qpos"]

    # 1. 位置: 把行走的末帧钉到抓取的首帧上
    wq = align_end_to(wq, gq[0, :2], yaw_of(gq[0, 3:7]))
    gap_xy = np.linalg.norm(wq[-1, :2] - gq[0, :2])

    # 2. 姿势: 只比【关节】。qpos 末尾 7 维是物体位姿，行走段那边是个远处的占位物体，
    #    把它算进来会报出 481 度这种数字 —— 那是 8 米的平移被当成角度，不是姿势不连续。
    njoint = gq.shape[1] - 7 - 7          # 45 = 7 根 + 31 关节 + 7 物体
    dpose = np.degrees(np.abs(wq[-1, 7:7 + njoint] - gq[0, 7:7 + njoint])).max()

    if args.land > 0:
        wq = land_on_pose(wq, gq[0], args.land)
        dpose_after = np.degrees(
            np.abs(wq[-1, 7:7 + njoint] - gq[0, 7:7 + njoint])).max()
    else:
        dpose_after = dpose

    # 3. 速度
    gq = inertialize(wq, gq, args.blend, args.fps)

    joined = np.concatenate([wq[:-1], gq], axis=0)
    out = dict(g)
    out["qpos"] = joined.astype(np.float32)
    out["seq_len"] = np.int32(len(joined))
    out["walk_frames"] = np.int32(len(wq) - 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez(args.out, **out)

    print(f"行走 {len(wq)} 帧 + 抓取 {len(gq)} 帧 = {len(joined)} 帧")
    print(f"  位置接缝  {gap_xy * 100:.2f} cm      （刚性变换，应为 0）")
    print(f"  姿势接缝  {dpose:.1f}° -> {dpose_after:.1f}°"
          f"   （尾部 {args.land} 帧弯过去）")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
