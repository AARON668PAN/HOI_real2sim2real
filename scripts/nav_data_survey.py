"""训练集里够不够训一个导航模型 —— 按窗口统计，不是按片段。

问题很具体：t3/t4 名字里有 walk，但那是"抱着箱子走"。导航要的是【空手走过去】。
好在这些片段本身包含接近段：抓之前的那几秒手是空的。所以该数的不是片段，是窗口。

按 dataset.py 的枚举方式切窗口（stride = window//4，短于 min_len 的丢掉），
每个窗口量四件事：

    净位移      根的 xy 首尾直线距离 —— 导航的射程
    空手        整窗 CONTACT 都低于 0.5
    转向        航向累计变化 —— 只会直走的模型没法绕过障碍
    有步态      至少一只脚离地过 —— 排除"站着不动"和"整段贴地滑"

    python scripts/nav_data_survey.py --data-folder hoifhli_release/data/hu_d04_v7
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def yaw_of(quat):
    """MuJoCo wxyz -> 航向角。"""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default="hoifhli_release/data/hu_d04_v7")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    with open(os.path.join(args.data_folder, "train_g1_omomo_seq.p"), "rb") as f:
        data = pickle.load(f)
    print(f"{len(data)} 条片段")

    rows = []
    for entry in data.values():
        q = entry["qpos"]
        c = entry.get("contact")
        feet = entry.get("feet_contact")
        n = len(q)
        for s in range(0, n, args.window // 4):
            e = min(s + args.window, n)
            if e - s < args.min_len:
                continue
            xy = q[s:e, :2]
            disp = float(np.linalg.norm(xy[-1] - xy[0]))
            yaw = np.unwrap(yaw_of(q[s:e, 3:7]))
            dyaw = float(np.degrees(abs(yaw[-1] - yaw[0])))
            empty = bool(c is None or (c[s:e] < 0.5).all())
            # 有步态：不是每一帧四个接触点都贴地。全贴地要么是站着，要么是滑行。
            gait = bool(feet is not None and (feet[s:e] < 0.5).any())
            rows.append((disp, dyaw, empty, gait, e - s))

    a = np.array([(r[0], r[1], r[2], r[3], r[4]) for r in rows], dtype=float)
    disp, dyaw, empty, gait, L = a[:, 0], a[:, 1], a[:, 2].astype(bool), a[:, 3].astype(bool), a[:, 4]

    def report(name, sel):
        if sel.sum() == 0:
            print(f"\n{name}: 0 个窗口")
            return
        d, y = disp[sel], dyaw[sel]
        print(f"\n{name}: {sel.sum()} 个窗口 ({100*sel.mean():.1f}%)")
        print(f"  净位移  中位 {np.median(d):.2f} m  90分位 {np.percentile(d,90):.2f} m"
              f"  >0.5m {100*(d>0.5).mean():.0f}%  >1m {100*(d>1).mean():.0f}%"
              f"  >2m {100*(d>2).mean():.0f}%")
        print(f"  净转向  中位 {np.median(y):.0f}°  90分位 {np.percentile(y,90):.0f}°"
              f"  >45° {100*(y>45).mean():.0f}%  >90° {100*(y>90).mean():.0f}%")

    print(f"\n共 {len(a)} 个窗口，中位时长 {np.median(L)/args.fps:.1f} s")
    report("全部", np.ones(len(a), bool))
    report("空手", empty)
    report("空手 + 有步态", empty & gait)
    report("空手 + 有步态 + 位移>0.5m", empty & gait & (disp > 0.5))
    print(f"\n可用作导航训练样本（空手+步态+位移>0.5m）: {int((empty & gait & (disp>0.5)).sum())}")


if __name__ == "__main__":
    main()
