"""从 AMASS SMPL-X 里挑导航要的行走片段，只读 trans，不跑模型前向。

选择标准围着训练窗口（120 帧 @30fps = 4 s）定：
    位移      整条 >= 1.5 m —— 语料要补的正是 >1 m 的持续行走
    时长      >= 3 s，重定向后至少快填满一个窗口
    速度      中位水平速度 0.3-2.5 m/s —— 下界踢掉原地踏步，上界踢掉跑跳
              （跑跳的腾空相会让 foot_sticking 序列全空，求解器缺锚）
    平整      trans 的 z 波动 < 0.3 m —— 踢掉爬楼梯/坐下（AMASS 里不少）

输出 manifest（json 行），后续转换/重定向按它来，标准跟着数据走。

    python scripts/select_amass_walk.py --root data/raw/humanml3d/amass_smplx \
        --out data/subsets/amass_walk/manifest.jsonl
"""

import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/humanml3d/amass_smplx")
    ap.add_argument("--out", default="data/subsets/amass_walk/manifest.jsonl")
    ap.add_argument("--min-disp", type=float, default=1.5)
    ap.add_argument("--min-dur", type=float, default=3.0)
    ap.add_argument("--speed", default="0.3,2.5")
    ap.add_argument("--max-z-range", type=float, default=0.3)
    args = ap.parse_args()
    v_lo, v_hi = (float(x) for x in args.speed.split(","))

    rows, dropped = [], {"short": 0, "still": 0, "fast": 0, "uneven": 0, "bad": 0}
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "*_stageii.npz")))
    print(f"{len(files)} 条序列")
    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
            fps = float(d["mocap_frame_rate"])
            tr = d["trans"]
        except Exception:
            dropped["bad"] += 1
            continue
        T = len(tr)
        dur = T / fps
        if dur < args.min_dur:
            dropped["short"] += 1
            continue
        xy = tr[:, :2]
        disp = float(np.linalg.norm(xy[-1] - xy[0]))
        if disp < args.min_disp:
            dropped["still"] += 1
            continue
        # 速度按 0.5 s 窗求，抹掉抖动
        k = max(int(fps / 2), 1)
        v = np.linalg.norm(xy[k:] - xy[:-k], axis=1) / (k / fps)
        vmed = float(np.median(v))
        if not (v_lo <= vmed <= v_hi):
            dropped["fast" if vmed > v_hi else "still"] += 1
            continue
        zr = float(tr[:, 2].max() - tr[:, 2].min())
        if zr > args.max_z_range:
            dropped["uneven"] += 1
            continue
        rel = os.path.relpath(f, args.root)
        rows.append({"file": rel, "fps": fps, "frames": T, "dur_s": round(dur, 2),
                     "disp_m": round(disp, 2), "speed_med": round(vmed, 2),
                     "z_range": round(zr, 3)})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    a = np.array([[r["dur_s"], r["disp_m"], r["speed_med"]] for r in rows])
    print(f"选中 {len(rows)} 条   丢弃 {dropped}")
    if len(rows):
        print(f"  时长 中位 {np.median(a[:,0]):.1f} s   位移 中位 {np.median(a[:,1]):.1f} m"
              f"   速度 中位 {np.median(a[:,2]):.2f} m/s")
        print(f"  合计 {a[:,0].sum()/60:.0f} 分钟行走 -> {args.out}")


if __name__ == "__main__":
    main()
