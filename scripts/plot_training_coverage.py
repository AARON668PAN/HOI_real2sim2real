"""训练语料的空间覆盖分析：物体位置 / 物体轨迹 / 双手 EEF，规范系。

回答的问题："箱子换个位置就不会抓了？换个形状就不会了？"——先看模型到底见过什么。
模型的世界是窗口规范系（dataset.canonicalize_qpos：机器人窗口首帧对中 + yaw 对齐），
所以一切分布都在这个系里量，世界坐标没有意义。

    python scripts/plot_training_coverage.py \
        --pickle hoifhli_release/data/hu_d04_v8/train_g1_omomo_seq.p \
        --out coverage.png
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "hoifhli_release"))

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "holosoma/src/holosoma_retargeting/holosoma_retargeting")

# Okabe-Ito，色盲安全
C_TWO, C_ONE, C_L, C_R, C_GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#999999"


def yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--stride", type=int, default=60,
                    help="窗口枚举步长。训练是 window//4=30；这里 60 是 2 倍抽样，够画分布")
    ap.add_argument("--max-eef-frames", type=int, default=6,
                    help="每窗最多取几个双手接触帧做 FK（成本控制）")
    args = ap.parse_args()

    import mujoco
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof.xml")
    d = mujoco.MjData(m)
    hb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
          for n in ("left_hand_contact", "right_hand_contact")]

    data = pickle.load(open(args.pickle, "rb"))
    # 物体尺寸表（object_geo 的 kpts 是物体系点云）
    geo = {}
    gp = os.path.join(os.path.dirname(args.pickle), "object_geo.p")
    if os.path.exists(gp):
        for k, v in pickle.load(open(gp, "rb")).items():
            kp = np.asarray(v["kpts"])
            geo[k] = float((kp.max(0) - kp.min(0)).max())

    obj0, disp, lift, kind, objname = [], [], [], [], []
    eefL, eefR = [], []                    # 机器人规范系
    eefL_o, eefR_o = [], []                # 物体系（减物心，转进物体朝向）
    n_win = 0
    for e in data.values():
        if e["seq_name"].startswith(("CMU__", "KIT__")):
            continue                        # 行走占位盒不参与物体分析
        q = e["qpos"]; c = e["contact"]
        T = len(q)
        for s in range(0, T, args.stride):
            t1 = min(s + args.window, T)
            if t1 - s < 30:
                continue
            n_win += 1
            w = q[s:t1]; cw = c[s:t1]
            # 规范化：首帧机器人 root
            yaw = yaw_of(w[0, 3:7])
            cs, sn = np.cos(-yaw), np.sin(-yaw)
            Rz = np.array([[cs, -sn], [sn, cs]])
            off = w[0, :2]
            def cano_xy(p):
                return Rz @ (p - off)
            o0 = np.r_[cano_xy(w[0, 38:40]), w[0, 40]]
            oT = np.r_[cano_xy(w[-1, 38:40]), w[-1, 40]]
            obj0.append(o0)
            disp.append(oT - o0)
            lift.append(float(w[:, 40].max() - w[0, 40]))
            objname.append(e["object"])
            both = (cw[:, 0] > 0.5) & (cw[:, 1] > 0.5)
            one = (cw[:, 0] > 0.5) ^ (cw[:, 1] > 0.5)
            kind.append("two" if both.mean() > 0.1 else
                        "one" if one.mean() > 0.1 else "none")
            if kind[-1] != "two":
                continue
            # 双手帧抽样做 FK
            idx = np.where(both)[0]
            idx = idx[np.linspace(0, len(idx) - 1, min(args.max_eef_frames, len(idx))).astype(int)]
            for t in idx:
                d.qpos[:38] = w[t, :38]
                mujoco.mj_forward(m, d)
                pl, pr = d.xpos[hb[0]].copy(), d.xpos[hb[1]].copy()
                eefL.append(np.r_[cano_xy(pl[:2]), pl[2]])
                eefR.append(np.r_[cano_xy(pr[:2]), pr[2]])
                # 物体系：减物心，绕 z 转进物体 yaw（完整 3D 旋转对箱子类物体过度）
                oy = yaw_of(w[t, 41:45])
                co, so = np.cos(-oy), np.sin(-oy)
                Ro = np.array([[co, -so], [so, co]])
                for p, dst in ((pl, eefL_o), (pr, eefR_o)):
                    rel = p - w[t, 38:41]
                    dst.append(np.r_[Ro @ rel[:2], rel[2]])

    obj0 = np.array(obj0); disp = np.array(disp); lift = np.array(lift)
    kind = np.array(kind); objname = np.array(objname)
    eefL = np.array(eefL); eefR = np.array(eefR)
    eefL_o = np.array(eefL_o); eefR_o = np.array(eefR_o)
    two = kind == "two"; one = kind == "one"

    # ---- 数字先说话 ----
    r = np.linalg.norm(obj0[:, :2], axis=1)
    th = np.degrees(np.arctan2(obj0[:, 1], obj0[:, 0]))
    print(f"{n_win} 窗口   双手 {two.sum()} ({100*two.mean():.0f}%)  "
          f"单手 {one.sum()} ({100*one.mean():.0f}%)  无接触 {100*(~(two|one)).mean():.0f}%")
    for name, sel in (("双手", two), ("单手", one)):
        print(f"  {name}: 物体方位角 p5-p95 [{np.percentile(th[sel],5):.0f}°, "
              f"{np.percentile(th[sel],95):.0f}°]   距离 p5-p95 "
              f"[{np.percentile(r[sel],5):.2f}, {np.percentile(r[sel],95):.2f}] m   "
              f"初始高度 p5-p95 [{np.percentile(obj0[sel,2],5):.2f}, "
              f"{np.percentile(obj0[sel,2],95):.2f}] m")
    dm = np.linalg.norm(disp[:, :2], axis=1)
    print(f"  位移 |xy| 中位 {np.median(dm):.2f} m  p95 {np.percentile(dm,95):.2f}"
          f"   抬升 中位 {np.median(lift):.2f} m  p95 {np.percentile(lift,95):.2f}")
    import collections
    top = collections.Counter(objname[two]).most_common(8)
    tot2 = two.sum()
    print("  双手窗口按物体:", ", ".join(f"{o} {100*n/tot2:.0f}%" for o, n in top[:6]))

    # ---- 画 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16.5, 10))
    fig.suptitle("HOI training corpus spatial coverage (canonical frame: robot at origin, facing +x)",
                 fontsize=13)

    a = ax[0, 0]
    a.scatter(obj0[one, 0], obj0[one, 1], s=2, c=C_ONE, alpha=.25, label=f"one-hand ({one.sum()})")
    a.scatter(obj0[two, 0], obj0[two, 1], s=2, c=C_TWO, alpha=.25, label=f"two-hand ({two.sum()})")
    a.plot(0, 0, "k^", ms=10); a.annotate("robot", (0, 0), xytext=(-0.45, -0.12), fontsize=9)
    a.set_title("A. object START position (top view)")
    a.set_xlabel("x forward [m]"); a.set_ylabel("y left [m]")
    a.set_xlim(-1.5, 2.5); a.set_ylim(-2, 2); a.set_aspect("equal")
    a.grid(alpha=.25); a.legend(loc="upper right", fontsize=8, markerscale=4)

    a = ax[0, 1]
    for sel, cc, lab in ((one, C_ONE, "one-hand"), (two, C_TWO, "two-hand")):
        a.scatter(np.degrees(np.arctan2(obj0[sel, 1], obj0[sel, 0])),
                  np.linalg.norm(obj0[sel, :2], axis=1), s=2, c=cc, alpha=.25, label=lab)
    a.set_title("B. object START: bearing vs distance")
    a.set_xlabel("bearing [deg]  (0 = straight ahead)"); a.set_ylabel("distance [m]")
    a.set_xlim(-180, 180); a.set_ylim(0, 2.5); a.grid(alpha=.25)
    a.axvspan(-180, -90, color=C_GREY, alpha=.12); a.axvspan(90, 180, color=C_GREY, alpha=.12)

    a = ax[0, 2]
    sel = two
    a.quiver(obj0[sel, 0], obj0[sel, 1], disp[sel, 0], disp[sel, 1],
             angles="xy", scale_units="xy", scale=1, width=.0022, color=C_TWO, alpha=.12)
    a.set_title("C. two-hand object DISPLACEMENT (start -> end)")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a.set_xlim(-1.5, 2.5); a.set_ylim(-2, 2); a.set_aspect("equal"); a.grid(alpha=.25)

    a = ax[1, 0]
    a.scatter(eefL[:, 0], eefL[:, 2], s=2, c=C_L, alpha=.2, label="left wrist")
    a.scatter(eefR[:, 0], eefR[:, 2], s=2, c=C_R, alpha=.2, label="right wrist")
    a.set_title("D. two-hand EEF, robot frame (side view)")
    a.set_xlabel("x forward [m]"); a.set_ylabel("z height [m]")
    a.set_xlim(-0.5, 1.5); a.set_ylim(0, 1.8); a.grid(alpha=.25)
    a.legend(fontsize=8, markerscale=4)

    a = ax[1, 1]
    a.scatter(eefL_o[:, 0], eefL_o[:, 1], s=2, c=C_L, alpha=.2, label="left")
    a.scatter(eefR_o[:, 0], eefR_o[:, 1], s=2, c=C_R, alpha=.2, label="right")
    a.plot(0, 0, "ks", ms=8)
    a.set_title("E. two-hand EEF, OBJECT frame (top view)")
    a.set_xlabel("object x [m]"); a.set_ylabel("object y [m]")
    a.set_xlim(-0.8, 0.8); a.set_ylim(-0.8, 0.8); a.set_aspect("equal"); a.grid(alpha=.25)

    a = ax[1, 2]
    import collections
    cnt = collections.Counter(objname[two])
    names = [n for n, _ in cnt.most_common(10)]
    sizes = [geo.get(n, np.nan) for n in names]
    vals = [cnt[n] for n in names]
    ypos = np.arange(len(names))
    a.barh(ypos, vals, color=C_TWO, alpha=.8)
    a.set_yticks(ypos)
    a.set_yticklabels([f"{n} ({s*100:.0f}cm)" if s == s else n for n, s in zip(names, sizes)],
                      fontsize=8)
    a.invert_yaxis()
    a.set_title("F. two-hand windows by object (max dim)")
    a.set_xlabel("windows")
    a.grid(alpha=.25, axis="x")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=130)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
