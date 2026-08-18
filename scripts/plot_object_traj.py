"""两张给人看的图：物体清单 + 每物体的轨迹小多图。

上一版六联图信息密度过高，这版一图一事：
  fig1  有哪些物体、各多少窗、单手还是双手 —— 条形图
  fig2  前 9 个物体各一格：物体在规范系里的运动轨迹（起点圆点 -> 路径细线），
        所有格子同一尺度，机器人永远在原点朝 +x —— 轨迹是一撮还是一片一眼可见

    python scripts/plot_object_traj.py \
        --pickle hoifhli_release/data/hu_d04_v8/train_g1_omomo_seq.p --out-dir .remote-logs
"""

import argparse
import collections
import os
import pickle

import numpy as np

C_TWO, C_ONE, C_GREY = "#0072B2", "#E69F00", "#BBBBBB"


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--per-obj-draw", type=int, default=150,
                    help="每个物体最多画多少条轨迹，多了只会糊成一团")
    args = ap.parse_args()

    data = pickle.load(open(args.pickle, "rb"))
    per_obj = collections.defaultdict(lambda: {"two": 0, "one": 0, "none": 0, "trajs": []})
    for e in data.values():
        if e["seq_name"].startswith(("CMU__", "KIT__")):
            continue
        q = e["qpos"]; c = e["contact"]
        T = len(q)
        for s in range(0, T, args.stride):
            t1 = min(s + args.window, T)
            if t1 - s < 30:
                continue
            w = q[s:t1]; cw = c[s:t1]
            yaw = yaw_of(w[0, 3:7])
            cs, sn = np.cos(-yaw), np.sin(-yaw)
            Rz = np.array([[cs, -sn], [sn, cs]])
            oxy = (w[::10, 38:40] - w[0, :2]) @ Rz.T          # 物体路径，每 10 帧一点
            both = (cw[:, 0] > 0.5) & (cw[:, 1] > 0.5)
            one = (cw[:, 0] > 0.5) ^ (cw[:, 1] > 0.5)
            k = "two" if both.mean() > 0.1 else "one" if one.mean() > 0.1 else "none"
            rec = per_obj[e["object"]]
            rec[k] += 1
            rec["trajs"].append((k, oxy))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------- fig1：清单 ----------
    names = sorted(per_obj, key=lambda n: -(per_obj[n]["two"] + per_obj[n]["one"] + per_obj[n]["none"]))
    show = names[:20]
    rest_two = sum(per_obj[n]["two"] for n in names[20:])
    rest_one = sum(per_obj[n]["one"] for n in names[20:])
    rest_none = sum(per_obj[n]["none"] for n in names[20:])
    labels = show + [f"other {len(names) - 20} objects"]
    twos = [per_obj[n]["two"] for n in show] + [rest_two]
    ones = [per_obj[n]["one"] for n in show] + [rest_one]
    nones = [per_obj[n]["none"] for n in show] + [rest_none]

    fig, a = plt.subplots(figsize=(10, 8.5))
    y = np.arange(len(labels))
    a.barh(y, twos, color=C_TWO, label="two-hand windows")
    a.barh(y, ones, left=twos, color=C_ONE, label="one-hand windows")
    a.barh(y, nones, left=np.array(twos) + ones, color=C_GREY, label="no contact")
    a.set_yticks(y); a.set_yticklabels(labels, fontsize=9)
    a.invert_yaxis()
    a.set_xlabel("training windows")
    a.set_title(f"WHAT the corpus contains — {len(names)} objects, "
                f"{sum(twos)+sum(ones)+sum(nones)} windows\n"
                f"blue = two-hand,  orange = one-hand", fontsize=12)
    a.legend(loc="lower right"); a.grid(alpha=.3, axis="x")
    fig.tight_layout()
    p1 = os.path.join(args.out_dir, "fig1_objects.png")
    fig.savefig(p1, dpi=130); plt.close(fig)

    # ---------- fig2：轨迹小多图 ----------
    top9 = names[:9]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 13.5))
    for a, name in zip(axes.flat, top9):
        rec = per_obj[name]
        trajs = rec["trajs"]
        idx = np.linspace(0, len(trajs) - 1, min(args.per_obj_draw, len(trajs))).astype(int)
        starts = []
        for i in idx:
            k, oxy = trajs[i]
            cc = C_TWO if k == "two" else C_ONE if k == "one" else C_GREY
            a.plot(oxy[:, 0], oxy[:, 1], color=cc, alpha=.25, lw=.8)
            starts.append(oxy[0])
        s = np.array(starts)
        a.scatter(s[:, 0], s[:, 1], s=6, c="k", alpha=.5, zorder=3)
        a.plot(0, 0, "r^", ms=11, zorder=4)
        # 覆盖判决写进标题：起点方位角/距离跨度 + 位移中位
        allt = [t for _, t in trajs]
        st = np.array([t[0] for t in allt])
        th = np.degrees(np.arctan2(st[:, 1], st[:, 0]))
        r = np.linalg.norm(st, axis=1)
        mv = np.array([np.linalg.norm(t[-1] - t[0]) for t in allt])
        n = rec["two"] + rec["one"] + rec["none"]
        a.set_title(f"{name}  ({n} win, two-hand {100*rec['two']/max(n,1):.0f}%)\n"
                    f"start: bearing {np.percentile(th,5):+.0f}..{np.percentile(th,95):+.0f} deg, "
                    f"dist {np.percentile(r,5):.2f}..{np.percentile(r,95):.2f} m | "
                    f"move med {np.median(mv):.2f} m", fontsize=9)
        a.set_xlim(-1.2, 2.2); a.set_ylim(-1.7, 1.7)
        a.set_aspect("equal"); a.grid(alpha=.3)
        a.tick_params(labelsize=7)
    fig.suptitle("WHERE each object moves — canonical frame, red triangle = robot (facing right)\n"
                 "black dots = object start positions, lines = object paths",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p2 = os.path.join(args.out_dir, "fig2_trajectories.png")
    fig.savefig(p2, dpi=130); plt.close(fig)
    print(f"-> {p1}\n-> {p2}")


if __name__ == "__main__":
    main()
