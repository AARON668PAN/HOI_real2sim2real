"""导航模型验收：条件守住了吗，中间那段是不是真在走路，钉住的帧会不会崩。

三个问题，重要性递增：

1. **给定项准不准。** 近乎必然 —— 采样每步都硬替换（train_coarsenet.py:1011）。
   量它是为了抓回归，不是为了证明能力。

2. **中间那段是走还是滑。** 滑行比 = 每帧六个足底接触点速度的最小值 ÷ 身体速度。
   0 是走，1 是整体平移。参照：真值 0.12，重定向后的官方行走 0.07，CoarseNet 0.39-0.56。

3. **钉住的帧崩不崩。** 这是最可能失败的地方，也是唯一非平凡的。硬替换把某些帧摁在
   真值上，邻帧却是自由生成的 —— 两者不一致就表现为单帧突跳。v9d 在采样时临时加起手
   姿势条件，第 0/1 帧差了 46-61°；那次的教训是"必须训进去"，这次训进去了，得验。
   所以量的是【被钉帧的相邻关节角变化】比上【自由帧的】，比值接近 1 才算平滑。

    python scripts/nav_eval.py --dir results/nav_v1 --root-waypoint-every 30
"""

import argparse
import glob
import os
import sys

import numpy as np

# traj_metrics（滑行比的唯一实现）住在 scripts/ —— 这里在 pipeline/，是兄弟目录
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))
os.environ.setdefault("MUJOCO_GL", "egl")

FPS = 30.0


def load(p):
    d = np.load(p, allow_pickle=True)
    q = d["qpos"]
    n = int(d["seq_len"]) if "seq_len" in d else len(q)
    return d, q[:n], n


def joint_deg(q):
    """qpos -> 关节角，度。root 的 7 维和物体的 7 维都不算。"""
    return np.degrees(q[:, 7:-7])


def root_xy_yaw(q):
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return q[:, :2], yaw


def seam_ratio(q, pinned):
    """被钉帧的相邻关节角跳变 ÷ 自由帧的。接近 1 = 没有接缝。"""
    j = joint_deg(q)
    step = np.abs(np.diff(j, axis=0)).max(axis=1)      # 每一步最大的单关节变化，度
    T = len(step)
    is_seam = np.zeros(T, bool)
    for f in pinned:
        for k in (f - 1, f):                            # 跨越该帧的两个步进
            if 0 <= k < T:
                is_seam[k] = True
    if is_seam.sum() == 0 or (~is_seam).sum() == 0:
        return np.nan, np.nan, np.nan
    return (float(np.median(step[is_seam])), float(np.median(step[~is_seam])),
            float(np.median(step[is_seam]) / max(np.median(step[~is_seam]), 1e-6)))


CONTACT_BODIES = ("left_foot_contact_heel", "left_foot_contact_center",
                  "left_foot_contact_tip", "right_foot_contact_heel",
                  "right_foot_contact_center", "right_foot_contact_tip")
_MODEL_CACHE = {}


def glide(q, obj):
    """滑行比。实现只有一份，在 traj_metrics.glide_ratio —— 这个量之前错过三次，
    每次都是新写了一遍。这里只负责跑 FK 拿到六个接触点的位置。"""
    import mujoco
    from traj_metrics import glide_ratio
    if obj not in _MODEL_CACHE:
        pkg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "holosoma/src/holosoma_retargeting/holosoma_retargeting")
        m = mujoco.MjModel.from_xml_path(
            os.path.join(pkg, f"models/hu_d04/hu_d04_31dof_w_{obj}.xml"))
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in CONTACT_BODIES]
        _MODEL_CACHE[obj] = (m, mujoco.MjData(m), ids)
    m, d, ids = _MODEL_CACHE[obj]
    xy = np.empty((len(q), 6, 2))
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        xy[t] = d.xpos[ids][:, :2]
    return glide_ratio(xy, q)["glide"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--root-waypoint-every", type=int, default=30)
    ap.add_argument("--glob", default="sample_*.npz")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(args.dir, args.glob))
                   if not f.endswith("_gt.npz"))
    if not files:
        raise SystemExit(f"{args.dir} 里没有样本")

    rows, n_nogt = [], 0
    for f in files:
        _, q, n = load(f)
        d0 = np.load(f, allow_pickle=True)
        obj = str(d0["object"]) if "object" in d0.files else "largebox"

        # --root-waypoint-every 0 = 仅端点模型（nav_v4 起）：钉住的只有首尾两帧，
        # 接缝比和路点误差都只对它们量。range 的 step 不能为 0，所以要先分支。
        pinned = [0, n - 1]
        if args.root_waypoint_every > 0:
            pinned += list(range(args.root_waypoint_every - 1, n,
                                 args.root_waypoint_every))
        pinned = sorted(set(p for p in pinned if 0 <= p < n))

        # 滑行比和接缝不需要真值 —— 一条自由生成的路线照样能量。只有"条件守住了吗"
        # 需要拿参考片段比对，那一段在没有 _gt 时留空而不是让整个脚本失败。
        r = dict(name=os.path.basename(f), n=n, glide=glide(q, obj), obj=obj)
        r["glide"] = np.nan if r["glide"] is None else r["glide"]
        r["s_pin"], r["s_free"], r["s_ratio"] = seam_ratio(q, pinned)

        gt_path = f.replace(".npz", "_gt.npz")
        if os.path.exists(gt_path):
            _, g, gn = load(gt_path)
            m = min(n, gn)
            qq, g = q[:m], g[:m]
            jq, jg = joint_deg(qq), joint_deg(g)
            xy_q, yaw_q = root_xy_yaw(qq)
            xy_g, yaw_g = root_xy_yaw(g)
            wp = [p for p in pinned if p not in (0, m - 1) and p < m]
            gl_gt = glide(g, obj)
            r.update(
                start_joint=float(np.abs(jq[0] - jg[0]).max()),
                end_joint=float(np.abs(jq[-1] - jg[-1]).max()),
                end_pos=float(np.linalg.norm(xy_q[-1] - xy_g[-1]) * 100),
                wp_pos=(float(np.max(np.linalg.norm(xy_q[wp] - xy_g[wp], axis=1)) * 100)
                        if wp else np.nan),
                wp_yaw=(float(np.degrees(np.abs(np.angle(
                    np.exp(1j * (yaw_q[wp] - yaw_g[wp]))))).max()) if wp else np.nan),
                disp=float(np.linalg.norm(xy_g[-1] - xy_g[0])),
                glide_gt=np.nan if gl_gt is None else gl_gt)
        else:
            n_nogt += 1
        rows.append(r)

    if not rows:
        raise SystemExit("没有可测的样本")

    def col(k):
        a = np.array([r.get(k, np.nan) for r in rows], float)
        return a[~np.isnan(a)]

    def line(label, k, unit="", scale=1.0, w=8, prec=4):
        a = col(k)
        if not len(a):
            print(f"   {label}  （无数据）")
            return
        print(f"   {label} 中位 {np.median(a) * scale:{w}.{prec}f}{unit}"
              f"   最差 {a.max() * scale:{w}.{prec}f}{unit}")

    have_gt = len(rows) - n_nogt
    print(f"\n{len(rows)} 条轨迹，其中 {have_gt} 条有配套真值")
    if have_gt:
        print(f"参考片段净位移中位 {np.median(col('disp')):.2f} m")
        print("\n1. 条件守住了吗（应当接近 0 —— 每个去噪步都硬替换）")
        line("起手姿势 最大关节误差", "start_joint", "°")
        line("末帧姿势 最大关节误差", "end_joint", "°   ← keyframe")
        line("末帧 root 位置误差   ", "end_pos", " cm")
        line("路点 位置误差        ", "wp_pos", " cm")
        line("路点 朝向误差        ", "wp_yaw", "°")

    print("\n2. 中间那段是走还是滑（越小越好）")
    g_, gg = col("glide"), col("glide_gt")
    print(f"   滑行比  生成 {np.median(g_):.3f}"
          + (f"   真值 {np.median(gg):.3f}" if len(gg) else "")
          + "   参照：真值 0.12，重定向后的官方行走 0.07，CoarseNet 0.39-0.56")

    print("\n3. 钉住的帧崩不崩（比值接近 1 = 没有接缝）")
    line("被钉帧 相邻关节最大跳变", "s_pin", "°", w=6, prec=2)
    line("自由帧 同一量          ", "s_free", "°", w=6, prec=2)
    line("比值                   ", "s_ratio", "", w=6, prec=2)
    print("   参照：v9d 在采样时临时加条件而不是训进去，起手接缝 46-61°")

    if have_gt:
        print(f"\n{'样本':<24}{'末帧关节':>10}{'路点位置':>11}{'滑行比':>9}{'接缝比':>9}")
        for r in sorted(rows, key=lambda r: -(r.get("s_ratio") or 0))[:12]:
            print(f"{r['name'][:23]:<24}{r.get('end_joint', np.nan):9.3f}°"
                  f"{r.get('wp_pos', np.nan):9.3f}cm{r['glide']:9.3f}{r['s_ratio']:9.2f}")


if __name__ == "__main__":
    main()
