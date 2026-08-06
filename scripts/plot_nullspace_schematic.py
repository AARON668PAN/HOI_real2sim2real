"""Why a joint the objective cannot see ends up on its limit, as a picture.

Deliberately a SCHEMATIC, not a measurement: the interaction-mesh term is drawn as a
shallow ramp because its true shape in this one coordinate is not something this repo
measures. What IS exact is the regulariser -- 0.05 * q^2 is plotted from the formula, so
the two annotated values (0.014 at 30 deg, 0.58 at 195 deg) are real, and the ramp's
total drop is drawn at about a tenth of the regulariser's rise, which is the claim the
picture is making: the mesh cannot tell 0 from 195, and the regulariser can.

The companion figure `plot_shoulder_yaw.py` carries the measured evidence: the 101-frame
plateau on the bound, and the 5.01 vs 76 cm/rad sensitivity that makes the ramp shallow.

    python scripts/plot_nullspace_schematic.py --out figures/grasp_fix/nullspace.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SURFACE, INK, INK2, INK3 = "#fcfcfb", "#0b0b0b", "#52514e", "#8f8e88"
BEFORE, AFTER = "#2a78d6", "#1baf7a"     # same slots as plot_shoulder_yaw.py
WALL = "#dedcd4"

LIMIT, LO = 195.0, -90.0     # right shoulder yaw's own URDF range, deg
COST = 0.05                  # SHOULDER_YAW_COST
BASE = 0.10
# The ramp drops by ~a tenth of what the regulariser adds at the limit. That ratio is the
# whole point of the figure, so it is set from the regulariser rather than chosen by eye.
TILT = 0.10 * COST * np.radians(LIMIT) ** 2 / (np.radians(LIMIT) - np.radians(LO))


def ramp(q):
    """The mesh term, schematic: almost level, with a slight downhill toward +limit."""
    return BASE + TILT * (np.radians(LIMIT) - np.radians(q))


def bowl(q):
    """…plus the regulariser, which is exact."""
    return ramp(q) + COST * np.radians(q) ** 2


TOP = bowl(LIMIT) * 1.30
FLOOR = -0.055 * TOP
WALL_TOP = TOP * 0.80


def draw_panel(ax, curve, colour, ball_deg, title, subtitle):
    q = np.linspace(LO, LIMIT, 400)
    ax.fill_between(q, FLOOR, curve(q), color=colour, alpha=0.13, lw=0)
    ax.plot(q, curve(q), color=colour, lw=2.6, solid_capstyle="round", zorder=4)

    for x in (LO, LIMIT):
        ax.add_patch(plt.Rectangle((x - 4.5, FLOOR), 9, WALL_TOP - FLOOR,
                                   facecolor=WALL, edgecolor="none", zorder=2))
    ax.text(LIMIT, WALL_TOP + TOP * 0.02, "URDF 限位\n195°", color=INK2, fontsize=8.5,
            ha="center", va="bottom", linespacing=1.4)
    ax.plot([LO, LIMIT], [FLOOR, FLOOR], color=INK3, lw=1.0, zorder=3)

    # Marker size is in points, not data units -- a data-coordinate circle becomes a bar
    # when the two axes span wildly different numbers, which is exactly what happened here.
    ax.plot([ball_deg], [curve(ball_deg) + TOP * 0.035], marker="o", ms=15,
            mfc=colour, mec=SURFACE, mew=2.2, zorder=6, clip_on=False)

    ax.set_xlim(LO - 16, LIMIT + 16)
    ax.set_ylim(FLOOR, TOP)
    ax.set_xticks([-90, 0, 90, 195])
    ax.set_yticks([])
    ax.set_xlabel("shoulder yaw（上臂绕自身长轴的旋转角）", color=INK2, fontsize=9,
                  labelpad=7)
    ax.set_ylabel("代价（示意，纵轴无刻度）", color=INK2, fontsize=8.5, labelpad=6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK3)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, color=INK, fontsize=11.5, loc="left", pad=30)
    ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, color=INK2, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/grasp_fix/nullspace.png")
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "Noto Sans CJK SC", "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": INK3,
        "xtick.color": INK2, "ytick.color": INK2, "axes.unicode_minus": False,
    })
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # ---------- 改前 ----------
    draw_panel(ax, ramp, BEFORE, LIMIT - 7,
               "改前：代价面几乎水平",
               "球不会停在中间，会一路滚到桌边")
    ax.annotate("", xy=(LIMIT - 26, ramp(LIMIT - 26) + TOP * 0.10),
                xytext=(-10, ramp(-10) + TOP * 0.10),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.55",
                                color=INK3, lw=1.5, connectionstyle="arc3,rad=-0.05"))
    ax.text(52, ramp(52) + TOP * 0.155, "顺着微弱倾向一直走\n逐帧热启动 → 偏移累积",
            color=INK, fontsize=9, ha="center", va="bottom", linespacing=1.5)
    ax.text(LIMIT - 14, ramp(LIMIT) - TOP * 0.045, "停在这里\n101 / 202 帧", color=INK,
            fontsize=9.5, ha="right", va="top", linespacing=1.5, fontweight="bold")
    ax.text(LO + 8, TOP * 0.62,
            "转 1 弧度只让被匹配的 3 个点\n总共移动 5 cm（邻居是 76 cm）\n"
            "→ 0° 和 195° 的代价几乎一样",
            color=INK2, fontsize=8.5, ha="left", va="center", linespacing=1.7)

    # ---------- 改后 ----------
    draw_panel(bx, bowl, AFTER, 6.0,
               "改后：加一个朝中立位的凹陷",
               "SHOULDER_YAW_COST = 0.05，多出的那一项是 0.05 · q²")
    qq = np.linspace(LO, LIMIT, 200)
    bx.plot(qq, ramp(qq), color=INK3, lw=1.1, ls=(0, (4, 3)), zorder=3)
    bx.text(LO + 8, ramp(LO + 8) + TOP * 0.035, "原来的代价面（不变）",
            color=INK2, fontsize=8.5, ha="left", va="bottom")
    for deg, txt, xo, yo, ha in (
            (30, "30° → 代价 0.014\n关节正常干活时几乎感觉不到", -100, 0.50, "left"),
            (LIMIT - 3, "195° → 代价 0.58\n和整个 mesh 目标同量级", -50, 0.06, "right")):
        bx.plot([deg], [bowl(deg)], marker="o", ms=5.5, color=INK2, zorder=5)
        bx.annotate(txt, xy=(deg, bowl(deg)), xytext=(deg + xo, bowl(deg) + TOP * yo),
                    color=INK, fontsize=8.5, ha=ha, va="bottom", linespacing=1.5,
                    arrowprops=dict(arrowstyle="-", color=INK3, lw=0.9,
                                    connectionstyle="arc3,rad=0.18"))
    bx.text(6, bowl(6) - TOP * 0.055, "球停在中立位附近", color=INK, fontsize=9.5,
            ha="center", va="top", fontweight="bold")

    fig.text(0.008, 0.016,
             "示意图。交互 mesh 的代价面按“几乎水平”示意绘制——它在这一个坐标上的真实形状本仓库没有测量，"
             "图中把它的总落差画成 0.05·q² 在限位处涨幅的约十分之一。\n"
             "0.05·q² 是按公式画的，两个标注值为实数。实测证据见另一张图（195° 上的 101 帧平顶、"
             "5.01 对 76 cm/rad 的灵敏度）。上游已为 ankle roll 和 3 个手腕自由度加过同样的回中代价，shoulder yaw 漏了。",
             color=INK2, fontsize=7.4, linespacing=1.6)
    fig.tight_layout(rect=(0, 0.088, 1, 0.98))
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"-> {out}")
    print(f"   ramp drop {LO}->{LIMIT}: {ramp(LO) - ramp(LIMIT):.3f}   "
          f"regulariser at limit: {COST * np.radians(LIMIT) ** 2:.3f}")
    for d in (0, 30, 90, 195):
        print(f"   {d:4d}°  regulariser {COST * np.radians(d) ** 2:.3f}")


if __name__ == "__main__":
    main()
