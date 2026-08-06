"""Why the arm read as inverted after the elbow was fixed, in two panels.

Left: right shoulder yaw against frame for the three solves. The point is the SHAPE --
a flat top pinned at the URDF limit for a hundred frames is a joint parked on a bound,
not a joint tracking anything.

Right: how far each shoulder/elbow DOF moves the three points the interaction mesh
actually maps for that arm. A joint the objective cannot see is a joint the solver is
free to leave on its limit, which is the same failure `_manual_cost` in
config_types/robot.py documents for ankle roll and the wrists.

    python scripts/plot_shoulder_yaw.py --out figures/grasp_fix/shoulder_yaw.png
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
CLIP = "data/hu_d04_tasks/t1_inplace_onehand_pnp/s5__cubelarge_pass_1%s.npz"

# Validated light-mode categorical slots 1-3 (blue / orange / aqua), plus ink and surface.
SURFACE, INK, INK2, INK3 = "#fcfcfb", "#0b0b0b", "#52514e", "#8f8e88"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
VARIANTS = [
    ("_S", "reported bug", SERIES[0]),
    ("_E", "elbow bounded", SERIES[1]),
    ("_Y", "+ yaw damped", SERIES[2]),
]
# The mesh maps three points per arm; shoulder_roll_link sits BEFORE the yaw joint.
MAPPED = ["right_shoulder_roll_link", "right_elbow_link", "right_hand_contact"]
PROBE = [("right_shoulder_pitch_joint", "shoulder pitch"),
         ("right_shoulder_roll_joint", "shoulder roll"),
         ("right_elbow_joint", "elbow"),
         ("right_shoulder_yaw_joint", "shoulder yaw")]


def load(model, suffix):
    q = np.load(os.path.join(ROOT, CLIP % suffix))["qpos"]
    a = model.jnt_qposadr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "right_shoulder_yaw_joint")]
    return q, np.degrees(q[:, a])


def sensitivity(model, q):
    """Summed |d(mapped point)/d(joint)| in cm per rad, median over the clip."""
    d = mujoco.MjData(model)
    bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in MAPPED]
    dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n, _ in PROBE]
    jacp = np.zeros((3, model.nv))
    out = np.zeros((len(q), len(dofs)))
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(model, d)
        for b in bids:
            mujoco.mj_jacBody(model, d, jacp, None, b)
            out[t] += np.linalg.norm(jacp[:, dofs], axis=0)
    return np.median(out, axis=0) * 100


def rounded_bar(ax, y, width, height, color, radius=0.04):
    """A bar with a 4px-equivalent rounded data-end, anchored to the baseline."""
    ax.add_patch(FancyBboxPatch(
        (0, y - height / 2), width, height, mutation_aspect=1 / 30,
        boxstyle=f"round,pad=0,rounding_size={radius}", linewidth=0,
        facecolor=color, clip_on=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/grasp_fix/shoulder_yaw.png")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_cubelarge.xml")
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_shoulder_yaw_joint")
    limit = float(np.degrees(model.jnt_range[jid, 1]))

    series = {}
    for suf, label, colour in VARIANTS:
        series[suf] = load(model, suf)
    sens = sensitivity(model, series["_E"][0])

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": INK3,
        "xtick.color": INK2, "ytick.color": INK2,
    })
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 3.9),
                                 gridspec_kw={"width_ratios": [1.75, 1]})

    # ---- left: yaw against frame -------------------------------------------------
    ax.axhline(limit, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(2, limit + 5, f"URDF upper limit {limit:.0f}°", color=INK2, fontsize=8, va="bottom")
    for suf, label, colour in VARIANTS:
        _, v = series[suf]
        ax.plot(np.arange(len(v)), v, color=colour, lw=2.0, solid_capstyle="round", zorder=3)
    ax.set_xlabel("frame")
    ax.set_ylabel("right shoulder yaw  (deg)")
    lo = min(v.min() for _, v in series.values())
    ax.set_ylim(min(lo - 12, -20), limit + 42)
    ax.set_xlim(0, len(series["_S"][1]) - 1)
    ax.grid(axis="y", color=INK3, alpha=0.22, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in VARIANTS],
              loc="lower left", frameon=False, fontsize=8, labelcolor=INK,
              handlelength=1.1, handleheight=0.9, borderaxespad=0.2)

    _, vS = series["_S"]
    pinned = np.flatnonzero(vS > limit - 1)
    ax.annotate(f"pinned on the bound,\n{len(pinned)} of {len(vS)} frames",
                xy=(float(pinned.mean()), limit), xytext=(0.44, 0.62),
                textcoords="axes fraction", color=INK, fontsize=8.5, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.9,
                                connectionstyle="arc3,rad=0.15"))
    ax.set_title("The joint was not tracking anything — it was on its limit",
                 color=INK, fontsize=10, loc="left", pad=9)

    # ---- right: how visible each DOF is to the mesh -------------------------------
    order = np.argsort(sens)
    for rank, i in enumerate(order):
        name = PROBE[i][1]
        accent = name == "shoulder yaw"
        rounded_bar(bx, rank, sens[i], 0.52, SERIES[1] if accent else "#d5d4cd")
        bx.text(sens[i] + 2.0, rank, f"{sens[i]:.1f}", va="center", fontsize=8.5,
                color=INK if accent else INK2,
                fontweight="bold" if accent else "normal")
    bx.set_yticks(range(len(order)))
    bx.set_yticklabels([PROBE[i][1] for i in order], fontsize=8.5)
    bx.set_ylim(-0.6, len(order) - 0.4)
    bx.set_xlim(0, max(sens) * 1.22)
    bx.set_xlabel("cm the three mapped points move, per rad")
    bx.grid(axis="x", color=INK3, alpha=0.22, lw=0.7)
    bx.set_axisbelow(True)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_title("…because the objective can barely see it", color=INK,
                 fontsize=10, loc="left", pad=9)

    fig.text(0.008, 0.012,
             "s5__cubelarge_pass_1, 202 frames. Sensitivity is the summed "
             "|d(mapped point)/d(joint)| over the arm's three mesh-mapped points\n"
             "(shoulder_roll_link, elbow_link, hand_contact), median over the clip, "
             "measured on the elbow-bounded solve.",
             color=INK2, fontsize=7.2, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"-> {out}")
    for (n, lab), v in zip(PROBE, sens):
        print(f"   {lab:16s} {v:7.2f} cm/rad")


if __name__ == "__main__":
    main()
