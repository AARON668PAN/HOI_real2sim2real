"""Is the `obj_pts_in_hand` gate constraining the right frames, or dragging the object?

The feet term was moved off a ground-truth gate because stance is a *phase*: the generated
gait agreed with the demonstration on 45% of frames, so a ground-truth gate spent more than
half its effort holding still a foot that was mid-swing. `obj_pts_in_hand` kept the
ground-truth gate. The same objection has to be answered with the same kind of number
rather than with an argument about which quantity "feels" more like a phase.

Three things, none of which the existing metrics say:

  agree / onset      does predicted grasp line up in time with the demonstration's? This
                     is `phase_agree` for the hands. If it is as bad as the feet's 45%,
                     the gate is constraining the wrong frames and the objection carries.

  gap_on_gt_contact  on frames the gate is *active*, how far is each hand from the object?
                     Split by whether the model itself thinks it is holding. The frames
                     that matter are `gt=1, pred=0` -- the gate is pulling on a hand that
                     has not arrived, which is exactly the feet failure transposed.

  drag               regression of object position error on hand position error over the
                     gate-active frames. The loss is on object-relative-to-wrist, so it is
                     equally happy moving either one. If the object is being dragged to a
                     misplaced hand, object error is *explained* by hand error: slope near
                     1 and a high R^2. If the hand is being moved to the object instead --
                     the intended direction -- the two errors are unrelated.

Reported against the same quantities measured on the demonstrations, because "12 cm of
object error on contact frames" is only readable next to what the retargeting itself does.

    python scripts/contact_gate_metrics.py --dir results/vD_86 --label D
"""

import argparse
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

MJ = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                  "hu_d04")
WRISTS = ["left_wrist_roll_link", "right_wrist_roll_link"]
OBJ = 38          # qpos[38:41] object translation
TAIL = 1 / 3      # last third of a clip: where the post-release snap-back showed up


def wrist_xyz(qpos, obj_name):
    """Both wrist positions per frame, [T, 2, 3], straight from mj_forward."""
    m = mujoco.MjModel.from_xml_path(os.path.join(MJ, f"hu_d04_31dof_w_{obj_name}.xml"))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in WRISTS]
    out = np.zeros((len(qpos), 2, 3))
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        out[t] = d.xpos[ids]
    return out


def _fit(x, y):
    """Least-squares slope and R^2 of y on x, through the origin-free line."""
    if len(x) < 8 or x.std() < 1e-6:
        return float("nan"), float("nan")
    a, b = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return float(a), float(r ** 2)


def summarise(pred_npz, gt_npz):
    p, g = np.load(pred_npz), np.load(gt_npz)
    if "contact" not in p.files or "contact" not in g.files:
        raise SystemExit(f"{pred_npz} has no contact channel -- re-sample with the "
                         f"current sample_coarsenet.py")
    obj_name = str(p["object"]) if "object" in p.files else "largebox"
    qp, qg = p["qpos"], g["qpos"]
    n = min(len(qp), len(qg))
    qp, qg = qp[:n], qg[:n]

    cp = p["contact"][:n] > 0.5          # [T,2] predicted grasp, left/right
    cg = g["contact"][:n] > 0.5          # [T,2] the gate

    wp, wg = wrist_xyz(qp, obj_name), wrist_xyz(qg, obj_name)
    op, og = qp[:, OBJ:OBJ + 3], qg[:, OBJ:OBJ + 3]

    # Wrist-to-object-origin distance. Not a surface gap -- the object frame is at its
    # centre, so the absolute value is object-sized. Only pred-vs-gt differences are read.
    gap_p = np.linalg.norm(wp - op[:, None, :], axis=-1)      # [T,2]
    gap_g = np.linalg.norm(wg - og[:, None, :], axis=-1)

    obj_err = np.linalg.norm(op - og, axis=-1)                # [T]
    hand_err = np.linalg.norm(wp - wg, axis=-1)               # [T,2]

    out = {}
    # --- timing: phase_agree, for the hands -------------------------------------------
    out["contact_agree"] = float((cp == cg).mean())
    out["gt_contact_frac"] = float(cg.mean())
    out["pred_contact_frac"] = float(cp.mean())

    # Onset lag per hand, in frames: first frame each side is held, predicted minus truth.
    lags = []
    for h in range(2):
        ip, ig = np.flatnonzero(cp[:, h]), np.flatnonzero(cg[:, h])
        if len(ip) and len(ig):
            lags.append(ip[0] - ig[0])
    out["onset_lag_frames"] = float(np.mean(np.abs(lags))) if lags else float("nan")

    # --- the frames the gate is active -------------------------------------------------
    act = cg                                   # [T,2] boolean, per hand
    miss = cg & ~cp                            # gate on, model does not think it holds
    if act.any():
        out["gap_act_pred_cm"] = float(gap_p[act].mean() * 100)
        out["gap_act_gt_cm"] = float(gap_g[act].mean() * 100)
        out["obj_err_act_cm"] = float(obj_err[act.any(axis=1)].mean() * 100)
    if miss.any():
        # The feet failure transposed: constraint pulling on a hand that has not arrived.
        out["miss_frac"] = float(miss.sum() / max(act.sum(), 1))
        out["gap_miss_pred_cm"] = float(gap_p[miss].mean() * 100)
        out["gap_miss_gt_cm"] = float(gap_g[miss].mean() * 100)
    else:
        out["miss_frac"] = 0.0

    idle = ~cg.any(axis=1)
    if idle.any():
        out["obj_err_idle_cm"] = float(obj_err[idle].mean() * 100)

    # --- drag: is object error explained by hand error, on gated frames? ---------------
    rows = act.any(axis=1)
    if rows.sum() >= 8:
        # Per frame take the hand the gate is actually on (both, if both).
        he = np.where(act, hand_err, np.nan)
        he = np.nanmean(he, axis=1)[rows]
        slope, r2 = _fit(he, obj_err[rows])
        out["drag_slope"] = slope
        out["drag_r2"] = r2

    # --- the post-release tail, the number that caught the missing gate ----------------
    t0 = int(n * (1 - TAIL))
    tail = slice(t0, n)
    out["tail_gap_delta_cm"] = float((gap_p[tail].min(axis=1).mean()
                                      - gap_g[tail].min(axis=1).mean()) * 100)
    return out


KEYS = ["contact_agree", "gt_contact_frac", "pred_contact_frac", "onset_lag_frames",
        "miss_frac", "gap_act_pred_cm", "gap_act_gt_cm", "gap_miss_pred_cm",
        "gap_miss_gt_cm", "obj_err_act_cm", "obj_err_idle_cm", "drag_slope", "drag_r2",
        "tail_gap_delta_cm"]
HEAD = {"contact_agree": "接触一致%", "gt_contact_frac": "真值接触%",
        "pred_contact_frac": "预测接触%", "onset_lag_frames": "起抓延迟帧",
        "miss_frac": "门开手未到%", "gap_act_pred_cm": "门内手物cm",
        "gap_act_gt_cm": "门内真值cm", "gap_miss_pred_cm": "未到手物cm",
        "gap_miss_gt_cm": "未到真值cm", "obj_err_act_cm": "门内物误cm",
        "obj_err_idle_cm": "门外物误cm", "drag_slope": "拖拽斜率",
        "drag_r2": "拖拽R²", "tail_gap_delta_cm": "尾段回吸cm"}
PCT = {"contact_agree", "gt_contact_frac", "pred_contact_frac", "miss_frac"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--per-sample", action="store_true")
    args = ap.parse_args()
    labels = args.label or [os.path.basename(p.rstrip("/")) for p in args.dir]

    rows = []
    for lb, dd in zip(labels, args.dir):
        per = []
        for i in range(args.num):
            f, gt = (os.path.join(dd, f"sample_{i}.npz"),
                     os.path.join(dd, f"sample_{i}_gt.npz"))
            if os.path.exists(f) and os.path.exists(gt):
                s = summarise(f, gt)
                per.append(s)
                if args.per_sample:
                    print(f"  {lb} #{i}  " + "  ".join(
                        f"{k}={s[k]:.2f}" for k in KEYS if k in s))
        rows.append((lb, per))

    print(f"\n{'配置':12s}" + "".join(f"{HEAD[k]:>12s}" for k in KEYS))
    for lb, per in rows:
        if not per:
            continue
        cells = []
        for k in KEYS:
            v = [x[k] for x in per if k in x and not np.isnan(x[k])]
            if not v:
                cells.append(f"{'—':>12s}")
            elif k in PCT:
                cells.append(f"{100 * np.mean(v):11.1f}%")
            else:
                cells.append(f"{np.median(v):12.2f}")
        print(f"{lb:12s}" + "".join(cells))


if __name__ == "__main__":
    main()
