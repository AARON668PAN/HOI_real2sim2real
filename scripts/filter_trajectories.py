"""Filter retargeted trajectories by ground penetration (and optionally other metrics).

The largebox set on disk predates the one-sided floor bound, so its sole penetration runs
to -4.7 cm on some clips while the current config holds -0.50 cm. Rather than discard the
whole set or retrain on bad data, keep the clips that were already clean.

Penetration is measured on the six foot contact frames the floor bound constrains, so the
number here means the same thing as `sole_z_min_cm` in scripts/traj_metrics.py.

    # look at the distribution first, change nothing
    python scripts/filter_trajectories.py --dir data/hu_d04_retargeted/largebox --dry-run

    # then copy the clean ones out
    python scripts/filter_trajectories.py --dir data/hu_d04_retargeted/largebox \
        --out data/hu_d04_clean/largebox --max-penetration 1.0
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")

FOOT = [f"{s}_foot_contact_{p}" for s in ("left", "right")
        for p in ("heel", "center", "tip")]
ANKLES = [f"{s}_ankle_{a}_joint" for s in ("left", "right") for a in ("pitch", "roll")]


def measure(model, data, feet, ankle_adr, qpos):
    sole, lift = [], []
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        p = data.xpos[feet]
        sole.append(p[:, 2].min())
        lift.append(max(p[:3, 2].min(), p[3:, 2].min()))
    ang = qpos[:, ankle_adr]
    jit = (float(np.sqrt((np.diff(ang, n=2, axis=0) ** 2).mean()) * 1e3)
           if len(ang) > 2 and ang.size else float("nan"))
    return float(np.min(sole)) * 100, float(np.max(lift)) * 100, jit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory of *.npz to filter")
    ap.add_argument("--object", default=None, help="object name; inferred from --dir if omitted")
    ap.add_argument("--out", default=None, help="where to copy/link the keepers")
    ap.add_argument("--max-penetration", type=float, default=1.0,
                    help="cm. Keep a clip only if its deepest foot contact frame stays "
                         "within this of the floor. The current config's own bound is the "
                         "solver tolerance, 0.5 cm, so 1.0 keeps clips that are as clean "
                         "as a fresh run plus margin.")
    ap.add_argument("--min-lift", type=float, default=0.0,
                    help="cm. Optional: drop clips whose highest step is below this, i.e. "
                         "clips where the feet never really leave the ground.")
    ap.add_argument("--max-ankle-jitter", type=float, default=None,
                    help="mrad. Optional upper bound on ankle chatter.")
    ap.add_argument("--symlink", action="store_true",
                    help="symlink instead of copying (saves disk; breaks if --dir moves)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    obj = args.object or os.path.basename(os.path.normpath(args.dir))
    mjcf = os.path.join(PKG, f"models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    if not os.path.exists(mjcf):
        raise SystemExit(f"no scene model for object '{obj}': {mjcf}")

    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT]
    if any(f < 0 for f in feet):
        raise SystemExit("foot contact bodies not found in the model")
    ankle_adr = []
    for n in ANKLES:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            ankle_adr.append(model.jnt_qposadr[j])

    files = sorted(glob.glob(os.path.join(args.dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz in {args.dir}")

    rows, bad = [], []
    for i, f in enumerate(files, 1):
        try:
            qpos = np.load(f)["qpos"]
            if qpos.shape[1] != model.nq:
                bad.append((f, f"nq {model.nq} vs qpos {qpos.shape[1]}"))
                continue
            rows.append((f, *measure(model, data, feet, ankle_adr, qpos)))
        except Exception as e:  # a truncated/corrupt file should not kill the sweep
            bad.append((f, str(e)))
        if i % 200 == 0:
            print(f"  ...{i}/{len(files)}", flush=True)

    pen = np.array([r[1] for r in rows])
    lift = np.array([r[2] for r in rows])
    jit = np.array([r[3] for r in rows])

    print(f"\n{len(rows)} clips measured" + (f", {len(bad)} unreadable" if bad else ""))
    print("\n脚底穿透分布 (cm, 负值=陷入地面):")
    for q in (0, 5, 25, 50, 75, 95, 100):
        print(f"  p{q:<3d} {np.percentile(pen, q):+7.2f}")
    print("\n按阈值能留下多少:")
    for thr in (0.6, 1.0, 1.5, 2.0, 3.0, 5.0):
        k = int((pen >= -thr).sum())
        print(f"  穿透 <= {thr:.1f} cm : {k:5d} / {len(rows)}  ({k/len(rows)*100:5.1f}%)")

    keep = [r for r in rows if r[1] >= -args.max_penetration and r[2] >= args.min_lift
            and (args.max_ankle_jitter is None or r[3] <= args.max_ankle_jitter)]
    print(f"\n当前条件 (穿透<={args.max_penetration} cm"
          + (f", 抬脚>={args.min_lift} cm" if args.min_lift else "")
          + (f", 踝抖动<={args.max_ankle_jitter} mrad" if args.max_ankle_jitter else "")
          + f"): 保留 {len(keep)} / {len(rows)}")
    if keep:
        kp = np.array([r[1] for r in keep])
        kj = np.array([r[3] for r in keep])
        print(f"  保留集: 穿透最差 {kp.min():+.2f} cm, 中位 {np.median(kp):+.2f} cm, "
              f"踝抖动中位 {np.median(kj):.1f} mrad")
        # variant mix matters for training -- an original without its augmentations, or
        # vice versa, is fine but worth seeing.
        kinds = {}
        for r in keep:
            b = os.path.basename(r[0])
            for k in ("original", "rot_0", "rot_1", "trans_0", "trans_1", "trans_2"):
                if b.endswith(f"_{k}.npz"):
                    kinds[k] = kinds.get(k, 0) + 1
                    break
        print(f"  变体构成: {kinds}")

    if bad:
        print(f"\n跳过的文件 ({len(bad)}):")
        for f, why in bad[:5]:
            print(f"  {os.path.basename(f)}: {why}")

    if args.dry_run or not args.out:
        print("\n(dry-run / 未指定 --out，没有写任何文件)")
        return

    os.makedirs(args.out, exist_ok=True)
    for r in keep:
        dst = os.path.join(args.out, os.path.basename(r[0]))
        if os.path.exists(dst) or os.path.islink(dst):
            continue
        if args.symlink:
            os.symlink(os.path.abspath(r[0]), dst)
        else:
            shutil.copy2(r[0], dst)
    print(f"\n-> {len(keep)} 条写入 {args.out}"
          + (" (symlink)" if args.symlink else ""))


if __name__ == "__main__":
    main()
