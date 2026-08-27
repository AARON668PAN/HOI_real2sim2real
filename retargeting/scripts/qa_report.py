"""Factory-gate QA over carved output: yields + sampled GT grip drift.

Drift is the acceptance metric the carve band bounds by construction (first-frame
anchor, wrist frame); measuring it on a sample keeps the gate honest.

    python -m retargeting.scripts.qa_report [--objects largebox ...] [--drift 8]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from HOI.utils import paths                       # noqa: E402

# Production default: the tilt-certified omomo carve. (utils.carve's
# DEFAULT_OUT still points at the legacy sibling tree from the old machine.)
DEFAULT_OUT = os.path.join(_HOID, "data/processed/carry/omomo")


def gt_drift(files):
    import mujoco
    model = mujoco.MjModel.from_xml_path(paths.MJCF)
    data = mujoco.MjData(model)
    wids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link")
            for s in ("left", "right")]
    means, maxes = [], []
    for f in files:
        z = np.load(f)
        q = np.asarray(z["qpos"], np.float64); c = z["contact"]
        T = len(q); wp = np.zeros((T, 2, 3)); wR = np.zeros((T, 2, 3, 3))
        for t in range(T):
            data.qpos[:] = q[t, :model.nq]
            mujoco.mj_forward(model, data)
            wp[t] = data.xpos[wids]; wR[t] = data.xmat[wids].reshape(2, 3, 3)
        x = np.einsum("thji,thj->thi", wR, q[:, None, 38:41] - wp)
        for h in (0, 1):
            if c[:, h].mean() < 0.99:
                continue
            dev = np.linalg.norm(x[:, h] - x[0, h], axis=-1)
            means.append(dev.mean()); maxes.append(dev.max())
    return means, maxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--drift", type=int, default=0, help="clips sampled per object")
    args = ap.parse_args()
    objs = args.objects or sorted(
        d for d in os.listdir(args.out) if os.path.isdir(os.path.join(args.out, d)))
    for o in objs:
        r = json.load(open(os.path.join(args.out, o, "carve_report.json")))
        files = sorted(glob.glob(os.path.join(args.out, o, "*.npz")))
        line = (f"{o:14s} {len(r['clips']):4d} solves -> {r['kept']:4d} clips, "
                f"params band={r['params']['band']}")
        if args.drift and files:
            rng = np.random.default_rng(0)
            pick = [files[i] for i in rng.permutation(len(files))[:args.drift]]
            means, maxes = gt_drift(pick)
            if means:
                line += (f" | GT drift mean {np.mean(means)*100:.1f} cm, "
                         f"worst {max(maxes)*100:.1f} cm (n={len(means)})")
        print(line)


if __name__ == "__main__":
    main()
