"""How different is an augmented clip AFTER canonicalisation? -- i.e. what the network sees.

The world-frame numbers say the object moved 20-80 cm, and they are the wrong numbers to
look at. `dataset.canonicalize_qpos` yaw-aligns and centres every window on its own first
frame, robot and object together, so any rigid transform of the whole scene about the
gravity axis is removed before the network sees anything. What survives is only the part
the robot did NOT follow.

This measures that surviving part, on exactly the pipeline the training uses: the same
window enumeration, the same canonicalisation, the same `repr.encode`. Reported per channel
group in physical units, and as a fraction of the corpus's own spread so "is this a new
sample or a copy" has a scale to be judged against.

    python scripts/measure_aug_value.py --dir data/hu_d04_tasks/t2_inplace_bimanual_lift
"""

import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The training code lives under `hoifhli_release/manip`; the repo-root `coarsenet/` is a
# copy of it, but its own imports are absolute (`from manip.coarsenet...`), so the package
# root is what has to be on the path.
sys.path.insert(0, os.path.join(ROOT, "hoifhli_release"))

import torch  # noqa: E402

from manip.coarsenet import repr as R  # noqa: E402
from manip.coarsenet.dataset import canonicalize_qpos  # noqa: E402
from manip.coarsenet.fk import BODY_NAMES, ForwardKinematics  # noqa: E402
from manip.coarsenet.paths import URDF  # noqa: E402

GROUPS = [
    ("obj_trans", R.OBJ_TRANS, "m"),
    ("obj_rot6d", R.OBJ_ROT6D, "-"),
    ("root_pos", R.ROOT_POS, "m"),
    ("root_rot6d", R.ROOT_ROT6D, "-"),
    ("joint_sin", R.JOINT_SIN, "-"),
    ("joint_cos", R.JOINT_COS, "-"),
]


def encode_clip(path, fk, window):
    """Canonicalise and encode the clip's FIRST window, the way the dataset would."""
    q = np.load(path)["qpos"]
    n = min(len(q), window)
    qpos = torch.from_numpy(q[:n]).float()
    cano, _, _ = canonicalize_qpos(qpos)
    return R.encode(cano, fk).numpy(), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks",
                                                  "t2_inplace_bimanual_lift"))
    ap.add_argument("--window", type=int, default=120)
    args = ap.parse_args()

    # The same URDF the training code resolves, not the MuJoCo XML -- `ForwardKinematics`
    # parses URDF, and using the training pipeline's own path is the point of this script.
    fk = ForwardKinematics(URDF, body_names=BODY_NAMES)

    # (baseline suffix, variant suffixes) -- the augmentation experiments run so far.
    families = [
        ("_A-original", ["_A-fwd", "_A-left", "_A-right", "_A-rot_pos", "_A-rot_neg"]),
        ("_A-original", ["_F20", "_F40", "_F60", "_F80"]),
    ]
    stems = sorted({os.path.basename(p)[: -len("_A-original.npz")]
                    for p in glob.glob(os.path.join(args.dir, "*_A-original.npz"))})
    if not stems:
        raise SystemExit(f"no *_A-original.npz in {args.dir}")

    # The corpus's own spread, for scale: how far apart are two DIFFERENT clips after
    # canonicalisation? An augmentation worth 6x the disk should land somewhere near it.
    base = {}
    for s in stems:
        p = os.path.join(args.dir, s + "_A-original.npz")
        base[s], _ = encode_clip(p, fk, args.window)
    across = []
    for i, a in enumerate(stems):
        for b in stems[i + 1:]:
            n = min(len(base[a]), len(base[b]))
            across.append(np.abs(base[a][:n] - base[b][:n]).mean(axis=0))
    across = np.median(np.stack(across), axis=0) if across else None

    rows = []
    for s in stems:
        b = base[s]
        for _, variants in families:
            for v in variants:
                p = os.path.join(args.dir, s + v + ".npz")
                if not os.path.exists(p):
                    continue
                x, _ = encode_clip(p, fk, args.window)
                n = min(len(b), len(x))
                rows.append((s, v, np.abs(x[:n] - b[:n]).mean(axis=0)))

    hdr = f"{'clip':22s}{'变体':10s}" + "".join(f"{g:>12s}" for g, _, _ in GROUPS) + f"{'整体':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for s, v, d in rows:
        cells = "".join(f"{d[sl].mean():12.4f}" for _, sl, _ in GROUPS)
        print(f"{s[:21]:22s}{v:10s}{cells}{d.mean():10.4f}")

    if across is not None:
        print("-" * len(hdr))
        cells = "".join(f"{across[sl].mean():12.4f}" for _, sl, _ in GROUPS)
        print(f"{'不同 clip 之间(参照)':22s}{'':10s}{cells}{across.mean():10.4f}")
        print()
        print("每个变体相对'不同 clip 之间'的比值 -- 1.0 表示和换一条 clip 一样新:")
        by_v = {}
        for _, v, d in rows:
            by_v.setdefault(v, []).append(d.mean() / max(across.mean(), 1e-9))
        for v, vals in by_v.items():
            print(f"    {v:12s} {np.median(vals):6.3f}   (n={len(vals)})")


if __name__ == "__main__":
    main()
