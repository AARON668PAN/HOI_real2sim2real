"""Re-objectize carve clips with ONE object: the 8 cm fake cube welded on the holding
palm (fakebox.mount_box, the BONES convention). GRAIL's real object poses and the
bar variants are replaced alike -- the user (2026-09-03): one common cube for every
clip, so the whole corpus pools into a single object class.

    python retargeting/scripts/cubify_carve.py --src data/processed/carry/bones \
        --src data/processed/carry/grail --src data/processed/carry/limx_bag_hold \
        --out data/processed/carry/cube_all

Output: <out>/<source basename>/fakebox_cube/<clip>.npz, same schema
{qpos, contact, feet, fps}; the holding side is the hand with the higher mean
wrist-contact. dataset.build consumes it with --pattern '*/*.npz'.
"""
import argparse
import glob
import os
import sys

import numpy as np

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
from retargeting.utils.fakebox import VARIANTS, mount_box   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", action="append", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--variant", default="fakebox_cube")
args = ap.parse_args()
dims = VARIANTS[args.variant]

n_ok = n_skip = 0
for src in args.src:
    files = sorted(glob.glob(os.path.join(src, "*", "*.npz")))
    dst = os.path.join(args.out, os.path.basename(src.rstrip("/")), args.variant)
    os.makedirs(dst, exist_ok=True)
    sides = {"left": 0, "right": 0}
    for f in files:
        z = np.load(f, allow_pickle=True)
        q, c = z["qpos"].astype(np.float64), z["contact"]
        if c.mean(0).max() < 0.5:
            n_skip += 1
            continue
        side = "left" if c[:, 0].mean() >= c[:, 1].mean() else "right"
        sides[side] += 1
        q2 = mount_box(q, side=side, dims=dims)
        np.savez(os.path.join(dst, os.path.basename(f)), qpos=q2.astype(np.float32),
                 contact=c, feet=z["feet"], fps=z["fps"])
        n_ok += 1
    print(f"[cubify] {src}: {len(files)} clips -> {dst}  sides {sides}")
print(f"[cubify] wrote {n_ok}, skipped {n_skip} (no hold)")
