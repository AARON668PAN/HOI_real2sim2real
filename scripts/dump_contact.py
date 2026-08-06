"""Pull a few clips out of a preprocessed set as plain npz, with their feet-contact labels.

For eyeballing the labels: scripts/render_traj.py --contact-npz turns the foot markers
green on the frames a label calls planted, and the failure this is looking for -- a label
that says "planted" while the sole skims the floor at 1 m/s -- is only visible that way.
A marker coloured by height just restates the height.

    python scripts/dump_contact.py --data-folder hoifhli_release/data/hu_d04_full_v5 \
        --object largebox --num 3 --out-dir results/label_check
"""

import argparse
import os
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--object", default="largebox")
    ap.add_argument("--num", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--prefer-walking", action="store_true", default=True,
                    help="pick the clips whose root travels furthest -- a standing "
                         "manipulation clip has no swing phase to check the label against")
    args = ap.parse_args()

    p = os.path.join(args.data_folder, f"{args.split}_g1_omomo_seq.p")
    with open(p, "rb") as f:
        d = pickle.load(f)

    rows = [v for v in d.values() if v["object"] == args.object]
    if not rows:
        raise SystemExit(f"no {args.object} clips in {p}")
    if args.prefer_walking:
        rows.sort(key=lambda v: -float(np.linalg.norm(v["qpos"][-1, :2] - v["qpos"][0, :2])))

    os.makedirs(args.out_dir, exist_ok=True)
    for i, v in enumerate(rows[: args.num]):
        travel = float(np.linalg.norm(v["qpos"][-1, :2] - v["qpos"][0, :2]))
        out = os.path.join(args.out_dir, f"{i}_{v['seq_name']}.npz")
        np.savez(out, qpos=v["qpos"].astype(np.float32), fps=np.float32(args.fps),
                 feet_contact=v["feet_contact"], object=args.object)
        on = v["feet_contact"].mean(axis=0)
        print(f"{v['seq_name']:34s} travel {travel:.2f} m  {len(v['qpos'])} frames  "
              f"planted L-heel {on[0]:.2f} L-tip {on[1]:.2f} "
              f"R-heel {on[2]:.2f} R-tip {on[3]:.2f}  -> {out}")


if __name__ == "__main__":
    main()
