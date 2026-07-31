"""Sample from a trained G1 CoarseNet and write playable trajectories.

Checks the sample is a valid trajectory before writing it, because the network is free
to emit any 339 numbers and most of them do not describe a pose:
  * sin/cos pairs have to sit on the unit circle, or atan2 is reading noise
  * joint angles have to be inside the G1's limits
  * the predicted body positions have to agree with FK of the predicted joint angles
    --- the over-complete representation's whole risk is these two drifting apart

Output npz drops straight into scripts/render_traj.py.

Usage:
  python -m manip.coarsenet.sample_coarsenet --ckpt experiments/g1_cnet_overfit/weights/model-4000.pt
"""

import argparse
import os

import mujoco
import numpy as np
import pytorch3d.transforms as transforms
import torch

from manip.coarsenet import paths
from manip.coarsenet import repr as R
from manip.coarsenet.dataset import DEFAULT_URDF, MODELS, G1ObjectTrajDataset
from manip.coarsenet.fk import NUM_JOINTS
from manip.coarsenet.train_coarsenet import G1CoarseNet


def diagnose(x, ds, model, tag):
    """x: [T, 339] denormalised representation."""
    out = R.decode(x)
    q = out["joint_angles"]

    s, c = x[:, R.JOINT_SIN], x[:, R.JOINT_COS]
    unit = (s**2 + c**2).sqrt()

    mj = mujoco.MjModel.from_xml_path(paths.MJCF)
    lo = torch.from_numpy(mj.jnt_range[1:, 0]).float()
    hi = torch.from_numpy(mj.jnt_range[1:, 1]).float()
    over = ((q < lo) | (q > hi)).float().mean()
    worst = (torch.maximum(lo - q, q - hi).clamp_min(0)).max()

    fk_pos, _ = model.fk.to("cpu").from_qpos(out["qpos"])
    drift = (fk_pos - out["body_pos"]).norm(dim=-1)

    print(f"\n{tag}")
    print(f"  sin^2+cos^2   mean {unit.mean():.4f}  min {unit.min():.4f}  max {unit.max():.4f}   (want 1)")
    print(f"  joint limits  {over * 100:.2f}% of values outside, worst overshoot {worst:.4f} rad")
    print(f"  p vs FK(q)    mean {drift.mean() * 100:.2f} cm   max {drift.max() * 100:.2f} cm")
    print(f"  object z      {out['obj_trans'][:, 2].min():.3f} .. {out['obj_trans'][:, 2].max():.3f} m")
    print(f"  pelvis z      {out['body_pos'][:, 0, 2].min():.3f} .. {out['body_pos'][:, 0, 2].max():.3f} m")
    print(f"  contact       left {(x[:, R.CONTACT.start] > 0.5).float().mean() * 100:.0f}%  "
          f"right {(x[:, R.CONTACT.start + 1] > 0.5).float().mean() * 100:.0f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-folder", default="./data/g1_omomo")
    ap.add_argument("--num", type=int, default=2)
    ap.add_argument("--out-dir", default=os.path.join(paths.RESULTS, "g1_generated"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    window = ckpt["args"]["window"]
    ds = G1ObjectTrajDataset(True, args.data_folder, window=window)

    model = G1CoarseNet(max_timesteps=window + 1)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()
    print(f"loaded step {ckpt['step']} from {args.ckpt}")

    # A training window, put through the same denormalise/decode path, is the reference
    # for what "valid" looks like -- it bounds how much of any error is the model's.
    ref = ds.denormalize(ds[0]["motion"][: ds[0]["seq_len"]])
    diagnose(ref, ds, model, f"ground truth: {ds[0]['seq_name']}")

    x = model.sample((args.num, window, R.REPR_DIM), args.device).cpu()
    x = ds.denormalize(x)

    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(args.num):
        out = diagnose(x[i], ds, model, f"sample {i}")
        p = os.path.join(args.out_dir, f"sample_{i}.npz")
        np.savez(p, qpos=out["qpos"].numpy().astype(np.float32), fps=np.float32(args.fps))
        print(f"  -> {p}")

    print(f"\nrender with:\n  python scripts/render_traj.py --npz {args.out_dir}/sample_0.npz \\\n"
          f"      --object largebox --view body --out sample_0.mp4")


if __name__ == "__main__":
    main()
