"""Does the guidance gradient actually move what it claims to move?

The end-to-end sweep could not tell a broken constraint from a weak one: floor penetration
got slightly worse as the scale went up, which is consistent with "the gradient does
nothing and the change is noise" and equally with "the gradient is wrong". This isolates
the mechanism from the sampler.

Take a real trajectory, push it into the ground by a known amount, and check that
gradient descent on `guidance_loss` lifts it back out. No diffusion, no model -- if this
does not work, no amount of tuning the sampler will help.

    python scripts/check_guidance.py --data-folder <dataset>
"""

import argparse

import torch

from manip.coarsenet import repr as R
from manip.coarsenet.dataset import DEFAULT_URDF, G1ObjectTrajDataset
from manip.coarsenet.fk import BODY_NAMES, ForwardKinematics
from manip.coarsenet.train_coarsenet import (ANKLE_ROLL, SOLE_BELOW_ANKLE, build_cond_mask,
                                             guidance_loss)


def sole_min(x, ds, fk):
    """Lowest sole height in cm, the same quantity scripts/traj_metrics.py reports."""
    import pytorch3d.transforms as transforms
    raw = ds.denormalize(x)
    q = torch.atan2(raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS])
    root_quat = transforms.matrix_to_quaternion(
        transforms.rotation_6d_to_matrix(raw[..., R.ROOT_ROT6D]))
    fk_pos, _ = fk(raw[..., R.ROOT_POS], root_quat, q)
    return (fk_pos[..., ANKLE_ROLL, 2] - SOLE_BELOW_ANKLE).min().item() * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", required=True)
    ap.add_argument("--sink", type=float, default=0.05, help="metres to sink the robot by")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = G1ObjectTrajDataset(True, args.data_folder, window=120)
    fk = ForwardKinematics(DEFAULT_URDF, body_names=BODY_NAMES, device=args.device)
    item = ds[0]
    x = item["motion"][None].to(args.device)
    valid = item["mask"][None].to(args.device)
    cond_mask = build_cond_mask(x, valid)

    print(f"clip {item['seq_name']}   sole_min {sole_min(x, ds, fk):+.2f} cm  (ground truth)")

    # Sink the whole robot: shift every body's z, which is what a penetrating sample looks
    # like. Done in normalised space so the perturbation is the same kind of quantity the
    # gradient will act on.
    span = ds.span.to(args.device)
    bp = R.ROOT_POS
    x_bad = x.clone()
    dz = args.sink / span[bp].reshape(-1, 3)[:, 2] * 2.0     # normalised units
    x_bad[..., bp] = x_bad[..., bp].reshape(*x.shape[:2], -1, 3).sub(
        torch.stack([torch.zeros_like(dz), torch.zeros_like(dz), dz], -1)).reshape(
        *x.shape[:2], -1)
    print(f"after sinking {args.sink * 100:.0f} cm:   sole_min {sole_min(x_bad, ds, fk):+.2f} cm")

    lr = args.lr
    z = x_bad.clone().requires_grad_(True)
    loss0, parts0 = guidance_loss(z, ds, fk, x, cond_mask)
    g = torch.autograd.grad(loss0, z)[0]
    if lr is None:
        # Scale the first step so it moves the worst sole by ~1 cm; the absolute scale is
        # what the sampler sweep was guessing at, so measure it instead of guessing again.
        lr = 0.01 / (g.abs().max().item() + 1e-12)
        print(f"grad max {g.abs().max().item():.3e}   -> lr {lr:.3e}")

    print(f"\n{'iter':>5s} {'floor(cm)':>10s} {'way(cm)':>9s} {'static(cm)':>11s} {'sole_min(cm)':>13s}")
    for i in range(args.steps + 1):
        loss, parts = guidance_loss(z, ds, fk, x, cond_mask)
        if i % 10 == 0:
            print(f"{i:5d} {parts['floor'].item() * 100:10.2f} {parts['way'].item() * 100:9.2f} "
                  f"{parts['static'].item() * 100:11.2f} {sole_min(z, ds, fk):13.2f}")
        if i == args.steps:
            break
        g = torch.autograd.grad(loss, z)[0]
        z = (z - lr * g).detach().requires_grad_(True)

    final = sole_min(z, ds, fk)
    start = sole_min(x_bad, ds, fk)
    print(f"\nsole_min {start:+.2f} -> {final:+.2f} cm "
          f"({'RECOVERED' if final > start + 1.0 else 'NOT RECOVERED'})")


if __name__ == "__main__":
    main()
