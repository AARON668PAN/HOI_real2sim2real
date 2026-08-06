"""Does the text actually do anything?

The held-out loss cannot answer this. Text and the geometric condition are largely
redundant --- CHOIS's captions name the object ("Lift the floorlamp, ..."), and an
initial object pose at z = 0.93 already says "floorlamp" --- so a model that ignores text
entirely can still score well. A 0.001 difference in held-out loss is the same size as
its step-to-step noise.

This asks the question directly instead: hold the waypoints, the goal pose and the random
seed fixed, change only the caption, and measure how far the generated motion moves.

  same text   vs  same text     -> 0 by construction (sanity check on the seeding)
  same text   vs  wrong object  -> how much the caption steers the result
  same text   vs  no text       -> how much the caption contributes at all

If "wrong object" comes back at roughly the same distance as "same text", the caption is
being ignored and the CLIP channel is decoration.

    python scripts/text_ablation.py --ckpt <cond_text ckpt> --data-folder <text dataset>
"""

import argparse
import os

import numpy as np
import torch

from manip.coarsenet import repr as R
from manip.coarsenet.dataset import G1ObjectTrajDataset
from manip.coarsenet.train_coarsenet import G1CoarseNet, build_cond_mask


def sample_fixed_seed(model, x_known, cond_mask, text_emb, device, seed, guidance=1.0):
    """One sample with the diffusion noise pinned, so text is the only thing that varies."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return model.sample(
        tuple(x_known.shape), device,
        x_known=x_known, cond_mask=cond_mask, text_emb=text_emb,
        guidance=guidance, replace_known=False,
    ).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-folder", required=True)
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    window = ckpt["args"]["window"]
    model = G1CoarseNet(max_timesteps=window + 1, conditional=True)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()

    train = G1ObjectTrajDataset(True, args.data_folder, window=window)
    test = G1ObjectTrajDataset(False, args.data_folder, window=window, stats=train.stats)
    picks = [j * max(len(test) // args.num, 1) % len(test) for j in range(args.num)]
    items = [test[j] for j in picks]

    x_known = torch.stack([it["motion"] for it in items]).to(args.device)
    valid = torch.stack([it["mask"] for it in items]).to(args.device)
    cond_mask = build_cond_mask(x_known, valid)
    text = torch.stack([it["text_emb"] for it in items]).to(args.device)
    objects = [it["obj_name"] for it in items]

    # The wrong caption is another sample's, so it is a real caption of a real object --
    # just the wrong one. A random vector would be off the CLIP manifold entirely and the
    # model could reasonably ignore it for reasons that say nothing about conditioning.
    roll = torch.roll(text, 1, dims=0)
    wrong = [objects[(i - 1) % len(objects)] for i in range(len(objects))]

    print(f"step {ckpt['step']}   guidance {args.guidance}   seed {args.seed}")
    print("objects:", ", ".join(objects))
    print("wrong  :", ", ".join(wrong))

    base = sample_fixed_seed(model, x_known, cond_mask, text, args.device, args.seed,
                             args.guidance)
    same = sample_fixed_seed(model, x_known, cond_mask, text, args.device, args.seed,
                             args.guidance)
    swap = sample_fixed_seed(model, x_known, cond_mask, roll, args.device, args.seed,
                             args.guidance)
    none = sample_fixed_seed(model, x_known, cond_mask, None, args.device, args.seed,
                             args.guidance)

    def obj_dist(a, b):
        """Mean object-translation difference per frame, in cm, denormalised."""
        da, db = train.denormalize(a), train.denormalize(b)
        d = (da[..., R.OBJ_TRANS] - db[..., R.OBJ_TRANS]).norm(dim=-1)
        return d.mean(dim=1) * 100

    d_same, d_swap, d_none = obj_dist(base, same), obj_dist(base, swap), obj_dist(base, none)

    print(f"\n{'object':14s} {'same text':>11s} {'wrong object':>13s} {'no text':>10s}")
    for i, o in enumerate(objects):
        print(f"{o:14s} {d_same[i]:11.2f} {d_swap[i]:13.2f} {d_none[i]:10.2f}")
    print(f"{'MEAN':14s} {d_same.mean():11.2f} {d_swap.mean():13.2f} {d_none.mean():10.2f}"
          "     (cm, object translation)")

    if d_same.mean() > 1e-4:
        print("\nWARNING: identical text gave a different sample -- the seeding is not "
              "pinning the noise, so the other two columns are not attributable to text.")
    else:
        print(f"\nseeding verified (same text -> {d_same.mean():.2e} cm)")


if __name__ == "__main__":
    main()
