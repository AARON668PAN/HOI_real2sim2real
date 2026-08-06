"""Write the text-ablation samples out as playable npz, for side-by-side rendering.

`text_ablation.py` reports the distance the caption moves the motion. This writes the
motions themselves, so the same comparison can be watched instead of read: for each clip,
the real trajectory, the sample generated with its own caption, and the sample generated
with another object's caption --- identical waypoints, identical diffusion noise, only
the sentence differs.

    python scripts/text_ablation_render.py --ckpt <cond_text ckpt> \
        --data-folder <text dataset> --out-dir results/text_ablation
"""

import argparse
import os

import numpy as np
import torch

from manip.coarsenet import repr as R
from manip.coarsenet.dataset import G1ObjectTrajDataset
from manip.coarsenet.train_coarsenet import G1CoarseNet, build_cond_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-folder", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=30.0)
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
    captions = [it.get("text", "") for it in items]
    roll = torch.roll(text, 1, dims=0)
    wrong_of = [objects[(i - 1) % len(objects)] for i in range(len(objects))]

    def run(emb):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        return model.sample(tuple(x_known.shape), args.device, x_known=x_known,
                            cond_mask=cond_mask, text_emb=emb,
                            guidance=args.guidance, replace_known=False).cpu()

    right, swapped = train.denormalize(run(text)), train.denormalize(run(roll))

    os.makedirs(args.out_dir, exist_ok=True)
    for i, obj in enumerate(objects):
        n = items[i]["seq_len"]
        for tag, x in [("right", right[i][:n]), ("wrong", swapped[i][:n])]:
            p = os.path.join(args.out_dir, f"{i}_{obj}_{tag}.npz")
            np.savez(p, qpos=R.decode(x)["qpos"].numpy().astype(np.float32),
                     fps=np.float32(args.fps), object=obj)
        gt = train.denormalize(items[i]["motion"][:n])
        np.savez(os.path.join(args.out_dir, f"{i}_{obj}_real.npz"),
                 qpos=R.decode(gt)["qpos"].numpy().astype(np.float32),
                 fps=np.float32(args.fps), object=obj)
        print(f"{i} {obj:14s} own: {captions[i][:52]!r}")
        print(f"{'':17s} fed: {wrong_of[i]}'s caption")


if __name__ == "__main__":
    main()
