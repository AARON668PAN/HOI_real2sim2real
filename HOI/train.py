"""Thin trainer: pack + recipe -> checkpoints in HOI/ckpts/.

    MUJOCO_GL=disable python -m HOI.train --pack data/processed/demo_grip \
        --recipe waypoint --steps 3000

Deliberately small: dataset logic lives in dataset/, every switch lives in
HOI/configs.py, the model in HOI/model/. This file only owns the loop:
sample batch -> forward -> step, plus a seeded held-out evaluation and
checkpoint saving (best held-out tracked as model-best.pt). Per-term scalars
go to TensorBoard under <out>/tb (train/ and eval/).
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.tensorboard import SummaryWriter

_HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HOID)

from dataset.loader import make_loader              # noqa: E402
from HOI.configs import RECIPES                     # noqa: E402
from HOI.model.cond import build_cond_mask          # noqa: E402
from HOI.model.coarsenet import OliCoarseNet         # noqa: E402
from HOI.model.process import create_gaussian_diffusion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="clip global grad norm; 0 disables")
    ap.add_argument("--aux-warmup", type=int, default=0,
                    help="linearly ramp aux weights over this many steps; 0 = full from step 1")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recipe = RECIPES[args.recipe]
    out = args.out or os.path.join(
        _HOID, "HOI/ckpts", f"{args.recipe}_{os.path.basename(args.pack.rstrip('/'))}")
    os.makedirs(out, exist_ok=True)

    dl = make_loader(args.pack, "train", batch_size=args.batch,
                     window=args.window, train=True, num_workers=args.num_workers)
    ev = make_loader(args.pack, "test", batch_size=8,
                     window=args.window, train=False, num_workers=0)

    net = OliCoarseNet(**recipe["model"]).to(device)
    diffusion = create_gaussian_diffusion()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    cond, weights = recipe["cond"], recipe["weights"]
    # evaluate() reads its conditioning flags off the weights dict; merge them in
    # so eval conditions exactly as training does (drop rates pinned to 0 inside).
    eval_w = {**weights, "start_pose": cond.get("start_pose", False),
              "waypoint_rot": cond.get("waypoint_rot", True)}   # held-out must condition like training (position-only recipes)
    print(f"[train] recipe={args.recipe} pack={args.pack} device={device} "
          f"params={sum(p.numel() for p in net.parameters())/1e6:.1f}M "
          f"aux_warmup={args.aux_warmup} clip={args.grad_clip} -> {out}")
    writer = SummaryWriter(os.path.join(out, "tb"))

    def save(step, held):
        torch.save({"step": step, "model": net.state_dict(), "recipe": args.recipe,
                    "recipe_dict": recipe, "pack": args.pack, "held_out": held},
                   os.path.join(out, f"model-{step}.pt"))

    def log_scalars(split, step, total, parts):
        writer.add_scalar(f"{split}/loss", total, step)
        for k, v in parts.items():
            writer.add_scalar(f"{split}/{k}", v.item() if hasattr(v, "item") else v, step)

    best, log, it, t0 = float("inf"), [], iter(dl), time.time()
    n_skip = 0
    for step in range(1, args.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl); b = next(it)
        x = b["motion"].to(device)
        m = b["mask"].float().to(device)
        cm = build_cond_mask(x, m, **cond)
        scale = (1.0 if args.aux_warmup <= 0
                 else min(1.0, step / float(args.aux_warmup)))
        w_now = {k: (v * scale if k.startswith("w_") else v)
                 for k, v in weights.items()}
        loss, parts = diffusion.training_losses(
            net, x, m, ds=dl.dataset, weights=w_now, cond_mask=cm,
            text_emb=b["text_emb"].to(device), text_drop=0.1,
            obj_kpts=b["obj_kpts"].to(device), bps=b["bps"].to(device),
            obj_ref_rot=b["obj_ref_rot"].to(device),
            obj_ref_rot6d=b["obj_ref_rot6d"].to(device),
            wrist_contact=b["wrist_contact"].to(device))
        stepped = False
        if torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            n_bad = 0
            for p in net.parameters():
                if p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all():
                    n_bad += 1
                    p.grad.nan_to_num_(0.0)
            if n_bad:
                n_skip += 1
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            stepped = True
        if not stepped:
            n_skip += 1
            opt.zero_grad(set_to_none=True)
        if (step % 50 == 0 or step == 1) and torch.isfinite(loss):
            shown = {k: v for k, v in parts.items() if not k.startswith("_")}
            extra = f"  skip={n_skip}  aux={scale:.2f}"
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  + "  ".join(f"{k}={v.item():.3f}" for k, v in shown.items())
                  + extra,
                  flush=True)
            n_skip = 0
            log_scalars("train", step, loss.item(), shown)
        if step % args.eval_every == 0:
            held, held_parts = diffusion.evaluate(
                net, ev, device, ds=ev.dataset, seed=0,
                waypoint_every=cond.get("waypoint_every", 30),
                weights=eval_w)
            shown = {k: v for k, v in held_parts.items() if not k.startswith("_")}
            log.append({"step": step, "held_out": held, **shown})
            log_scalars("eval", step, held, shown)
            mark = ""
            if held < best:
                best = held; save("best", held); mark = "  <- best"
            print(f"step {step:5d}  HELD-OUT {held:.5f}{mark}  "
                  + "  ".join(f"{k}={v:.3f}" for k, v in shown.items()),
                  flush=True)
        if step % args.save_every == 0:
            save(step, log[-1]["held_out"] if log else None)
    save(args.steps, log[-1]["held_out"] if log else None)
    json.dump(log, open(os.path.join(out, "heldout.json"), "w"))
    writer.close()
    print(f"[train] done in {(time.time()-t0)/60:.1f} min; best held-out {best:.5f}",
          flush=True)


if __name__ == "__main__":
    main()
