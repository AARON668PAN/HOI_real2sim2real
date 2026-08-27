"""End-to-end pipeline smoke: retargeted npz -> build -> loader -> model.

Runs the waypoint recipe from HOI.configs through a forward pass on real clips, and can
run a short optimisation (--steps) to show the loss actually falls. Asserts the
official-style sparsity: object channels given ONLY at frame 0, the last real
frame and every 30th in between.

    MUJOCO_GL=disable python tests/check_pipeline.py --pack data/processed/demo_grip \
        --steps 60
"""
import argparse
import os
import sys

import torch

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from dataset.build import build                     # noqa: E402
from dataset.loader import make_loader              # noqa: E402
from HOI.configs import RECIPES                     # noqa: E402
from HOI.model.cond import build_cond_mask          # noqa: E402
from HOI.model.coarsenet import OliCoarseNet         # noqa: E402
from HOI.model.process import create_gaussian_diffusion  # noqa: E402


def expected_anchor_frames(valid_len, window, every=30):
    """Frames whose object channels the waypoint mask should hand over."""
    anchors = {0, valid_len - 1}
    anchors |= {t for t in range(every - 1, window, every) if t < valid_len}
    return anchors


def run_recipe(name, recipe, dl, device, steps):
    net = OliCoarseNet(**recipe["model"]).to(device)
    diffusion = create_gaussian_diffusion()
    d_core = net.denoise_fn.d_feats
    print(f"[{name}] denoiser {d_core} in/out, "
          f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M params")

    def forward(batch):
        x = batch["motion"].to(device)
        m = batch["mask"].float().to(device)
        cm = build_cond_mask(x, m, **recipe["cond"])
        return diffusion.training_losses(
            net, x, m, ds=dl.dataset, weights=recipe["weights"], cond_mask=cm,
            text_emb=batch["text_emb"].to(device), text_drop=0.1,
            obj_kpts=batch["obj_kpts"].to(device), bps=batch["bps"].to(device),
            obj_ref_rot=batch["obj_ref_rot"].to(device),
            obj_ref_rot6d=batch["obj_ref_rot6d"].to(device),
            wrist_contact=batch["wrist_contact"].to(device)), cm, m

    b = next(iter(dl))
    torch.manual_seed(0)
    (loss, parts), cm, m = forward(b)
    print(f"[{name}] loss {loss.item():.4f}  " +
          "  ".join(f"{k}={v.item():.3f}" for k, v in parts.items() if not k.startswith("_")))
    assert torch.isfinite(loss)

    given = (cm[..., 0:9] == 0).all(-1)                     # [B, T] object handed over
    for i in range(len(given)):
        got = set(torch.nonzero(given[i]).flatten().tolist())
        exp = expected_anchor_frames(int(m[i].sum()), cm.shape[1],
                                     recipe["cond"].get("waypoint_every", 30))
        assert got == exp, f"anchor frames {sorted(got)} != expected {sorted(exp)}"
    n = sorted(len(expected_anchor_frames(int(v.sum()), cm.shape[1]))
               for v in m)
    print(f"[{name}] sparsity OK: {n} object anchors per sample "
          f"(vs {int(m.sum(1).max())} frames)")

    if steps:
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        first = None
        it = iter(dl)
        for s in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            (loss, _), _, _ = forward(batch)
            opt.zero_grad(); loss.backward(); opt.step()
            first = first if first is not None else loss.item()
        print(f"[{name}] mini-fit {steps} steps: {first:.4f} -> {loss.item():.4f} "
              f"({'falls' if loss.item() < first else 'FLAT?'})")
        assert loss.item() < first, "loss did not fall over the mini-fit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=os.path.join(HOID, "data/processed/demo"))
    ap.add_argument("--recipe", default="waypoint", choices=sorted(RECIPES))
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    if args.rebuild or not os.path.exists(os.path.join(args.pack, "train.npz")):
        build(srcs=[os.path.join(os.path.dirname(HOID), "data/hu_d04_carry/largebox")],
              out=args.pack, object_name="largebox")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dl = make_loader(args.pack, batch_size=8, num_workers=0)
    b = next(iter(dl))
    x = b["motion"]
    raw = dl.dataset.denormalize(x)
    print(f"pack: {len(dl.dataset)} train seqs  motion {tuple(x.shape)}  "
          f"hold {b['wrist_contact'].mean():.2f}  stance {raw[..., 80:84].mean():.2f}  [{device}]")

    run_recipe(args.recipe, RECIPES[args.recipe], dl, device, args.steps)
    print("PIPELINE OK")


if __name__ == "__main__":
    main()
