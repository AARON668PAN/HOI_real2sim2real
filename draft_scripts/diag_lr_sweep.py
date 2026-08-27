"""Test whether the step-~240 gradient runaway is an optimization-schedule
problem: same seed/stream as train.py, combined loss only, report the grad
norm BEFORE clipping every step. Usage: diag_lr_sweep.py LR WARMUP STEPS."""
import os, sys
import torch
import torch.nn.functional as F

_HOID = os.path.expanduser("~/projects/HOID")
sys.path.insert(0, _HOID)

from dataset.loader import make_loader
from HOI.configs import RECIPES
from HOI.model.cond import build_cond_mask
from HOI.model.coarsenet import OliCoarseNet
from HOI.model.process import create_gaussian_diffusion

LR, WARMUP, STEPS = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
BATCH, WINDOW, AUX_WARMUP, CLIP = 16, 120, 1000, 1.0

torch.manual_seed(0)
device = "cuda"
recipe = RECIPES["waypoint"]
dl = make_loader(PACK if (PACK := os.path.join(_HOID, "data/trainsets/omomo_carry")) else None,
                 "train", batch_size=BATCH, window=WINDOW, train=True, num_workers=2)
ev = make_loader(PACK, "test", batch_size=8, window=WINDOW, train=False, num_workers=0)
net = OliCoarseNet(**recipe["model"]).to(device)
diffusion = create_gaussian_diffusion()
opt = torch.optim.Adam(net.parameters(), lr=LR)
cond, weights = recipe["cond"], recipe["weights"]

it = iter(dl)
window_max, n_bad_steps = 0.0, 0
for step in range(1, STEPS + 1):
    lr_now = LR * min(1.0, step / WARMUP) if WARMUP > 0 else LR
    for g in opt.param_groups:
        g["lr"] = lr_now
    try:
        b = next(it)
    except StopIteration:
        it = iter(dl)
        b = next(it)
    x = b["motion"].to(device)
    m = b["mask"].float().to(device)
    cm = build_cond_mask(x, m, **cond)
    scale = min(1.0, step / float(AUX_WARMUP))
    w_now = {k: (v * scale if k.startswith("w_") else v) for k, v in weights.items()}
    loss, parts = diffusion.training_losses(
        net, x, m, ds=dl.dataset, weights=w_now, cond_mask=cm,
        text_emb=b["text_emb"].to(device), text_drop=0.1,
        obj_kpts=b["obj_kpts"].to(device), bps=b["bps"].to(device),
        obj_ref_rot=b["obj_ref_rot"].to(device),
        obj_ref_rot6d=b["obj_ref_rot6d"].to(device),
        wrist_contact=b["wrist_contact"].to(device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    bad = sum(0 if torch.isfinite(p.grad).all() else 1
              for p in net.parameters() if p.grad is not None)
    if bad:
        n_bad_steps += 1
        for p in net.parameters():
            if p.grad is not None:
                p.grad.nan_to_num_(0.0)
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP).item()
    opt.step()
    window_max = max(window_max, gn)
    if step % 50 == 0:
        print(f"step {step:5d}  loss {loss.item():.4f}  gnorm_max50 {window_max:.3e}  "
              f"bad_steps {n_bad_steps}", flush=True)
        window_max, n_bad_steps = 0.0, 0
print("[done]", flush=True)
