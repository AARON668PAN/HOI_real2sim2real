"""Reproduce the non-finite gradients of the waypoint_omomo_carry run and
attribute them per loss term.

Replays train.py exactly (seed 0, same loader construction order, same RNG
draw order: randint -> randn_like -> model forward) so the poison batch lands
on the same step. Each step does one forward, then backprops every term
SEPARATELY (retain_graph) to see which one produces NaN/Inf grads and in
which parameters, then applies the real combined update (nan_to_num + clip +
Adam) so the model trajectory matches the original run.
"""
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
from HOI.model.losses import aux_losses

PACK = os.path.join(_HOID, "data/trainsets/omomo_carry")
STEPS, BATCH, LR, WINDOW = 600, 16, 4e-4, 120
AUX_WARMUP, CLIP = 1000, 1.0

torch.manual_seed(0)
device = "cuda"
recipe = RECIPES["waypoint"]

dl = make_loader(PACK, "train", batch_size=BATCH, window=WINDOW, train=True, num_workers=2)
ev = make_loader(PACK, "test", batch_size=8, window=WINDOW, train=False, num_workers=0)
net = OliCoarseNet(**recipe["model"]).to(device)
diffusion = create_gaussian_diffusion()
opt = torch.optim.Adam(net.parameters(), lr=LR)
cond, weights = recipe["cond"], recipe["weights"]

def grad_report():
    """(finite total norm, n bad params, bad names, worst finite |g|)."""
    tot, bad, worst = 0.0, [], 0.0
    for n, p in net.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        fin = torch.isfinite(g)
        if not fin.all():
            bad.append(n)
        gf = g[fin]
        if gf.numel():
            tot += gf.pow(2).sum().item()
            worst = max(worst, gf.abs().max().item())
    return tot ** 0.5, bad, worst

it = iter(dl)
for step in range(1, STEPS + 1):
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

    # Inline copy of HOIDiffusion.training_losses, same RNG op order.
    t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device).long()
    noise = torch.randn_like(x)
    x_t = diffusion.q_sample(x, t, noise=noise)
    y = dict(mask=m, x_cond=x, cond_mask=cm,
             text_emb=b["text_emb"].to(device), text_drop=0.1,
             bps=b["bps"].to(device), obj_ref_rot6d=b["obj_ref_rot6d"].to(device))
    x0 = diffusion._wrap_model(net)(x_t, t, y=y)
    w = m[:, :, None]
    L_diff = (F.l1_loss(x0, x, reduction="none") * w).sum() / w.sum().clamp_min(1) / x.shape[-1]
    aux = aux_losses(net, x0, x, m, dl.dataset, b["obj_kpts"].to(device), w_now,
                     b["obj_ref_rot"].to(device),
                     wrist_contact=b["wrist_contact"].to(device))
    terms = {"L_diff": L_diff}
    terms.update({k: v for k, v in aux.items() if not k.startswith("_")})
    total = L_diff
    for k, v in aux.items():
        if not k.startswith("_"):
            total = total + w_now[f"w_{k[2:]}"] * v

    # Per-term attribution.
    per = {}
    for name, term in terms.items():
        opt.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        per[name] = grad_report()
    any_bad = any(v[1] for v in per.values())

    # Real combined update, matching train.py.
    opt.zero_grad(set_to_none=True)
    total.backward()
    tot_norm, tot_bad, tot_worst = grad_report()
    for p in net.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            p.grad.nan_to_num_(0.0)
    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
    opt.step()

    x0max = x0.abs().max().item()
    if any_bad or tot_bad or step % 50 == 0 or step == 1 or tot_norm > 50:
        ts = t.sort().values.tolist()
        msg = (f"step {step:4d}  loss {total.item():.4f}  |x0|max {x0max:.1f}  "
               f"combined: norm {tot_norm:.2e} bad {len(tot_bad)}  t={ts}")
        for name, (nrm, bad, worst) in per.items():
            msg += f"\n    {name:10s} norm {nrm:.3e}  worstfin {worst:.2e}  bad {len(bad)}"
            if bad:
                msg += "  -> " + ", ".join(bad[:6])
        if tot_bad:
            msg += "\n    combined bad params: " + ", ".join(tot_bad[:10])
        print(msg, flush=True)
