"""Instrument the runaway: replay the baseline (lr 4e-4, explodes ~step 200)
and print, every 10 steps, per-layer forward stats that discriminate the two
candidate mechanisms:
  - attention entropy collapse  -> per-layer attention logit absmax grows huge
  - LN backward 1/sigma blowup  -> some token's pre-norm feature std -> 0
Also weight norms of the params that go non-finite first (start_conv, layer0).
"""
import os, sys, math
import torch
import torch.nn.functional as F

_HOID = os.path.expanduser("~/projects/HOID")
sys.path.insert(0, _HOID)

from dataset.loader import make_loader
from HOI.configs import RECIPES
from HOI.model.cond import build_cond_mask
from HOI.model.coarsenet import OliCoarseNet
from HOI.model.process import create_gaussian_diffusion

STEPS, BATCH, WINDOW, LR, AUX_WARMUP, CLIP = 300, 16, 120, 4e-4, 1000, 1.0

torch.manual_seed(0)
device = "cuda"
recipe = RECIPES["waypoint"]
dl = make_loader(os.path.join(_HOID, "data/trainsets/omomo_carry"), "train",
                 batch_size=BATCH, window=WINDOW, train=True, num_workers=2)
ev = make_loader(os.path.join(_HOID, "data/trainsets/omomo_carry"), "test",
                 batch_size=8, window=WINDOW, train=False, num_workers=0)
net = OliCoarseNet(**recipe["model"]).to(device)
diffusion = create_gaussian_diffusion()
opt = torch.optim.Adam(net.parameters(), lr=LR)
cond, weights = recipe["cond"], recipe["weights"]

enc = net.denoise_fn.encoder
stats = {}

def probe(i, layer):
    def hook(mod, inp):
        x = inp[0]                       # [B, T+1, 512] residual stream
        std = x.std(dim=-1)              # per-token feature std
        h = layer.norm1(x)
        w, b = layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
        q = F.linear(h, w[:512], b[:512])
        k = F.linear(h, w[512:1024], b[512:1024])
        B, T, _ = q.shape
        q = q.view(B, T, 4, 128).transpose(1, 2)
        k = k.view(B, T, 4, 128).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(128)
        stats[i] = (x.abs().max().item(), std.min().item(), std.max().item(),
                    logits.abs().max().item())
    return hook

for i, layer in enumerate(enc.layers):
    layer.register_forward_pre_hook(probe(i, layer))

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
    loss, _ = diffusion.training_losses(
        net, x, m, ds=dl.dataset, weights=w_now, cond_mask=cm,
        text_emb=b["text_emb"].to(device), text_drop=0.1,
        obj_kpts=b["obj_kpts"].to(device), bps=b["bps"].to(device),
        obj_ref_rot=b["obj_ref_rot"].to(device),
        obj_ref_rot6d=b["obj_ref_rot6d"].to(device),
        wrist_contact=b["wrist_contact"].to(device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for p in net.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            p.grad.nan_to_num_(0.0)
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP).item()
    opt.step()
    if step % 10 == 0 or gn > 10:
        wc = net.denoise_fn.start_conv.weight.norm().item()
        w0 = enc.layers[0].self_attn.in_proj_weight.norm().item()
        line = (f"step {step:3d} loss {loss.item():.3f} gnorm {gn:.2e} "
                f"|Wconv| {wc:.1f} |Win0| {w0:.1f}")
        for i in range(len(enc.layers)):
            xa, smin, smax, la = stats[i]
            line += f" | L{i} x{xa:.0f} s[{smin:.2e},{smax:.0f}] lg{la:.0f}"
        print(line, flush=True)
