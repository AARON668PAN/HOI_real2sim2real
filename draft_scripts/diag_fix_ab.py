"""Stability A/B test on omomo_carry, all three variants under one harness.

  BASE  the current pre-LN nn.TransformerEncoderLayer (control; explodes)
  A     post-LN family, CHOIS-equivalent knobs: norm_first=False, nhead=2
        (head_dim 256 -> softmax temperature 16), conservative q/k init
  B     pre-LN + QK-norm: per-head LayerNorm on q and k before the dot
        product; |logits| <= ~sqrt(d_head), entropy collapse impossible

Same training loop as HOI/train.py (aux warmup, clip, nan_to_num), plus
per-layer attention-logit probes and the seeded held-out eval.

  diag_fix_ab.py {BASE|A|B} [steps]
"""
import math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

_HOID = os.path.expanduser("~/projects/HOID")
sys.path.insert(0, _HOID)

from dataset.loader import make_loader
from HOI.configs import RECIPES
from HOI.model.cond import build_cond_mask
from HOI.model.coarsenet import OliCoarseNet
from HOI.model.process import create_gaussian_diffusion

MODE = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
BATCH = int(os.environ.get("FIXAB_BATCH", 16))
WINDOW, LR, AUX_WARMUP, CLIP = 120, 4e-4, 1000, 1.0
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", 0))
PACK = os.path.join(_HOID, "data/trainsets/omomo_carry")


class QKNormEncoderLayer(nn.Module):
    """Pre-LN block with QK-normed attention. Drop-in for the encoder stack:
    forward(x, src_key_padding_mask=...) like nn.TransformerEncoderLayer.
    Attention is written out by hand so the logits are observable."""

    def __init__(self, d_model=512, nhead=4, d_ff=2048, dropout=0.1):
        super().__init__()
        self.h, self.dh = nhead, d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_norm = nn.LayerNorm(self.dh)
        self.k_norm = nn.LayerNorm(self.dh)
        self.out = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.last_logit = 0.0

    def forward(self, x, src_key_padding_mask=None):
        h = self.norm1(x)
        B, T, D = h.shape
        q, k, v = self.qkv(h).chunk(3, -1)
        q = self.q_norm(q.view(B, T, self.h, self.dh)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.h, self.dh)).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)      # [B,h,T,T]
        self.last_logit = logits.abs().max().item()
        if src_key_padding_mask is not None:
            logits = logits.masked_fill(
                src_key_padding_mask[:, None, None, :], float("-inf"))
        a = self.attn_drop(F.softmax(logits, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop1(self.out(o))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x



class SoftcapEncoderLayer(QKNormEncoderLayer):
    """Mode C: same pre-LN block, raw q/k (no norm); the logits pass through
    cap*tanh(x/cap) (Gemma-2 style). Near-identity below the cap, so attention
    sharpness is preserved; tanh derivative -> 0 near the cap cuts the gradient
    feedback that drives entropy collapse. last_logit records the RAW (pre-cap)
    max so the underlying q.k dynamics stay observable."""
    CAP = 20.0

    def forward(self, x, src_key_padding_mask=None):
        h = self.norm1(x)
        B, T, D = h.shape
        q, k, v = self.qkv(h).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        self.last_logit = logits.abs().max().item()
        logits = self.CAP * torch.tanh(logits / self.CAP)
        if src_key_padding_mask is not None:
            logits = logits.masked_fill(
                src_key_padding_mask[:, None, None, :], float("-inf"))
        a = self.attn_drop(F.softmax(logits, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop1(self.out(o))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, src_key_padding_mask=None):
        for l in self.layers:
            x = l(x, src_key_padding_mask=src_key_padding_mask)
        return x


torch.manual_seed(0)
device = "cuda"
recipe = RECIPES["waypoint"]
dl = make_loader(PACK, "train", batch_size=BATCH, window=WINDOW, train=True, num_workers=2)
ev = make_loader(PACK, "test", batch_size=8, window=WINDOW, train=False, num_workers=0)
net = OliCoarseNet(**recipe["model"]).to(device)

if MODE == "A":
    layer = nn.TransformerEncoderLayer(
        d_model=512, nhead=2, dim_feedforward=2048, dropout=0.1,
        activation="gelu", batch_first=True, norm_first=False)
    net.denoise_fn.encoder = nn.TransformerEncoder(
        layer, num_layers=4, enable_nested_tensor=False).to(device)
    with torch.no_grad():
        std = (2.0 / (512 + 256)) ** 0.5
        for l in net.denoise_fn.encoder.layers:
            nn.init.normal_(l.self_attn.in_proj_weight[:512], 0.0, std)
            nn.init.normal_(l.self_attn.in_proj_weight[512:1024], 0.0, std)
elif MODE == "B":
    net.denoise_fn.encoder = Stack(
        [QKNormEncoderLayer() for _ in range(4)]).to(device)
elif MODE == "C":
    net.denoise_fn.encoder = Stack(
        [SoftcapEncoderLayer() for _ in range(4)]).to(device)
elif MODE != "BASE":
    raise SystemExit(f"unknown mode {MODE}")

diffusion = create_gaussian_diffusion()
opt = torch.optim.Adam(net.parameters(), lr=LR)
cond, weights = recipe["cond"], recipe["weights"]
eval_w = {**weights, "start_pose": cond.get("start_pose", False)}

stats = {}
enc = net.denoise_fn.encoder
if MODE not in ("B", "C"):
    def probe(i, layer):
        def hook(mod, inp):
            x = inp[0]
            h = layer.norm1(x) if getattr(layer, "norm_first", False) else x
            attn = layer.self_attn
            nh = attn.num_heads
            dh = attn.embed_dim // nh
            w, b = attn.in_proj_weight, attn.in_proj_bias
            q = F.linear(h, w[:512], b[:512])
            k = F.linear(h, w[512:1024], b[512:1024])
            B, T, _ = q.shape
            q = q.view(B, T, nh, dh).transpose(1, 2)
            k = k.view(B, T, nh, dh).transpose(1, 2)
            stats[i] = (q @ k.transpose(-1, -2) / math.sqrt(dh)).abs().max().item()
        return hook
    for i, l in enumerate(enc.layers):
        l.register_forward_pre_hook(probe(i, l))

print(f"[fix-ab] mode={MODE} params="
      f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M steps={STEPS}", flush=True)

it = iter(dl)
window_max, n_bad = 0.0, 0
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
    loss, parts = diffusion.training_losses(
        net, x, m, ds=dl.dataset, weights=w_now, cond_mask=cm,
        text_emb=b["text_emb"].to(device), text_drop=0.1,
        obj_kpts=b["obj_kpts"].to(device), bps=b["bps"].to(device),
        obj_ref_rot=b["obj_ref_rot"].to(device),
        obj_ref_rot6d=b["obj_ref_rot6d"].to(device),
        wrist_contact=b["wrist_contact"].to(device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    bad = False
    for p in net.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            bad = True
            p.grad.nan_to_num_(0.0)
    n_bad += bad
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP).item()
    opt.step()
    window_max = max(window_max, gn)
    if step % 50 == 0 or step == 1:
        if MODE in ("B", "C"):
            lg = " ".join(f"L{i}:{l.last_logit:.1f}" for i, l in enumerate(enc.layers))
        else:
            lg = " ".join(f"L{i}:{stats[i]:.0f}" for i in range(len(enc.layers)))
        print(f"step {step:4d}  loss {loss.item():.4f}  gmax50 {window_max:.3e}  "
              f"bad {n_bad}  lg[{lg}]", flush=True)
        window_max, n_bad = 0.0, 0
    sd = os.environ.get("SAVE_DIR")
    if sd and SAVE_EVERY and step % SAVE_EVERY == 0:
        os.makedirs(sd, exist_ok=True)
        torch.save({"step": step, "mode": MODE, "model": net.state_dict()},
                   os.path.join(sd, f"model-{MODE}-{step}.pt"))
    if step % 500 == 0:
        held, hp = diffusion.evaluate(net, ev, device, ds=ev.dataset, seed=0,
                                      waypoint_every=cond.get("waypoint_every", 30),
                                      weights=eval_w)
        hs = "  ".join(f"{k}={v:.3f}" for k, v in hp.items() if not k.startswith("_"))
        print(f"step {step:4d}  HELD-OUT {held:.5f}  {hs}", flush=True)
sd = os.environ.get("SAVE_DIR")
if sd:
    os.makedirs(sd, exist_ok=True)
    torch.save({"step": STEPS, "mode": MODE, "model": net.state_dict()},
               os.path.join(sd, f"model-{MODE}-{STEPS}.pt"))
    print(f"[saved] {sd}/model-{MODE}-{STEPS}.pt", flush=True)
print("[done]", flush=True)
