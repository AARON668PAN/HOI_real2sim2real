"""Smoke: the sampling-time guidance terms `lock` (in-hand rigid lock vs frame 0)
and `feet` (ankles pinned to frame 0) are finite, differentiable, and their
gradients reach the joint / root channels. Run on py_limx:

    MUJOCO_GL=egl python draft_scripts/smoke_guidance_terms.py <ckpt> <pack>
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "draft_scripts"))

from dataset import representation as R                      # noqa: E402
from dataset.loader import make_loader                       # noqa: E402
from HOI.model.cond import build_cond_mask                   # noqa: E402
from HOI.model.process import guidance_loss                  # noqa: E402
from sample_fixab import build                               # noqa: E402

CKPT, PACK = sys.argv[1], sys.argv[2]
dev = "cuda"
state = torch.load(CKPT, map_location=dev)
net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model"))
net.load_state_dict(state["model"])
net.eval()
ev = make_loader(PACK, "test", batch_size=4, window=120, train=False, num_workers=0)
ds = ev.dataset
b = next(iter(ev))
x = b["motion"].to(dev)
cm = build_cond_mask(x, b["mask"].to(dev), waypoint_every=30, start_pose=True).to(dev)
hs = 0 if b["wrist_contact"][0][0, 0] > 0.5 else 1
mean, std = ds.mean.to(dev), ds.std.to(dev)

# Per clip, own hand side: lock on GT should be ~0 on a rigid hold
for i in range(x.shape[0]):
    hsi = 0 if b["wrist_contact"][i][0, 0] > 0.5 else 1
    held = b["wrist_contact"][i][:, hsi].float().mean().item()
    _, pi = guidance_loss(x[i:i + 1], ds, net.fk, x[i:i + 1], cm[i:i + 1],
                          w_hand=0.0, hand_side=hsi, w_lock=1.0, w_feet=1.0)
    # position-only part of the lock, in cm, for the record (GRAIL carves are not rigid)
    from HOI.utils.fk import HAND_BODIES
    from retargeting.utils.fakebox import PALM_OFF
    with torch.no_grad():
        raw_i = ds.denormalize(x[i:i + 1])
        q = R.fold_to_joint_range(R.atan2_stable(raw_i[..., R.JOINT_SIN], raw_i[..., R.JOINT_COS]))
        rq = R._mat_to_quat_wxyz(R._6d_to_mat(raw_i[..., R.ROOT_ROT6D]))
        fp, fr = net.fk.to(dev)(raw_i[..., R.ROOT_POS], rq, q)
        hb = HAND_BODIES[hsi]
        palm = fp[..., hb, :] + torch.einsum("btij,j->bti", fr[..., hb, :, :], PALM_OFF.to(fp))
        xl = torch.einsum("btj,btjm->btm", raw_i[..., R.OBJ_TRANS] - palm, fr[..., hb, :, :])
        pos_cm = (xl - xl[:, :1]).norm(dim=-1).mean().item() * 100
    print(f"clip {i} {b['name'][i]} hand={hsi} held_frac={held:.2f} "
          f"lock={pi['lock'].item():.4f} (pos drift {pos_cm:.1f} cm) feet={pi['feet'].item():.4f}")

# GT trajectory: every term should be ~0 for lock (rigid hold) and small for feet
x0 = x.clone().requires_grad_(True)
total, parts = guidance_loss(x0, ds, net.fk, x, cm, w_floor=1.0, w_way=0.3,
                             w_hand=0.0, hand_side=hs, w_lock=1.0, w_feet=1.0)
print("GT   :", {k: round(v.item(), 4) for k, v in parts.items()})

# Perturbed: shift the whole body root by 20 cm in x (denormalised), keep the object
raw = ds.denormalize(x).clone()
raw[..., R.ROOT_POS.start] += 0.2
xp = ((raw - mean) / std).detach().requires_grad_(True)
total, parts = guidance_loss(xp, ds, net.fk, x, cm, w_floor=1.0, w_way=0.3,
                             w_hand=0.0, hand_side=hs, w_lock=1.0, w_feet=1.0)
print("root+20cm:", {k: round(v.item(), 4) for k, v in parts.items()})
for name in ("lock", "feet"):
    g = torch.autograd.grad(parts[name], xp, retain_graph=True)[0]
    assert torch.isfinite(g).all(), name
    gj = g[..., R.JOINT_SIN].abs().mean().item() + g[..., R.JOINT_COS].abs().mean().item()
    gr = g[..., R.ROOT_POS].abs().mean().item()
    go = g[..., R.OBJ_TRANS].abs().mean().item()
    print(f"grad[{name}]  joints {gj:.2e}  root {gr:.2e}  obj {go:.2e}  rms {g.pow(2).mean().sqrt().item():.2e}")
print("OK")
