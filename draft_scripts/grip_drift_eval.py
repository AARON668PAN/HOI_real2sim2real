"""Grip-rigidity yardstick: sample from a checkpoint and measure, inside GT-labeled
hold segments, how far the object's origin drifts in each wrist's frame from its
first-contact anchor. GT rows measure the demonstrations themselves -- after the
transition-trim work they should collapse to a few cm, which is what makes the
labels trustworthy as gates.

    python draft_scripts/grip_drift_eval.py <ckpt.pt> [pack]
"""
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.configs import RECIPES                           # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.coarsenet import OliCoarseNet              # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402


def grip_drift(net, ds, x, gate, m):
    raw = ds.denormalize(x)
    fk_pos, fk_rot = net._fk_from_repr(raw)
    wp, wr = fk_pos[..., HAND_BODIES, :], fk_rot[..., HAND_BODIES, :, :]
    rel = torch.einsum("bthj,bthjm->bthm", raw[..., R.OBJ_TRANS][:, :, None] - wp, wr)
    t0 = gate.argmax(dim=1)
    anchor = rel.gather(1, t0[:, None, :, None].expand(-1, 1, -1, 3))
    d = (rel - anchor).norm(dim=-1) * gate
    return (d.sum() / gate.sum().clamp_min(1)).item(), d.max().item()


def main():
    ckpt = sys.argv[1]
    pack = sys.argv[2] if len(sys.argv) > 2 else "data/processed/demo_grip"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = make_loader(pack, "test", batch_size=8, window=120, train=False, num_workers=0)
    b = next(iter(ev))
    x_gt = b["motion"].to(dev)
    m = b["mask"].float().to(dev)
    gate = b["wrist_contact"].to(dev) * m[..., None]
    torch.manual_seed(7)
    cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True,
                         start_pose_drop=0.0)

    net = OliCoarseNet(**RECIPES["waypoint"]["model"]).to(dev)
    net.load_state_dict(torch.load(ckpt, map_location=dev)["model"])
    net.eval()
    diffusion = create_gaussian_diffusion(respacing="ddim100")
    torch.manual_seed(123)
    with torch.no_grad():
        out = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                               text_emb=b["text_emb"].to(dev), guidance=1.0,
                               replace_known=True, bps=b["bps"].to(dev),
                               obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
    sm, sx = grip_drift(net, ev.dataset, out, gate, m)
    gm, gx = grip_drift(net, ev.dataset, x_gt, gate, m)
    print(f"sample: grip drift mean {sm*100:.2f} cm  max {sx*100:.2f} cm")
    print(f"GT    : grip drift mean {gm*100:.2f} cm  max {gx*100:.2f} cm")


if __name__ == "__main__":
    main()
