"""Foot-quality yardstick for fixab checkpoints: sample the same held-out batch
(seed 123, waypoint conditioning) and measure, against GT contact labels,

  slide   mean horizontal sole speed on GT-planted foot-frames (cm/s); GT ~0
  lift    mean per-clip peak sole height on GT-swing frames (cm) -- does the
          foot ever actually leave the ground, or does it glide

    python draft_scripts/foot_metrics.py <ckpt.pt> [<ckpt2.pt> ...]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from sample_fixab import build, PACK                      # noqa: E402

FOOT_BODIES = [6, 12]          # ankle_roll_link L/R
SOLE_BELOW_ANKLE = 0.0650
FPS = 30.0


def foot_stats(net, ds, x, m, feet_gt):
    """feet_gt: [B,T,4] GT contact labels (L-heel,L-tip,R-heel,R-tip)."""
    raw = ds.denormalize(x)
    fk_pos, _ = net._fk_from_repr(raw)
    foot = fk_pos[..., FOOT_BODIES, :]                    # [B,T,2,3]
    sole_z = foot[..., 2] - SOLE_BELOW_ANKLE              # [B,T,2]
    planted = torch.stack([feet_gt[..., 0:2].amax(-1),
                           feet_gt[..., 2:4].amax(-1)], -1) > 0.5   # [B,T,2]
    mm = m.bool()[..., None]
    vel = (foot[:, 1:, :, :2] - foot[:, :-1, :, :2]).norm(dim=-1) * FPS  # [B,T-1,2] m/s
    st = planted[:, 1:] & mm[:, 1:]
    slide = (vel * st).sum() / st.sum().clamp_min(1)
    sw = (~planted) & mm
    z = torch.where(sw, sole_z, torch.full_like(sole_z, -1e9))
    peak = z.amax(dim=1)                                  # [B,2] per-clip peak swing sole z
    ok = peak > -1e8
    lift = peak[ok].mean()
    return slide.item() * 100, lift.item() * 100


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = make_loader(PACK, "test", batch_size=8, window=120, train=False, num_workers=0)
    b = next(iter(ev))
    x_gt = b["motion"].to(dev)
    m = b["mask"].float().to(dev)
    feet_gt = ev.dataset.denormalize(x_gt)[..., R.CONTACT_FEET]
    cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True,
                         start_pose_drop=0.0)
    diffusion = create_gaussian_diffusion(respacing="ddim100")

    for ckpt_path in sys.argv[1:]:
        state = torch.load(ckpt_path, map_location=dev)
        net = build(state.get("mode", "native"), dev)
        net.load_state_dict(state["model"])
        net.eval()
        torch.manual_seed(123)
        with torch.no_grad():
            out = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                                   text_emb=b["text_emb"].to(dev), guidance=1.0,
                                   replace_known=True, bps=b["bps"].to(dev),
                                   obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
        s, l = foot_stats(net, ev.dataset, out, m, feet_gt)
        print(f"{os.path.basename(ckpt_path):34s} slide {s:6.1f} cm/s   swing-peak sole {l:5.1f} cm")
        if ckpt_path == sys.argv[-1]:
            s, l = foot_stats(net, ev.dataset, x_gt, m, feet_gt)
            print(f"{'GT':34s} slide {s:6.1f} cm/s   swing-peak sole {l:5.1f} cm")



if __name__ == "__main__":
    main()
