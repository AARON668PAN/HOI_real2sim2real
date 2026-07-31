"""Train CoarseNet on G1 trajectories.

A lean stand-in for `trainer_interaction_motion_diffusion.py`. That file is 4238 lines
and its `p_losses` slices the SMPL layout unconditionally --- `target[:, :, 12:12+24*3]`,
`hand_idx = [20, 21, 22, 23]` --- with no flag to turn it off, so it cannot be pointed at
a G1 representation without surgery in ~80 places. The denoising architecture itself is
clean and gets reused verbatim, which is also what VLK says they did: "we retain the
Transformer-based denoising architecture".

What is here: the diffusion process (cosine schedule, x0-prediction, the same settings
CoarseNet trains with) and the FK loss. What is deliberately not here yet: BPS object
geometry, CLIP text, waypoints, contact and penetration losses. Those come back once
this converges.

Usage:
  python -m manip.coarsenet.train_coarsenet --overfit 32 --steps 3000      # sanity check
  python -m manip.coarsenet.train_coarsenet --exp-name g1_cnet_v1          # full run
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from manip.coarsenet import repr as R
from manip.coarsenet.dataset import DEFAULT_URDF, G1ObjectTrajDataset
from manip.coarsenet.fk import BODY_NAMES, NUM_JOINTS, ForwardKinematics
from manip.model.transformer_object_motion_cond_diffusion import (
    TransformerDiffusionModel,
    cosine_beta_schedule,
    extract,
)


class G1CoarseNet(torch.nn.Module):
    """x0-prediction diffusion over the 339-D G1 representation."""

    def __init__(
        self,
        d_feats=R.REPR_DIM,
        d_model=512,
        n_dec_layers=4,
        n_head=4,
        d_k=256,
        d_v=256,
        max_timesteps=121,
        timesteps=1000,
        urdf=DEFAULT_URDF,
    ):
        super().__init__()
        self.d_feats = d_feats
        self.denoise_fn = TransformerDiffusionModel(
            d_input_feats=d_feats,  # unconditional for now: no condition channels
            d_feats=d_feats,
            d_model=d_model,
            n_dec_layers=n_dec_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            max_timesteps=max_timesteps,
        )

        # cosine_beta_schedule builds in float64; keep the maths there, store float32
        # so q_sample doesn't silently promote the batch and trip the conv layers.
        betas = cosine_beta_schedule(timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).float()
        betas = betas.float()
        self.num_timesteps = int(timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())

        # Kept on the module so the FK loss runs on whatever device the model is on.
        self.fk = ForwardKinematics(urdf, body_names=BODY_NAMES)

    def q_sample(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def fk_loss(self, x0, ds):
        """Pull the predicted body positions onto FK of the predicted joint angles.

        This is the term VLK adds. Both halves come out of the same prediction, so it
        constrains the network against itself rather than against the data --- what it
        buys is that `p` stops drifting away from a pose the robot can actually hold.
        """
        raw = ds.denormalize(x0)
        q = torch.atan2(raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS])
        pos = raw[..., R.BODY_POS].reshape(*raw.shape[:-1], -1, 3)
        rot6d = raw[..., R.BODY_ROT6D].reshape(*raw.shape[:-1], -1, 6)

        # The root pose is not predicted separately: body 0 *is* the pelvis.
        import pytorch3d.transforms as transforms

        root_rot = transforms.rotation_6d_to_matrix(rot6d[..., 0, :])
        root_quat = transforms.matrix_to_quaternion(root_rot)
        fk_pos, _ = self.fk(pos[..., 0, :], root_quat, q)
        return F.l1_loss(pos, fk_pos)

    def forward(self, x_start, mask, ds=None, loss_w_fk=0.0):
        bs = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (bs,), device=x_start.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)

        # `padding_mask` is BS X 1 X (T+1): the transformer prepends a token for t.
        padding_mask = torch.cat(
            [torch.ones(bs, 1, device=mask.device), mask], dim=1
        )[:, None, :]
        # `condition` is concatenated onto the input channels; a zero-width tensor is
        # how "no conditioning" is expressed without touching the architecture.
        cond = x_noisy.new_zeros(bs, x_noisy.shape[1], 0)
        x0 = self.denoise_fn(x_noisy, t, cond, padding_mask=padding_mask)

        w = mask[:, :, None]
        loss = (F.l1_loss(x0, x_start, reduction="none") * w).sum() / w.sum().clamp_min(1) / x_start.shape[-1]

        parts = {"diffusion": loss.detach()}
        if loss_w_fk > 0 and ds is not None:
            fk = self.fk_loss(x0, ds)
            parts["fk"] = fk.detach()
            loss = loss + loss_w_fk * fk
        return loss, parts

    @torch.no_grad()
    def sample(self, shape, device):
        x = torch.randn(shape, device=device)
        mask = torch.ones(shape[0], shape[1], device=device)
        padding_mask = torch.cat([torch.ones(shape[0], 1, device=device), mask], dim=1)[:, None, :]
        cond = x.new_zeros(shape[0], shape[1], 0)
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x0 = self.denoise_fn(x, t, cond, padding_mask=padding_mask)
            a_t = extract(self.alphas_cumprod, t, x.shape)
            if i > 0:
                a_prev = extract(self.alphas_cumprod, t - 1, x.shape)
                eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            else:
                x = x0
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default="./data/g1_omomo")
    ap.add_argument("--exp-name", default="g1_cnet_debug")
    ap.add_argument("--project", default="./experiments")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--loss-w-fk", type=float, default=0.0)
    ap.add_argument("--overfit", type=int, default=0,
                    help="train on this many windows only, to check the loss can fall")
    ap.add_argument("--min-lift", type=float, default=0.0,
                    help="keep only windows where the object rises at least this far (m). "
                         "Most OMOMO largebox windows never leave the floor, so an "
                         "overfit run without this learns approaching, not carrying.")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = G1ObjectTrajDataset(True, args.data_folder, window=args.window)

    if args.min_lift > 0:
        keep = []
        for idx, start, end in ds.windows:
            z = ds.data_dict[idx]["qpos"][start:end, 38]  # object height
            if z.max() - z.min() >= args.min_lift:
                keep.append((idx, start, end))
        print(f"lift filter >= {args.min_lift} m: {len(keep)}/{len(ds.windows)} windows kept")
        ds.windows = keep

    if args.overfit:
        ds_train = Subset(ds, list(range(min(args.overfit, len(ds)))))
        print(f"OVERFIT MODE: {len(ds_train)} windows")
    else:
        ds_train = ds
        print(f"{len(ds_train)} windows over {len(ds.data_dict)} sequences")

    loader = DataLoader(
        ds_train,
        batch_size=min(args.batch_size, len(ds_train)),
        shuffle=True,
        num_workers=0 if args.overfit else 4,
        drop_last=len(ds_train) >= args.batch_size,
        persistent_workers=not args.overfit,
    )

    model = G1CoarseNet(max_timesteps=args.window + 1).to(args.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model {n_params / 1e6:.1f}M params   repr_dim {R.REPR_DIM}   window {args.window}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_dir = os.path.join(args.project, args.exp_name)
    os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)

    step, t0, run = 0, time.time(), []
    it = iter(loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        x = batch["motion"].to(args.device)
        mask = batch["mask"].to(args.device)

        loss, parts = model(x, mask, ds=ds, loss_w_fk=args.loss_w_fk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run.append(loss.item())
        step += 1
        if step % args.log_every == 0:
            extra = "  ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
            # flush: stdout is block-buffered when redirected to a file, so without this a
            # backgrounded run looks silent for its whole duration even though it is fine.
            print(f"step {step:7d}   loss {sum(run) / len(run):.5f}   {extra}   "
                  f"{(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
            run = []
        if step % args.save_every == 0 or step == args.steps:
            p = os.path.join(out_dir, "weights", f"model-{step}.pt")
            torch.save({"step": step, "model": model.state_dict(), "args": vars(args)}, p)
            print(f"  saved {p}", flush=True)

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
