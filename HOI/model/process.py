"""The diffusion process, built on the vendored guided-diffusion package
(HOI/diffusion). This file owns everything that is HOID-specific about training
and sampling; the vendor package stays verbatim.

    net = OliCoarseNet(**recipe["model"])
    diffusion = create_gaussian_diffusion()               # training: all 1000 steps
    loss, parts = diffusion.training_losses(net, x, mask, ds=ds, weights=w, ...)

    diffusion = create_gaussian_diffusion(respacing="ddim20")   # sampling
    x = diffusion.sample(net, shape, device, x_known=..., cond_mask=..., guide={...})

Adopted sampling scheme (2026-09-03/04): the given entries (start pose, object
position waypoints) are re-imposed on every DDIM step (vendor hook denoised_fn,
CHOIS's convention), and on every step the imposed x0 prediction is optimised
in-loop -- Adam on x0 against the metric `guidance_loss` (hand-object lock, feet
pinned, waist roll/pitch pulled to 0, whole-body smoothness), imposed entries
frozen, the correction carried across steps (warm start).
"""
import torch

from dataset import representation as R
from HOI.diffusion import gaussian_diffusion as gd
from HOI.diffusion.respace import SpacedDiffusion, space_timesteps

from .cond import build_cond_mask
from .losses import aux_losses

ANKLE_ROLL = [6, 12]  # left/right ankle_roll_link in BODY_NAMES
# FK gives body origins, not surfaces: the sole sits 6.5 cm below the
# ankle_roll_link origin (measured in MuJoCo), so floor terms must subtract this.
SOLE_BELOW_ANKLE = 0.0650


def guidance_loss(x0, ds, fk, w_floor=1.0, w_lock=0.0, hand_side=0, w_feet=0.0,
                  w_posture=0.0, posture_joints=("waist_roll", "waist_pitch"),
                  w_smooth=0.0, w_smooth_obj=0.0):
    """Differentiable constraints on a predicted clean trajectory, for the in-loop
    optimisation at sampling time. Returns (total, parts), everything metric.

      floor    soles below the ground, one-sided (never penalises being above).
      lock     rigid in-hand lock: the object's pose in the holding palm's frame
               (position, and relative rotation R_w^T R_obj) on every frame vs
               frame 0 -- the given grasp (start pose + object are both imposed
               there). Same quantity as the training L_in_hand.
      feet     in-place manipulation: both ankle positions on every frame vs their
               frame-0 positions, metres.
      posture  mean |q| (radians) of the `posture_joints` (name prefixes; the
               adopted set is waist roll + pitch, yaw stays free) -- against the
               torso sway (2026-09-04, the user's ask).
      smooth   whole-body smoothness: squared velocity + acceleration of the joint
               (sin, cos) channels and of the root position.
      smooth_obj  the same on the OBJECT position (2026-09-04): with sparse imposed
               waypoints the model's own path can miss them and the object then
               jumps onto the waypoint for one frame (the "flash"); smoothing the
               path through the fixed waypoints makes the lock drag the hand along. Squared, not L1 -- L1
               velocity is total variation, indifferent between a one-frame step
               and a ramp. On the (sin, cos) embedding, not on atan2 angles --
               pushing the pair toward zero norm flips the angle.

    Positions come from FK of the predicted joint angles, not from the predicted
    body-position heads: FK is the half the robot can actually hold.
    """
    # Pin the device: `.to()` on a module is in-place and other code moves this
    # same FK object between devices.
    fk = fk.to(x0.device)
    raw = ds.denormalize(x0)
    parts = {}

    q = R.fold_to_joint_range(R.atan2_stable(
        raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS]))
    root_quat = R._mat_to_quat_wxyz(R._6d_to_mat(raw[..., R.ROOT_ROT6D]).detach())
    fk_pos, fk_rot = fk(raw[..., R.ROOT_POS], root_quat, q)    # [B, T, 32, 3], [B, T, 32, 3, 3]

    sole_z = fk_pos[..., ANKLE_ROLL, 2] - SOLE_BELOW_ANKLE
    parts["floor"] = torch.minimum(sole_z, torch.zeros_like(sole_z)).abs().mean()

    # The Euclidean norm's gradient at the origin is NaN; the epsilon keeps it
    # differentiable when a sample already satisfies a term.
    def safe_norm(v):
        return (v.pow(2).sum(dim=-1) + 1e-12).sqrt()

    if w_lock > 0:
        from HOI.utils.fk import HAND_BODIES
        from retargeting.utils.fakebox import PALM_OFF
        hb = HAND_BODIES[int(hand_side)]
        wr = fk_rot[..., hb, :, :]                                              # [B,T,3,3]
        palm = fk_pos[..., hb, :] + torch.einsum("btij,j->bti", wr, PALM_OFF.to(fk_pos))
        obj = raw[..., R.OBJ_TRANS]
        xl = torch.einsum("btj,btjm->btm", obj - palm, wr)                      # object in palm frame
        # The rot6d channels are relative to obj_ref; the constant right factor
        # cancels in the difference below (Frobenius is right-invariant).
        r_rel = torch.einsum("btji,btjk->btik", wr, R._6d_to_mat(raw[..., R.OBJ_ROT6D]))
        parts["lock"] = ((xl - xl[:, :1].detach()).abs().mean(dim=-1).mean()
                         + (r_rel - r_rel[:, :1].detach()).abs().mean(dim=(-1, -2)).mean())

    if w_feet > 0:
        feet = fk_pos[..., ANKLE_ROLL, :]                                       # [B,T,2,3]
        parts["feet"] = safe_norm(feet - feet[:, :1].detach()).mean()

    if w_posture > 0:
        from HOI.utils.fk import JOINT_NAMES
        pj = [i for i, n in enumerate(JOINT_NAMES)
              if any(n.startswith(p) for p in posture_joints)]
        parts["posture"] = q[..., pj].abs().mean()

    if w_smooth > 0:
        # x50 keeps the magnitude near an L1 version at typical values.
        rp = raw[..., R.ROOT_POS]
        sc = torch.cat([raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS]], dim=-1)
        vq, vr = sc[:, 1:] - sc[:, :-1], rp[:, 1:] - rp[:, :-1]
        aq, ar = vq[:, 1:] - vq[:, :-1], vr[:, 1:] - vr[:, :-1]
        parts["smooth"] = 50.0 * (vq.pow(2).mean() + vr.pow(2).mean() + aq.pow(2).mean() + ar.pow(2).mean())

    if w_smooth_obj > 0:
        # position AND rot6d channels: an imposed END attitude otherwise arrives as a
        # one-frame twist of the box that the hand does not follow (measured 24 deg).
        op = torch.cat([raw[..., R.OBJ_TRANS], raw[..., R.OBJ_ROT6D]], dim=-1)
        vo = op[:, 1:] - op[:, :-1]
        ao = vo[:, 1:] - vo[:, :-1]
        parts["smooth_obj"] = 50.0 * (vo.pow(2).mean() + ao.pow(2).mean())

    total = w_floor * parts["floor"]
    for name, wt in (("lock", w_lock), ("feet", w_feet), ("posture", w_posture), ("smooth", w_smooth),
                     ("smooth_obj", w_smooth_obj)):
        if name in parts:
            total = total + wt * parts[name]
    return total, parts


class _TrackT(torch.nn.Module):
    """Records the timestep of the latest forward, so a denoised_fn (which only
    receives x0) can know where in the DDIM chain it is."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.t = None

    def forward(self, x, t, **kw):
        self.t = int(t[0].item())
        return self.model(x, t, **kw)


class HOIDiffusion(SpacedDiffusion):
    """SpacedDiffusion with HOID's loss, evaluation and sampling front-end."""

    def training_losses(self, model, x_start, mask, *, ds=None, weights=None,
                        cond_mask=None, text_emb=None, text_drop=0.0,
                        obj_kpts=None, bps=None,
                        obj_ref_rot=None, obj_ref_rot6d=None,
                        wrist_contact=None, t=None, noise=None):
        """Masked L1 on the x0 prediction + the geometric aux losses.

        Draws t and noise itself when not given, in exactly this order -- the
        seeded evaluation (and comparability with earlier held-out curves)
        depends on the draw order never changing.
        """
        weights = weights or {}
        bs = x_start.shape[0]
        if t is None:
            t = torch.randint(0, self.num_timesteps, (bs,),
                              device=x_start.device).long()
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise=noise)

        y = dict(mask=mask, x_cond=x_start, cond_mask=cond_mask,
                 text_emb=text_emb, text_drop=text_drop, bps=bps,
                 obj_ref_rot6d=obj_ref_rot6d)
        x0 = self._wrap_model(model)(x_t, t, y=y)
        if weights.get("inpaint") and cond_mask is not None:
            # Training-time inpainting: the GIVEN entries are not the model's to
            # predict. Replace them with the given values before any loss, so
            # the L1 scores only the unknown entries and the geometric terms see
            # the exact given object -- the body is trained to be consistent
            # with an object the sampler imposes the same way.
            x0 = (1.0 - cond_mask) * x_start + cond_mask * x0

        w = mask[:, :, None]
        loss = (torch.nn.functional.l1_loss(x0, x_start, reduction="none")
                * w).sum() / w.sum().clamp_min(1) / x_start.shape[-1]

        parts = {"L_diff": loss.detach()}
        for k, v in aux_losses(model, x0, x_start, mask, ds, obj_kpts, weights,
                               obj_ref_rot, wrist_contact=wrist_contact).items():
            parts[k] = v.detach()
            loss = loss + weights[f"w_{k[2:]}"] * v   # "L_fk" -> w_fk
        return loss, parts

    @torch.no_grad()
    def evaluate(self, model, loader, device, ds, max_batches=20, seed=0,
                 cond=None, weights=None):
        """Mean loss on a held-out split, with the diffusion draw pinned.

        Seeded so every evaluation asks the same question (t and noise are drawn
        inside training_losses); the RNG state is saved and restored so this never
        perturbs the training stream. Conditions exactly as training (`cond`, the
        recipe's cond dict) with the start-pose drop pinned to 0.

        Returns (mean_total, mean_parts). `mean_parts` are unweighted term
        values (same keys as training_losses); `mean_total` is the weighted sum.
        """
        was_training = model.training
        model.eval()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)
        cond = dict(cond or {}, start_pose_drop=0.0)

        total, n, parts_sum = 0.0, 0, {}
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x = batch["motion"].to(device)
            m = batch["mask"].to(device)
            cm = build_cond_mask(x, m, **cond) if model.conditional else None
            loss, parts = self.training_losses(
                model, x, m, ds=ds, weights=weights,
                cond_mask=cm, text_emb=batch["text_emb"].to(device), text_drop=0.0,
                obj_kpts=batch["obj_kpts"].to(device), bps=batch["bps"].to(device),
                obj_ref_rot=batch["obj_ref_rot"].to(device),
                obj_ref_rot6d=batch["obj_ref_rot6d"].to(device),
                wrist_contact=batch["wrist_contact"].to(device))
            total += loss.item()
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v.item()
            n += 1

        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if was_training:
            model.train()
        n = max(n, 1)
        return total / n, {k: v / n for k, v in parts_sum.items()}

    def sample(self, model, shape, device, x_known, cond_mask, text_emb=None,
               bps=None, obj_ref_rot6d=None, replace_mask=None,
               guide=None, guide_steps=20, guide_iters=100, guide_lr=0.05,
               progress=False):
        """DDIM (eta=0) sampling with the HOID conditioning stack.

        The known entries (`x_known` where `cond_mask` == 0) are re-imposed on
        every denoising step; `replace_mask` (0 = impose) decouples what is
        IMPOSED from what was CONDITIONED on (conditioning must match training).

        `guide` (a dict of guidance_loss weights, e.g. dict(w_lock=5, w_feet=1,
        w_smooth=20, w_posture=1, hand_side=0)) switches on the in-loop
        optimisation: on the last `guide_steps` DDIM steps (>= chain length:
        every step) the imposed x0 prediction gets `guide_iters` Adam iterations
        at `guide_lr` (normalised units), imposed entries frozen, and the
        accumulated correction is carried to the next step -- DDIM's eps
        re-estimation alone keeps only ~10% of an x0 correction in x_{t-1}.
        """
        noise = torch.randn(shape, device=device)
        mask = torch.ones(shape[0], shape[1], device=device)
        y = dict(mask=mask, x_cond=x_known, cond_mask=cond_mask,
                 text_emb=text_emb, bps=bps, obj_ref_rot6d=obj_ref_rot6d)

        rm = cond_mask if replace_mask is None else replace_mask
        impose = lambda x0: (1.0 - rm) * x_known + rm * x0
        denoised_fn = impose
        m = model
        self._last_guidance = {}
        if guide:
            m = _TrackT(model)
            ds, fk, weights = guide["ds"], model.fk, {k: v for k, v in guide.items() if k != "ds"}
            # _TrackT sits inside SpacedDiffusion's wrapper and sees ORIGINAL
            # timesteps (0..999); "last guide_steps DDIM steps" is t below the
            # original timestep of DDIM index guide_steps.
            tmap = self.timestep_map
            thr = int(tmap[guide_steps]) if guide_steps < len(tmap) else 10 ** 9
            delta = None

            def denoised_fn(x0, _m=m):
                nonlocal delta
                if _m.t is not None and _m.t < thr:
                    # optimise the IMPOSED x0: the raw prediction is untrained on
                    # the given entries, and frame 0 is the reference of the
                    # lock/feet terms.
                    x0 = impose(x0)
                    if delta is not None:
                        x0 = x0 + delta
                    z = self._optimise_x0(x0, ds, fk, weights, guide_iters, guide_lr, rm)
                    delta = (delta if delta is not None else 0) + (z - x0)
                    x0 = z
                return impose(x0)

        x = self.ddim_sample_loop(
            m, shape, noise=noise, clip_denoised=False, denoised_fn=denoised_fn,
            model_kwargs={"y": y}, device=device, progress=progress, eta=0.0)
        if self._last_guidance:
            print("  guidance at the final step:  "
                  + "  ".join(f"{k} {v.item() * 100:.2f} cm"
                              for k, v in self._last_guidance.items()))
        return x

    def _optimise_x0(self, x0, ds, fk, weights, iters, lr, gate):
        """In-loop optimisation of a predicted clean trajectory: Adam on x0
        (normalised units) against the metric guidance_loss; entries the sampler
        imposes (gate == 0) are frozen. Returns the optimised x0 (detached)."""
        with torch.enable_grad():
            z = x0.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr)
            parts = {}
            for _ in range(int(iters)):
                total, parts = guidance_loss(z, ds, fk, **weights)
                opt.zero_grad()
                total.backward()
                z.grad.mul_(gate)
                opt.step()
            self._last_guidance = {k: v.detach() for k, v in parts.items()}
        return z.detach()


def create_gaussian_diffusion(steps=1000, respacing=""):
    """Training wants respacing='' (all steps); sampling passes e.g. 'ddim20'.
    The denoiser always sees original 0..999 timestep values -- SpacedDiffusion's
    wrapped model remaps them -- so one checkpoint serves every respacing.
    """
    betas = gd.get_named_beta_schedule("cosine", steps)
    if not respacing:
        respacing = [steps]
    return HOIDiffusion(
        use_timesteps=space_timesteps(steps, respacing),
        betas=betas,
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.FIXED_SMALL,
        loss_type=gd.LossType.MSE,    # nominal; training_losses above overrides
    )
