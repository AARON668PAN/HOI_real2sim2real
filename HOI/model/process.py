"""The diffusion process, built on the vendored guided-diffusion package
(HOI/diffusion). This file owns everything that is HOID-specific about training
and sampling; the vendor package stays verbatim.

    net = OliCoarseNet(**recipe["model"])
    diffusion = create_gaussian_diffusion()               # training: all 1000 steps
    loss, parts = diffusion.training_losses(net, x, mask, ds=ds, weights=w, ...)

    diffusion = create_gaussian_diffusion(respacing="ddim100")   # fast sampling
    x = diffusion.sample(net, shape, device, x_known=..., cond_mask=...)

Vendor hooks used, and what they carry:
  denoised_fn   re-imposition of the known entries on every denoising step
                (CHOIS's convention; replace_mask decouples what is imposed
                from what was conditioned on)
  model wrapper (_CFGModel) classifier-free guidance on text
  cond_fn (with grad, condition_score) the geometric guidance, per-term
                normalised; the schedule factor is compensated so `guide_scale`
                still means "metres of x0 nudge per step"
"""
import os

import torch

from dataset import representation as R
from HOI.diffusion import gaussian_diffusion as gd
from HOI.diffusion.respace import SpacedDiffusion, space_timesteps
from HOI.utils.fk import FOOT_FRAME_BODIES  # noqa: F401  (re-export for callers)

from .cond import build_cond_mask
from .losses import aux_losses

ANKLE_ROLL = [6, 12]  # left/right ankle_roll_link in BODY_NAMES
# FK gives body origins, not surfaces: the sole sits 6.5 cm below the
# ankle_roll_link origin (measured in MuJoCo), so floor terms must subtract this.
SOLE_BELOW_ANKLE = 0.0650

# Sole height above which a foot counts as swinging; same 1 cm threshold as
# preprocess_omomo's feet_contact_labels.
FLOOR_MARGIN = 0.01


def guidance_loss(x0, ds, fk, x_known, cond_mask,
                  w_floor=1.0, w_way=0.3, normalize_terms=False,
                  w_hand=0.0, hand_side=1, w_lock=0.0, w_feet=0.0,
                  w_posture=0.0, posture_joints=("waist",),
                  w_hold=0.0, hold_joints=("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"),
                  w_smooth=0.0, w_root=0.0):
    """Differentiable constraints on a predicted clean trajectory, for sampling-time
    guidance. Returns (total, parts) with everything in metres.

      floor   soles below the ground, one-sided (never penalises being above).
      way     object distance to its waypoints on the frames they are not imposed.
      hand    (w_hand > 0) holding palm point (FK wrist + PALM_OFF) to the predicted
              object centre on every frame: pulls the ARM after the object, through
              FK into the joint channels -- the coupling a pinned anchor alone lacks.
      lock    (w_lock > 0, 2026-09-03 user's ask) rigid in-hand lock at sampling
              time: the object's pose in the holding palm's frame (position, and
              relative rotation R_w^T R_obj) on every frame vs frame 0 -- the given
              grasp (start pose + object are both imposed there). Same quantity as
              the training L_in_hand, position L1/3 + rotation L1/9.
      feet    (w_feet > 0, same ask) in-place manipulation: both ankle positions on
              every frame vs their frame-0 positions, metres. No drifting after the
              object.
      posture (w_posture > 0, same ask) a small pull of the `posture_joints`
              (name prefixes, default the three waist joints) toward the default
              pose: mean |q| in radians on every frame. Against the twisted torso
              the dense models settle into.

    A `static` term (object velocity while untouched) lived here and left with the
    wrist-contact channels: under CarryNet nothing is ever untouched.

    Positions come from FK of the predicted joint angles, not from predicted body
    positions: FK is the half the robot can actually hold.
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

    obj = raw[..., R.OBJ_TRANS]
    known = ds.denormalize(x_known)[..., R.OBJ_TRANS]
    # cond_mask is 0 where an entry is given; collapse the 3 translation channels to a
    # per-frame weight so a frame counts once whether 3 or 9 of its entries were pinned.
    w = (1.0 - cond_mask[..., R.OBJ_TRANS]).amax(dim=-1)  # [B, T]
    # The Euclidean norm's gradient at the origin is NaN; the epsilon keeps it
    # differentiable when a sample already sits on its waypoint.
    def safe_norm(v):
        return (v.pow(2).sum(dim=-1) + 1e-12).sqrt()

    parts["way"] = (safe_norm(obj - known) * w).sum() / w.sum().clamp_min(1)

    if w_hand > 0:
        from HOI.utils.fk import HAND_BODIES
        from retargeting.utils.fakebox import PALM_OFF
        hb = HAND_BODIES[int(hand_side)]
        palm = fk_pos[..., hb, :] + torch.einsum("btij,j->bti", fk_rot[..., hb, :, :], PALM_OFF.to(fk_pos))
        parts["hand"] = safe_norm(palm - obj).mean()

    if w_lock > 0:
        from HOI.utils.fk import HAND_BODIES
        from retargeting.utils.fakebox import PALM_OFF
        hb = HAND_BODIES[int(hand_side)]
        wr = fk_rot[..., hb, :, :]                                              # [B,T,3,3]
        palm = fk_pos[..., hb, :] + torch.einsum("btij,j->bti", wr, PALM_OFF.to(fk_pos))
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

    if w_hold > 0:
        # in-place manipulation: the legs keep their frame-0 (given) angles --
        # the optimiser otherwise buys the hand target with a splayed stance.
        from HOI.utils.fk import JOINT_NAMES
        hj = [i for i, n in enumerate(JOINT_NAMES)
              if any(n.startswith(p) for p in hold_joints)]
        parts["hold"] = (q[..., hj] - q[:, :1, hj].detach()).abs().mean()

    if w_smooth > 0:
        # whole-body smoothness against the jitter the per-frame optimisation
        # introduces: velocity + acceleration L1 of the joints (rad/frame) and
        # of the root position (m/frame).
        # Squared, not L1 (2026-09-03): L1 velocity is total variation, which is
        # indifferent between a one-frame step and a ramp -- the frame-0 -> 1
        # jumps (head 9.9 rad/s) survived it. Squares spread a change over
        # frames. x50 keeps the magnitude near the L1 version at typical values.
        # On the (sin, cos) channels, not on atan2 angles: pushing the pair
        # toward zero norm makes the angle flip (head pitch hit 94 rad/s when
        # the squared term acted on angles) -- the embedding is well-conditioned.
        rp = raw[..., R.ROOT_POS]
        sc = torch.cat([raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS]], dim=-1)
        vq, vr = sc[:, 1:] - sc[:, :-1], rp[:, 1:] - rp[:, :-1]
        aq, ar = vq[:, 1:] - vq[:, :-1], vr[:, 1:] - vr[:, :-1]
        parts["smooth"] = 50.0 * (vq.pow(2).mean() + vr.pow(2).mean() + aq.pow(2).mean() + ar.pow(2).mean())

    if w_root > 0:
        # pelvis stays over the feet: root xy vs frame 0, metres (with the feet
        # pinned the optimiser otherwise sways the whole body after the hand,
        # both hips rolled 30 deg, root 36 cm off).
        rxy = raw[..., R.ROOT_POS][..., :2]
        parts["root"] = safe_norm(rxy - rxy[:, :1].detach()).mean()

    # normalize_terms (dividing each term by a detached copy of its magnitude) was
    # tried and is worse: a term starting near zero gets its gradient amplified
    # ~1e4-fold and the first step throws the object metres away. Kept as a record.
    if normalize_terms:
        total = sum(w * p / p.detach().clamp_min(1e-4)
                    for w, p in [(w_floor, parts["floor"]), (w_way, parts["way"])])
    else:
        total = w_floor * parts["floor"] + w_way * parts["way"]
        for name, wt in (("hand", w_hand), ("lock", w_lock), ("feet", w_feet), ("posture", w_posture),
                         ("hold", w_hold), ("smooth", w_smooth), ("root", w_root)):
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


class _CFGModel(torch.nn.Module):
    """Classifier-free guidance as a model wrapper, MDM-style: mixes full-width
    x0 predictions. The spliced (given) channels are identical across branches,
    so mixing cannot move them.
    """

    def __init__(self, model, guidance=1.0, wp_guidance=1.0, wp_uncond_mask=None):
        super().__init__()
        self.model = model
        self.guidance = guidance
        # CFG on the WAYPOINT condition (2026-09-02): the unconditional branch
        # hides every object anchor but frame 0 (training drops them the same
        # way, cond.waypoint_drop).
        self.wp_guidance = wp_guidance
        self.wp_uncond_mask = wp_uncond_mask

    def forward(self, x, timesteps, y=None):
        out = self.model(x, timesteps, y=y)
        if self.guidance != 1.0 and y.get("text_emb") is not None:
            out_u = self.model(x, timesteps, y={**y, "text_emb": None})
            out = out_u + self.guidance * (out - out_u)
        if self.wp_guidance != 1.0 and self.wp_uncond_mask is not None:
            out_u = self.model(x, timesteps, y={**y, "cond_mask": self.wp_uncond_mask})
            out = out_u + self.wp_guidance * (out - out_u)
        return out


class HOIDiffusion(SpacedDiffusion):
    """SpacedDiffusion with HOID's loss, evaluation and sampling front-end."""

    def training_losses(self, model, x_start, mask, *, ds=None, weights=None,
                        cond_mask=None, text_emb=None, text_drop=0.0,
                        obj_kpts=None, bps=None,
                        obj_ref_rot=None, obj_ref_rot6d=None,
                        wrist_contact=None, t=None, noise=None):
        """Masked L1 on the x0 prediction + the geometric aux losses.

        Draws t and noise itself when not given, in exactly this order -- the
        seeded evaluation (and comparability with pre-refactor held-out curves)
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
            # with an object the sampler imposes the same way (replace_known).
            x0 = (1.0 - cond_mask) * x_start + cond_mask * x0

        # Waypoint anchors stay in the L1, CHOIS-style -- harmless at that sparsity.
        w = mask[:, :, None]
        loss = (torch.nn.functional.l1_loss(x0, x_start, reduction="none")
                * w).sum() / w.sum().clamp_min(1) / x_start.shape[-1]

        parts = {"L_diff": loss.detach()}
        for k, v in aux_losses(model, x0, x_start, mask, ds, obj_kpts, weights,
                               obj_ref_rot, wrist_contact=wrist_contact,
                               cond_mask=cond_mask,
                               t_frac=t.float() / self.num_timesteps).items():
            parts[k] = v.detach()
            if k.startswith("_"):     # a reported diagnostic, not a term of the objective
                continue
            loss = loss + weights[f"w_{k[2:]}"] * v   # "L_fk" -> w_fk
        return loss, parts

    @torch.no_grad()
    def evaluate(self, model, loader, device, ds, max_batches=20, seed=0,
                 waypoint_every=30, weights=None):
        """Mean loss on a held-out split, with the diffusion draw pinned.

        Seeded so every evaluation asks the same question (t and noise are drawn
        inside training_losses); the RNG state is saved and restored so this never
        perturbs the training stream. Drop rates are forced to 0 so the
        conditioning is fixed too -- evaluation always measures the
        fully-conditioned case.

        Returns (mean_total, mean_parts). `mean_parts` are unweighted term
        values (same keys as training_losses); `mean_total` is the weighted sum.
        """
        was_training = model.training
        model.eval()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)

        total, n, parts_sum = 0.0, 0, {}
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x = batch["motion"].to(device)
            m = batch["mask"].to(device)
            st = batch["static"].to(device) if "static" in batch else None
            w_ = weights or {}
            cm = (build_cond_mask(x, m, waypoint_every=waypoint_every, static=st,
                                  start_pose=w_.get("start_pose", False),
                                  start_pose_drop=0.0,
                                  end_pose=w_.get("end_pose", False),
                                  end_pose_drop=0.0,
                                  root_waypoint_every=w_.get("root_waypoint_every", 0),
                                  waypoint_rot=w_.get("waypoint_rot", True))
                  if model.conditional else None)
            te = batch["text_emb"].to(device) if "text_emb" in batch else None
            bp = batch["bps"].to(device) if "bps" in batch else None
            kp = batch["obj_kpts"].to(device) if "obj_kpts" in batch else None
            rr = batch["obj_ref_rot"].to(device)
            r6 = batch["obj_ref_rot6d"].to(device)
            loss, parts = self.training_losses(
                model, x, m, ds=ds, weights=weights,
                cond_mask=cm, text_emb=te, text_drop=0.0,
                obj_kpts=kp, bps=bp,
                obj_ref_rot=rr, obj_ref_rot6d=r6,
                wrist_contact=(batch["wrist_contact"].to(device)
                               if "wrist_contact" in batch else None))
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

    def sample(self, model, shape, device, x_known=None, cond_mask=None,
               text_emb=None, guidance=1.0, replace_known=True, bps=None,
               obj_ref_rot6d=None, guide_ds=None, guide_scale=0.0,
               guide_steps=10, guide_weights=None,
               replace_mask=None, wp_guidance=1.0,
               guide_mode="grad", guide_iters=10, guide_lr=0.02,
               progress=False):
        """DDIM (eta=0) sampling with the HOID conditioning stack.

        guide_mode "grad": classifier-style eps correction (cond_fn), step size
        `guide_scale`. "opt" (2026-09-03, the user's in-loop optimisation): on the
        last `guide_steps` DDIM steps the predicted x0 is optimised directly --
        `guide_iters` Adam iterations at `guide_lr` (normalised units) on the
        metric guidance_loss, imposed entries frozen -- and the optimised x0 is
        what the chain continues from. `guide_scale` only switches it on (> 0).

        Known entries are re-imposed on every denoising step via denoised_fn
        (CHOIS's convention); fixing them only at the end produces a trajectory
        whose ending does not match its own goal. `replace_mask` decouples what
        is IMPOSED from what was CONDITIONED on: conditioning must match training
        (sparse anchors), imposition may be denser wherever the caller knows the
        value on every frame.
        """
        if cond_mask is not None and x_known is None:
            raise ValueError("cond_mask given without x_known: there is nothing to "
                             "condition on. Pass the waypoints/goal as x_known.")
        noise = torch.randn(shape, device=device)
        mask = torch.ones(shape[0], shape[1], device=device)
        y = dict(mask=mask, x_cond=x_known, cond_mask=cond_mask,
                 text_emb=text_emb, bps=bps, obj_ref_rot6d=obj_ref_rot6d)

        m = model
        if guidance != 1.0 or (wp_guidance != 1.0 and cond_mask is not None):
            um = None
            if wp_guidance != 1.0 and cond_mask is not None:
                um = cond_mask.clone()
                um[:, 1:, R.OBJ_TRANS.start:R.OBJ_ROT6D.stop] = 1.0
            m = _CFGModel(model, guidance, wp_guidance, um)

        denoised_fn = None
        rm = None
        if cond_mask is not None and replace_known:
            rm = cond_mask if replace_mask is None else replace_mask
            denoised_fn = lambda x0: (1.0 - rm) * x_known + rm * x0

        cond_fn = None
        self._last_guidance = {}
        if guide_scale > 0 and guide_ds is not None and cond_mask is not None and guide_mode == "opt":
            m = _TrackT(m)
            impose = denoised_fn or (lambda x0: x0)
            fk = model.fk
            weights = dict(guide_weights or {})
            # _TrackT sits inside SpacedDiffusion's wrapper and sees ORIGINAL
            # timesteps (0..999); "last guide_steps DDIM steps" is t below the
            # original timestep of DDIM index guide_steps.
            tmap = getattr(self, "timestep_map", None)
            if tmap is None:
                thr = guide_steps
            elif guide_steps < len(tmap):
                thr = int(tmap[guide_steps])
            else:
                thr = 10 ** 9          # guide_steps >= chain length: guide EVERY step

            warm = os.environ.get("TASK_GUIDE_WARM", "0") == "1"
            self._guide_delta = None
            # Which channels the optimiser may touch (2026-09-03, "why does it twist
            # the waist instead of moving the arm"): TASK_GUIDE_CHANNELS = comma list
            # of joint-name prefixes, plus "root" for the root pose. Default: all.
            chans = os.environ.get("TASK_GUIDE_CHANNELS")
            if chans:
                from HOI.utils.fk import JOINT_NAMES
                allow = [p for p in chans.split(",") if p]
                cmask = torch.zeros(R.DIM, device=x_known.device)
                for j, n in enumerate(JOINT_NAMES):
                    if any(n.startswith(p) for p in allow if p != "root"):
                        cmask[R.JOINT_SIN.start + j] = 1.0
                        cmask[R.JOINT_COS.start + j] = 1.0
                if "root" in allow:
                    cmask[R.ROOT_POS] = 1.0
                    cmask[R.ROOT_ROT6D] = 1.0
                ogate = rm * cmask if rm is not None else cmask.expand_as(x_known)
                print(f"  guidance channels: {chans} -> {int(cmask.sum().item())} of {R.DIM}")
            else:
                ogate = rm

            def denoised_fn(x0, _m=m):
                if _m.t is not None and _m.t < thr:
                    # optimise the IMPOSED x0: the raw prediction is garbage on
                    # the given entries (never trained there) and frame 0 is the
                    # reference of the feet/lock terms.
                    x0 = impose(x0)
                    # Warm start (2026-09-03): DDIM's eps re-estimation keeps only
                    # ~10% of an x0 correction in x_{t-1}, so every step restarted
                    # from the same unconstrained prediction (measured: lock
                    # 0.41 -> 0.24 inside a step, back to 0.41 at the next). Carry
                    # the accumulated correction across steps instead.
                    if warm and self._guide_delta is not None:
                        x0 = x0 + self._guide_delta
                    z = self._optimise_x0(x0, guide_ds, fk, x_known, cond_mask,
                                          weights, guide_iters, guide_lr, ogate)
                    if warm:
                        self._guide_delta = (self._guide_delta if self._guide_delta is not None else 0) + (z - x0)
                    x0 = z
                return impose(x0)
        elif guide_scale > 0 and guide_ds is not None and cond_mask is not None:
            cond_fn = self._make_guidance_cond_fn(
                model, guide_ds, x_known, cond_mask,
                guide_scale, guide_steps, guide_weights,
                gate=(rm if denoised_fn is not None else None))

        x = self.ddim_sample_loop(
            m, shape, noise=noise, clip_denoised=False,
            denoised_fn=denoised_fn, cond_fn=cond_fn,
            model_kwargs={"y": y}, device=device, progress=progress,
            eta=0.0, cond_fn_with_grad=cond_fn is not None)
        if self._last_guidance:
            print("  guidance at the final step:  "
                  + "  ".join(f"{k} {v.item() * 100:.2f} cm"
                              for k, v in self._last_guidance.items()))
        return x

    def _optimise_x0(self, x0, ds, fk, x_known, cond_mask, weights, iters, lr, gate):
        """In-loop optimisation of a predicted clean trajectory: Adam on x0
        (normalised units) against the metric guidance_loss; entries the sampler
        imposes (gate == 0) are frozen. Returns the optimised x0 (detached)."""
        with torch.enable_grad():
            z = x0.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr)
            parts = {}
            dbg = os.environ.get("HOID_GUIDE_DEBUG") == "1"
            for it in range(int(iters)):
                total, parts = guidance_loss(z, ds, fk, x_known, cond_mask, **weights)
                opt.zero_grad()
                total.backward()
                if gate is not None:
                    z.grad.mul_(gate)
                if dbg and it in (0, int(iters) - 1):
                    gj = z.grad[..., R.JOINT_SIN].abs().mean().item()
                    print(f"    [opt] it {it:2d} total {total.item():.4f} "
                          + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                          + f"  |grad joints| {gj:.2e}  |dz| {(z - x0).abs().max().item():.3f}")
                opt.step()
            self._last_guidance = {k: v.detach() for k, v in parts.items()}
        return z.detach()

    def _make_guidance_cond_fn(self, model, guide_ds, x_known, cond_mask,
                               guide_scale, guide_steps, guide_weights, gate=None):
        """Geometric guidance as a cond_fn for the with-grad DDIM path.

        `gate` (1 = generated, 0 = imposed; the imposition mask) zeroes the
        guidance delta on imposed entries. Without it the final step's delta
        lands after the last imposition and the given frame 0 / object drift
        (2026-09-03: at scale 0.1 the imposed start pose bent 50 deg at the waist).

        Only the last `guide_steps` are guided: earlier, the prediction is mostly
        noise and its gradient points nowhere useful. Per-term gradients are each
        normalised to unit per-element rms before weighting (measured term
        gradients differ by ~55x, so a single summed backward lets one term drown
        the others; the whole-tensor norm the pre-refactor code used made the
        knob batch-size dependent and effectively dead).

        condition_score folds cond_fn into eps as -sqrt(1-abar)*cond_fn, which
        shifts x0 by (1-abar)/sqrt(abar)*cond_fn -- near-zero at the low-t steps
        where this runs. The factor is compensated so guide_scale still means
        "x0 moves by guide_scale per step", as it did before the refactor.

        One order change vs the pre-refactor sampler, accepted: imposition
        (denoised_fn) now runs BEFORE the guidance adjustment, so at the final
        step the imposed entries can drift by one guidance delta.
        """
        def cond_fn(x, t, p_mean_var, y=None):
            if int(t[0].item()) >= guide_steps:
                return torch.zeros_like(x)
            total, parts = guidance_loss(
                p_mean_var["pred_xstart"], guide_ds, model.fk,
                x_known, cond_mask, **(guide_weights or {}))
            self._last_guidance = {k: v.detach() for k, v in parts.items()}
            w = {"floor": 1.0, "way": 0.3}
            w.update({k[2:]: v for k, v in (guide_weights or {}).items() if k.startswith("w_")})
            g = torch.zeros_like(x)
            for name, term in parts.items():
                if w.get(name, 0.0) == 0.0 or not term.requires_grad:
                    continue
                gi = torch.autograd.grad(term, x, retain_graph=True,
                                         allow_unused=True)[0]
                if gi is None:
                    continue
                n = gi.pow(2).mean().sqrt()
                if n > 1e-12:
                    g = g - w[name] * gi / n
            abar = float(self.alphas_cumprod[int(t[0].item())])
            comp = (abar ** 0.5) / max(1.0 - abar, 1e-8)
            if gate is not None:
                g = g * gate
            return guide_scale * comp * g
        return cond_fn


def create_gaussian_diffusion(steps=1000, respacing=""):
    """Training wants respacing='' (all steps); sampling scripts pass e.g.
    'ddim100'. The denoiser always sees original 0..999 timestep values --
    SpacedDiffusion's wrapped model remaps them -- so one checkpoint serves
    every respacing.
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
