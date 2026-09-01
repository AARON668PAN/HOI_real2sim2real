"""The network: denoiser + condition assembly. Process logic (schedules, loops,
losses) lives in HOI/model/process.py on top of the vendored HOI/diffusion
package. This module owns everything that carries weights.

The model follows the guided-diffusion calling convention:

    x0_pred = model(x_t, t, y={...})        # full-width x0 prediction

with `y` carrying the conditioning:

    mask            [B,T]    valid-frame mask (padding_mask is built from it)
    x_cond          [B,T,D]  source of the masked condition (x_start in training,
                             x_known at sampling)
    cond_mask       [B,T,D]  0 = given, 1 = generated (see cond.py); None = unconditional
    text_emb        [B,512]  frozen-CLIP embedding, or None
    text_drop       float    CFG dropout rate (training only)
    bps             [B,3072] object shape descriptor, or None
    obj_ref_rot6d   [B,6]    object frame-0 orientation
"""
import torch

from dataset import representation as R
from HOI.utils.fk import BODY_NAMES, ForwardKinematics
from HOI.utils.paths import URDF as DEFAULT_URDF

from .denoiser import TransformerDiffusionModel


class OliCoarseNet(torch.nn.Module):
    """x0-prediction denoiser over the R.DIM-channel motion representation.

    Named for the LimX Oli (HU_D04), the robot this project targets; the class
    itself is robot-agnostic -- dimensions derive from robots.py via R2SR_ROBOT.
    """

    def __init__(
        self,
        d_feats=R.DIM,
        d_model=512,
        n_dec_layers=4,
        n_head=4,
        d_ff=2048,
        max_timesteps=121,
        urdf=DEFAULT_URDF,
        conditional=False,
        clip_dim=512,
        bps_dim=0,
        bps_feat=256,
        obj_ref_dim=6,
        mask_ind=0,
    ):
        super().__init__()
        self.d_feats = d_feats
        self.conditional = conditional
        self.bps_dim = bps_dim
        # mask_ind=2: two per-frame flags appended to the condition -- "object
        # given here" and "pose given here" (2026-09-02). x_cond*(1-mask)
        # alone cannot tell a given value of zero from nothing given, and the
        # network never sees WHICH frames are constraints.
        self.mask_ind = mask_ind
        # CHOIS-style conditioning: a masked copy of the motion is concatenated onto
        # the input channels. Unconditional keeps a zero-width condition instead.
        self.denoise_fn = TransformerDiffusionModel(
            d_input_feats=(d_feats + d_feats
                           + (bps_feat if bps_dim else 0) + obj_ref_dim + mask_ind)
            if conditional else d_feats,
            d_feats=d_feats,
            d_model=d_model,
            n_dec_layers=n_dec_layers,
            n_head=n_head,
            d_ff=d_ff,
            max_timesteps=max_timesteps,
        )

        # Text arrives as a precomputed frozen-CLIP embedding; this projection is
        # the only learned part.
        self.clip_encoder = torch.nn.Linear(clip_dim, d_model) if conditional else None

        # Object shape: a BPS descriptor squeezed to bps_feat and repeated across
        # time in the condition channels.
        self.bps_encoder = (torch.nn.Sequential(
            torch.nn.Linear(bps_dim, 512), torch.nn.ReLU(), torch.nn.Linear(512, bps_feat))
            if (conditional and bps_dim) else None)

        # Kept on the module so the FK loss runs on whatever device the model is on.
        self.fk = ForwardKinematics(urdf, body_names=BODY_NAMES)

    def forward(self, x, timesteps, y=None):
        """x_t [B,T,D] + t -> x0 prediction [B,T,D]. Conditioning comes in `y`;
        see the module docstring for the contract.

        RNG draw order (text dropout) is load-bearing: seeded evaluation depends
        on it staying exactly this.
        """
        y = y or {}
        bs = x.shape[0]
        mask = y["mask"]
        # The transformer prepends a token for t.
        padding_mask = torch.cat(
            [torch.ones(bs, 1, device=mask.device), mask], dim=1
        )[:, None, :]

        # A zero-width condition is how "no conditioning" is expressed without
        # touching the architecture.
        if self.conditional and y.get("cond_mask") is not None:
            cond = y["x_cond"] * (1.0 - y["cond_mask"])
            if self.mask_ind:
                cm = y["cond_mask"]
                ind = torch.stack([1.0 - cm[..., R.OBJ_TRANS.start],
                                   1.0 - cm[..., R.ROOT_POS.start]], dim=-1)
                cond = torch.cat([cond, ind[..., :self.mask_ind]], dim=-1)
        else:
            cond = x.new_zeros(bs, x.shape[1], 0)
        cond = self._add_bps(cond, y.get("bps"))
        cond = self._add_obj_ref(cond, y.get("obj_ref_rot6d"))

        lang = None
        if self.clip_encoder is not None and y.get("text_emb") is not None:
            lang = self.clip_encoder(y["text_emb"])
            if y.get("text_drop", 0.0) > 0:
                # Classifier-free guidance needs the unconditional branch to exist.
                keep = (torch.rand(bs, 1, device=lang.device)
                        >= y["text_drop"]).float()
                lang = lang * keep

        return self.denoise_fn(x, timesteps, cond, language_embedding=lang,
                               padding_mask=padding_mask)

    def _add_obj_ref(self, cond, ref6d):
        """Append the object's frame-0 orientation to the condition, constant in time.
        OBJ_ROT6D is relative to it, so the network needs the reference to know what
        it is turning from.
        """
        if ref6d is None:
            return cond
        return torch.cat([cond, ref6d[:, None, :].repeat(1, cond.shape[1], 1)], dim=-1)

    def _add_bps(self, cond, bps):
        """Append the object shape descriptor to the condition channels, constant in time."""
        if self.bps_encoder is None or bps is None:
            return cond
        f = self.bps_encoder(bps)[:, None, :].repeat(1, cond.shape[1], 1)
        return torch.cat([cond, f], dim=-1)

    def _fk_from_repr(self, raw):
        """Every body's world position and rotation, from the root pose and joint
        angles. The representation stores only the root; the other bodies are FK.
        """
        q = R.fold_to_joint_range(R.atan2_stable(
            raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS]))
        root_rot = R._6d_to_mat(raw[..., R.ROOT_ROT6D])
        # matrix->quat is singular at 180°; L_fk is position-only and L_diff
        # already prices root 6D, so aux grads go through joints and root xyz.
        root_quat = R._mat_to_quat_wxyz(root_rot.detach())
        return self.fk(raw[..., R.ROOT_POS], root_quat, q)

    @staticmethod
    def _object_points(raw, kpts, ref_rot=None):
        """Object keypoints carried into world by the object's predicted pose. [B,T,K,3]

        `ref_rot` composes the stored relative rotation back to absolute. A loss
        comparing like with like would survive omitting it, but anything absolute
        built on top (a floor term, a hand-object distance) would be silently wrong.
        """
        rot = R._6d_to_mat(raw[..., R.OBJ_ROT6D])       # [B,T,3,3]
        if ref_rot is not None:
            rot = rot @ ref_rot[:, None]
        return (torch.einsum("btij,bkj->btki", rot, kpts)
                + raw[..., R.OBJ_TRANS][:, :, None, :])
