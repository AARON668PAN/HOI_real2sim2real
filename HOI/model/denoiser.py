"""The denoiser -- home of the weights. A pre-LN Transformer encoder with
soft-capped attention logits: embed_dim 512, 4 heads of 128, FFN 2048 (4x),
stacked n_dec_layers deep. Timestep embedding comes from the vendored
diffusion package.

The stack is hand-written because nn.TransformerEncoderLayer cannot express
the one thing this model needs: a bound on the attention logits. Trained
plain (pre-LN or post-LN), the q.k logits grow monotonically until softmax
saturates (~75) and the backward explodes -- entropy collapse, measured at
lr 4e-4 step ~190 and at lr 1e-4 step ~700 on omomo_carry; grad clip cannot
stop it because the growth is directional alignment, not weight norm. The
2026-08-26 A/B/C comparison (diag_fix_ab.py, archived at tag sparse_pos_v1): post-LN survives
by side effect but oscillates at logits 57-96, inside the collapse band;
QK-norm is safe but loses attention sharpness (in-hand drift 2x worse);
the soft cap keeps both. Checkpoints from before the switch do not load.

Padding: attention masks padded KEYS via src_key_padding_mask; outputs at
padded positions are garbage and every consumer masks them (the loss by
`mask`, decode by valid length).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from HOI.diffusion.nn import timestep_embedding

TIME_EMB_DIM = 64


def get_sinusoid_encoding_table(n_position, d_hid, padding_idx=None):
    """Frame-position table [n_position, d_hid], interleaved sin/cos, with an
    all-zero row for the padding index. The vendored package's timestep_embedding
    is per-call and has no padding row, so this stays local.
    """
    def cal_angle(position, hid_idx):
        return position / np.power(10000, 2 * (hid_idx // 2) / d_hid)

    def get_posi_angle_vec(position):
        return [cal_angle(position, hid_j) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_posi_angle_vec(pos_i) for pos_i in range(n_position)])

    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    if padding_idx is not None:
        sinusoid_table[padding_idx] = 0.

    return torch.FloatTensor(sinusoid_table)


class SoftcapEncoderLayer(nn.Module):
    """Pre-LN encoder block with Gemma-2-style logit soft-capping.

    The logits pass through cap*tanh(x/cap) before the softmax: near-identity
    below the cap (attention keeps its sharpness), derivative -> 0 at the cap
    (the gradient feedback that drives entropy collapse is cut). cap=20 for
    head_dim 128 (Gemma-2 uses 50 at head_dim 256). `last_logit` records the
    RAW pre-cap max so the underlying q.k dynamics stay observable by probes.
    """

    CAP = 20.0

    def __init__(self, d_model=512, nhead=4, d_ff=2048, dropout=0.1):
        super().__init__()
        self.h, self.dh = nhead, d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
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
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        self.last_logit = logits.detach().abs().max().item()
        logits = self.CAP * torch.tanh(logits / self.CAP)
        if src_key_padding_mask is not None:
            logits = logits.masked_fill(
                src_key_padding_mask[:, None, None, :], float("-inf"))
        a = self.attn_drop(F.softmax(logits, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop1(self.out(o))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class _Stack(nn.Module):
    """Sequential encoder layers sharing one padding mask. Exposes `.layers`
    so probes can index the blocks like nn.TransformerEncoder."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, src_key_padding_mask=None):
        for l in self.layers:
            x = l(x, src_key_padding_mask=src_key_padding_mask)
        return x


class TransformerDiffusionModel(nn.Module):
    """[B, T, d_input_feats] noisy motion + condition -> [B, T, d_feats] x0.

    A token per frame plus one prepended token carrying the diffusion timestep
    (and the text embedding, added onto it); full self-attention over all T+1.
    """

    def __init__(
        self,
        d_input_feats,
        d_feats,
        d_model=512,
        n_dec_layers=4,
        n_head=4,
        d_ff=2048,
        max_timesteps=121,
    ):
        super().__init__()

        self.d_feats = d_feats
        self.d_model = d_model

        self.start_conv = nn.Conv1d(d_input_feats, d_model, 1)
        self.position_vec = nn.Embedding.from_pretrained(
            get_sinusoid_encoding_table(max_timesteps + 1, d_model, padding_idx=0),
            freeze=True)

        self.encoder = _Stack([
            SoftcapEncoderLayer(d_model=d_model, nhead=n_head, d_ff=d_ff)
            for _ in range(n_dec_layers)])

        self.linear_out = nn.Linear(d_model, d_feats)

        # Noise level t enters as the vendored package's sinusoidal embedding,
        # projected to d_model.
        self.time_mlp = nn.Sequential(
            nn.Linear(TIME_EMB_DIM, TIME_EMB_DIM * 4),
            nn.GELU(),
            nn.Linear(TIME_EMB_DIM * 4, d_model),
        )

    def forward(
        self, src, noise_t, condition, language_embedding=None, padding_mask=None
    ):
        # src: BS X T X D, noise_t: [BS] long, condition: BS X T X D_cond
        # padding_mask: BS X 1 X (T+1), 1 = valid (time token included)
        src = torch.cat((src, condition), dim=-1)

        t_embed = self.time_mlp(timestep_embedding(noise_t, TIME_EMB_DIM))
        if language_embedding is not None:
            t_embed = t_embed + language_embedding
        x = self.start_conv(src.transpose(1, 2)).transpose(1, 2)   # BS X T X d_model
        x = torch.cat([t_embed[:, None, :], x], dim=1)             # BS X (T+1) X d_model

        # Positions 1..T+1; row 0 of the table is the all-zero padding row.
        pos = torch.arange(1, x.shape[1] + 1, device=x.device)
        x = x + self.position_vec(pos)[None]

        kpm = None
        if padding_mask is not None:
            kpm = ~padding_mask.squeeze(1).bool()                  # True = padded
        out = self.encoder(x, src_key_padding_mask=kpm)
        return self.linear_out(out[:, 1:])                         # BS X T X d_feats
