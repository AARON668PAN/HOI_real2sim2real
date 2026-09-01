"""Sample a fixab checkpoint (custom B/C encoder) on held-out omomo_carry
windows: grip-drift numbers vs GT, plus side-by-side GT|sample mp4s.

    MUJOCO_GL=egl python draft_scripts/sample_fixab.py \
        draft_scripts/fixab_ckpts/model-B-10000.pt [n_clips]

Outputs land in draft_scripts/fixab_samples/.
"""
import ctypes
import json
import math
import os
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL  # noqa: E402
if not hasattr(EGL, "EGLDeviceEXT"):
    EGL.EGLDeviceEXT = ctypes.c_void_p

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.configs import RECIPES                           # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.coarsenet import OliCoarseNet              # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402

PACK = os.path.join(HOID, "data/trainsets/omomo_carry")
XML_DIR = os.path.join(HOID, "retargeting/models/hu_d04")
OUT = os.path.join(HOID, "draft_scripts/fixab_samples")
W, H, FPS = 480, 360, 30
try:
    FONT = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
except OSError:
    FONT = ImageFont.load_default()


# --- the custom encoder variants, mirrored from diag_fix_ab.py ---
class QKNormEncoderLayer(nn.Module):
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

    def _logits(self, q, k):
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / math.sqrt(self.dh)

    def forward(self, x, src_key_padding_mask=None):
        h = self.norm1(x)
        B, T, D = h.shape
        q, k, v = self.qkv(h).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh)
        k = k.view(B, T, self.h, self.dh)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        logits = self._logits(q, k)
        if src_key_padding_mask is not None:
            logits = logits.masked_fill(
                src_key_padding_mask[:, None, None, :], float("-inf"))
        a = self.attn_drop(F.softmax(logits, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop1(self.out(o))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class SoftcapEncoderLayer(QKNormEncoderLayer):
    CAP = 20.0

    def _logits(self, q, k):
        lg = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / math.sqrt(self.dh)
        return self.CAP * torch.tanh(lg / self.CAP)


class Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, src_key_padding_mask=None):
        for l in self.layers:
            x = l(x, src_key_padding_mask=src_key_padding_mask)
        return x


def build(mode, device, model_cfg=None):
    net = OliCoarseNet(**(model_cfg or RECIPES["waypoint"]["model"]))
    if mode == "B":
        net.denoise_fn.encoder = Stack([QKNormEncoderLayer() for _ in range(4)])
    elif mode == "C":
        net.denoise_fn.encoder = Stack([SoftcapEncoderLayer() for _ in range(4)])
    # mode "native": HOI.train checkpoint, denoiser.py already softcap
    return net.to(device)


def grip_drift(net, ds, x, gate, m):
    raw = ds.denormalize(x)
    fk_pos, fk_rot = net._fk_from_repr(raw)
    wp, wr = fk_pos[..., HAND_BODIES, :], fk_rot[..., HAND_BODIES, :, :]
    rel = torch.einsum("bthj,bthjm->bthm", raw[..., R.OBJ_TRANS][:, :, None] - wp, wr)
    t0 = gate.argmax(dim=1)
    anchor = rel.gather(1, t0[:, None, :, None].expand(-1, 1, -1, 3))
    d = (rel - anchor).norm(dim=-1) * gate
    return (d.sum() / gate.sum().clamp_min(1)).item(), d.max().item()


def stamp(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    y = 6
    for s in lines:
        dr.text((8, y), s, fill=(255, 255, 60), font=FONT)
        y += 18
    return np.asarray(im)


def render_pair(xml, q_gt, q_sm, path, title):
    m = mujoco.MjModel.from_xml_path(xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.4, 140.0, -12.0
    look = q_gt[0, 0:3].astype(np.float64).copy()
    look[2] = 0.8
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    T = len(q_gt)
    for t in range(T):
        frames = []
        for q, tag in ((q_gt, "GT"), (q_sm, "sample")):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            look[:2] += 0.08 * (q_gt[t, 0:2] - look[:2])
            cam.lookat[:] = look
            r.update_scene(d, camera=cam)
            frames.append(stamp(r.render(), [f"{tag}  {title}", f"t {t}/{T-1}"]))
        w.append_data(np.hstack(frames))
    w.close()
    r.close()


def main():
    ckpt_path = sys.argv[1]
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(ckpt_path, map_location=dev)
    mode = state.get("mode", "native")
    net = build(mode, dev)
    net.load_state_dict(state["model"])
    net.eval()

    ev = make_loader(PACK, "test", batch_size=8, window=120, train=False, num_workers=0)
    b = next(iter(ev))
    x_gt = b["motion"].to(dev)
    m = b["mask"].float().to(dev)
    gate = b["wrist_contact"].to(dev) * m[..., None]
    cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True,
                         start_pose_drop=0.0)
    diffusion = create_gaussian_diffusion(respacing="ddim100")
    torch.manual_seed(123)
    with torch.no_grad():
        out = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                               text_emb=b["text_emb"].to(dev), guidance=1.0,
                               replace_known=True, bps=b["bps"].to(dev),
                               obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
    sm, sx = grip_drift(net, ev.dataset, out, gate, m)
    gm, gx = grip_drift(net, ev.dataset, x_gt, gate, m)
    print(f"[{mode}] sample grip drift mean {sm*100:.2f} cm  max {sx*100:.2f} cm")
    print(f"[{mode}] GT     grip drift mean {gm*100:.2f} cm  max {gx*100:.2f} cm")

    meta = json.load(open(os.path.join(PACK, "meta.json")))["seqs"]
    os.makedirs(OUT, exist_ok=True)
    ref = b["obj_ref_rot"].to(dev)
    for i in range(min(n_clips, x_gt.shape[0])):
        name = b["name"][i]
        obj = meta.get(name, {}).get("object", "largebox")
        xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
        if not os.path.isfile(xml):
            print(f"  skip {name}: no {xml}")
            continue
        valid = int(m[i].sum().item())
        raw_s = ev.dataset.denormalize(out[i])[:valid]
        raw_g = ev.dataset.denormalize(x_gt[i])[:valid]
        q_sm = R.decode(raw_s, ref[i])["qpos"].cpu().numpy().astype(np.float64)
        q_gt = R.decode(raw_g, ref[i])["qpos"].cpu().numpy().astype(np.float64)
        path = os.path.join(OUT, f"{mode}_{i}_{obj}.mp4")
        render_pair(xml, q_gt, q_sm, path, f"{obj}  {name[:28]}")
        print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    main()
