"""Render GT | replay-sample pairs for in-distribution clips: the model gets
the GT waypoints and GT frame-0 pose of a real held-out clip -- the exam it
trained for. Separates "the model moves weirdly" from "the designed task is
out of distribution".

    python draft_scripts/replay_render.py <ckpt> <pack> <obj1,obj2,...> [n]
"""
import ctypes
import json
import os
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL  # noqa: E402
if not hasattr(EGL, "EGLDeviceEXT"):
    EGL.EGLDeviceEXT = ctypes.c_void_p

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

import torch  # noqa: E402

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from sample_fixab import XML_DIR, build, render_pair      # noqa: E402

CKPT, PACK = sys.argv[1], sys.argv[2]
WANT = tuple(sys.argv[3].split(","))
N = int(sys.argv[4]) if len(sys.argv) > 4 else 3
OUT = os.path.join(HOID, "draft_scripts/blend_samples")

dev = "cuda"
state = torch.load(CKPT, map_location=dev)
net = build(state.get("mode", "native"), dev)
net.load_state_dict(state["model"])
net.eval()
ev = make_loader(PACK, "test", batch_size=64, window=120, train=False, num_workers=0)
ds = ev.dataset
b = next(iter(ev))
idx = [i for i, n in enumerate(b["name"]) if ds.objects.get(n) in WANT][:N]
if not idx:
    raise SystemExit(f"no {WANT} in first test batch")
x_gt = b["motion"].to(dev)
m = b["mask"].float().to(dev)
cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True,
                     start_pose_drop=0.0)
diffusion = create_gaussian_diffusion(respacing="ddim100")
torch.manual_seed(7)
with torch.no_grad():
    out = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                           text_emb=b["text_emb"].to(dev), guidance=1.0,
                           replace_known=True, bps=b["bps"].to(dev),
                           obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
os.makedirs(OUT, exist_ok=True)
ref = b["obj_ref_rot"].to(dev)
for i in idx:
    name = b["name"][i]
    obj = ds.objects[name]
    valid = int(m[i].sum().item())
    q_s = R.decode(ds.denormalize(out[i])[:valid], ref[i])["qpos"].cpu().numpy().astype(float)
    q_g = R.decode(ds.denormalize(x_gt[i])[:valid], ref[i])["qpos"].cpu().numpy().astype(float)
    xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
    path = os.path.join(OUT, f"replay_{obj}_{i}.mp4")
    render_pair(xml, q_g, q_s, path, f"{obj} {name[:24]}")
    print(f"  wrote {path}", flush=True)
