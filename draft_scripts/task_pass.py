"""Synthesize a NOVEL task: standing pass of a one-hand object from A to B.

No GT trajectory: the start pose (frame 0) comes from a real held-out clip so
the grasp is physical; the object waypoints are DESIGNED -- smoothstep from A
(the clip's frame-0 object position) to B = A + offset, with a small lift arc,
orientation held constant. The model invents the body and the in-between
object motion; output goes through the ramp blend.

    python draft_scripts/task_pass.py <ckpt> <pack> [dx dy dz seconds]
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

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402
from sample_fixab import XML_DIR, build, stamp            # noqa: E402
from sample_blend import blend_object                     # noqa: E402

WANT = tuple(os.environ.get("TASK_OBJS", "waterbottle,mug,wineglass,apple,camera,hammer").split(","))
CKPT, PACK = sys.argv[1], sys.argv[2]
DX, DY, DZ = [float(v) for v in (sys.argv[3:6] or [0.5, 0.0, 0.0])]
SECS = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
T = int(SECS * 30)

dev = "cuda"
state = torch.load(CKPT, map_location=dev)
net = build(state.get("mode", "native"), dev)
net.load_state_dict(state["model"])
net.eval()
ev = make_loader(PACK, "test", batch_size=64, window=120, train=False, num_workers=0)
ds = ev.dataset
b = next(iter(ev))
idx = [i for i, n in enumerate(b["name"]) if ds.objects.get(n) in WANT]
if not idx:
    raise SystemExit(f"no {WANT} clip in the first test batch")
i = idx[0]
name = b["name"][i]
obj = ds.objects[name]
print(f"[task] start pose from {name} (object: {obj})")

x0 = b["motion"][i].to(dev)
raw = ds.denormalize(x0).clone()
A = raw[0, R.OBJ_TRANS].clone()
rot0 = raw[0, R.OBJ_ROT6D].clone()
def smoothstep(a, b, T_):
    s_ = torch.linspace(0, 1, T_, device=dev)
    s_ = s_ * s_ * (3 - 2 * s_)
    return a + (b - a) * s_

profile = os.environ.get("TASK_PROFILE", "slide")
if profile == "liftmove":
    # Real pick-up shape: rise straight up by DZ over the first 35% of the
    # window (xy pinned at A), then translate (DX, DY) at the lifted height.
    t1 = int(0.35 * T)
    z = torch.cat([smoothstep(A[2], A[2] + DZ, t1),
                   torch.full((T - t1,), A[2] + DZ, device=dev)])
    x = torch.cat([torch.full((t1,), A[0], device=dev),
                   smoothstep(A[0], A[0] + DX, T - t1)])
    y = torch.cat([torch.full((t1,), A[1], device=dev),
                   smoothstep(A[1], A[1] + DY, T - t1)])
    traj = torch.stack([x, y, z], dim=1)
else:
    s = torch.linspace(0, 1, T, device=dev)
    s = s * s * (3 - 2 * s)                               # smoothstep
    off = torch.tensor([DX, DY, DZ], device=dev)
    traj = A[None] + s[:, None] * off[None]
    traj[:, 2] += 0.10 * torch.sin(np.pi * s)             # small lift arc
task = raw[:T].clone()
task[:, R.OBJ_TRANS] = traj
task[:, R.OBJ_ROT6D] = rot0[None].expand(T, -1)            # hold orientation
x_known = ((task - ds.mean.to(dev)) / ds.std.to(dev))[None]

m = torch.ones(1, T, device=dev)
cm = build_cond_mask(x_known, m, waypoint_every=30, start_pose=True,
                     start_pose_drop=0.0)
diffusion = create_gaussian_diffusion(respacing="ddim100")
# Impose ONLY the frame-0 body pose during denoising (the hand-object
# registration lives there); the object stays model-generated -- conditioned
# by the anchors in the input channels -- and is ramp-blended afterwards.
rm = torch.ones_like(x_known)
pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)
rm[:, 0, pose] = 0.0
torch.manual_seed(7)
with torch.no_grad():
    out = diffusion.sample(net, x_known.shape, dev, x_known=x_known, cond_mask=cm,
                           text_emb=b["text_emb"][i:i + 1].to(dev), guidance=1.0,
                           replace_known=True, replace_mask=rm,
                           bps=b["bps"][i:i + 1].to(dev),
                           obj_ref_rot6d=b["obj_ref_rot6d"][i:i + 1].to(dev))
anchors = sorted(set([0] + list(range(29, T, 30)) + [T - 1]))
raw_out = blend_object(ds.denormalize(out[0]), task, anchors)

fk_pos, _ = net._fk_from_repr(raw_out[None])
wp = fk_pos[0, :, HAND_BODIES, :]
d = (raw_out[:, R.OBJ_TRANS][:, None, :] - wp).norm(dim=-1) * 100
print(f"[task] wrist-to-object-center distance (cm): "
      f"L p50 {d[:, 0].median():.1f}  R p50 {d[:, 1].median():.1f}  "
      f"R max {d[:, 1].max():.1f}")
miss = (raw_out[anchors][:, R.OBJ_TRANS] - task[anchors][:, R.OBJ_TRANS]).norm(dim=-1)
print(f"[task] waypoint miss after blend: max {miss.max().item()*100:.2f} cm")

ref = b["obj_ref_rot"][i].to(dev)
q = R.decode(raw_out, ref)["qpos"].cpu().numpy().astype(np.float64)
xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
mdl = mujoco.MjModel.from_xml_path(xml)
mdl.vis.global_.offwidth = max(int(mdl.vis.global_.offwidth), 480)
mdl.vis.global_.offheight = max(int(mdl.vis.global_.offheight), 360)
dat = mujoco.MjData(mdl)
r = mujoco.Renderer(mdl, 360, 480, max_geom=4000)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 3.0, 140.0, -12.0
look = q[0, 0:3].copy(); look[2] = 0.8
outdir = os.path.join(HOID, "draft_scripts/blend_samples")
os.makedirs(outdir, exist_ok=True)
path = os.path.join(outdir, f"task_pass_{obj}.mp4")
w = imageio.get_writer(path, fps=30, codec="libx264",
                       output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                       macro_block_size=1)
for t in range(T):
    dat.qpos[:] = q[t]
    mujoco.mj_forward(mdl, dat)
    look[:2] += 0.08 * (q[t, 0:2] - look[:2])
    cam.lookat[:] = look
    r.update_scene(dat, camera=cam)
    w.append_data(stamp(r.render(), [f"designed task: pass {obj} "
                                     f"dx={DX} dy={DY} dz={DZ}", f"t {t}/{T-1}"]))
w.close(); r.close()
print(f"[task] wrote {path}")
