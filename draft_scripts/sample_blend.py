"""Render hard-replace vs ramp-blend side by side from one checkpoint.

Left panel: the current sampler (per-step imposition + final hard replace)
-- the anchor-frame flash lives here. Right panel: per-step imposition kept
DURING denoising, but the final output takes the model's own trajectory with
a piecewise-linear correction through the anchor errors (translation +
rotation), so it hits every waypoint with no single-frame snap.

    python draft_scripts/sample_blend.py <ckpt.pt> [n_clips]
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
from scipy.spatial.transform import Rotation  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from sample_fixab import PACK, XML_DIR, build, stamp      # noqa: E402

OUT = os.path.join(HOID, "draft_scripts/blend_samples")
W, H, FPS = 480, 360, 30


def blend_object(raw_free, raw_known, anchors):
    """Piecewise-linear correction through the anchor errors, trans + rot."""
    out = raw_free.clone()
    ts = np.arange(len(raw_free))
    of = raw_free[:, R.OBJ_TRANS].cpu().numpy()
    ko = raw_known[:, R.OBJ_TRANS].cpu().numpy()
    err = ko[anchors] - of[anchors]
    c = np.stack([np.interp(ts, anchors, err[:, d]) for d in range(3)], axis=1)
    out[:, R.OBJ_TRANS] = torch.from_numpy(of + c).to(raw_free)

    Rf = R._6d_to_mat(raw_free[:, R.OBJ_ROT6D]).cpu().numpy()
    Rk = R._6d_to_mat(raw_known[:, R.OBJ_ROT6D]).cpu().numpy()
    E = np.einsum("aij,akj->aik", Rk[anchors], Rf[anchors])   # R_k R_f^T per anchor
    rv = Rotation.from_matrix(E).as_rotvec()
    rvt = np.stack([np.interp(ts, anchors, rv[:, d]) for d in range(3)], axis=1)
    Rb = np.einsum("tij,tjk->tik", Rotation.from_rotvec(rvt).as_matrix(), Rf)
    out[:, R.OBJ_ROT6D] = torch.from_numpy(
        Rb[:, :2, :].reshape(len(Rb), 6)).to(raw_free)
    return out


def render_two(xml, q_l, q_r, tags, path, title):
    m = mujoco.MjModel.from_xml_path(xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.4, 140.0, -12.0
    look = q_l[0, 0:3].astype(np.float64).copy()
    look[2] = 0.8
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    for t in range(len(q_l)):
        frames = []
        for q, tag in ((q_l, tags[0]), (q_r, tags[1])):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            look[:2] += 0.08 * (q_l[t, 0:2] - look[:2])
            cam.lookat[:] = look
            r.update_scene(d, camera=cam)
            frames.append(stamp(r.render(), [f"{tag}  {title}", f"t {t}/{len(q_l)-1}"]))
        w.append_data(np.hstack(frames))
    w.close()
    r.close()


def main():
    ckpt = sys.argv[1]
    n_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    dev = "cuda"
    state = torch.load(ckpt, map_location=dev)
    net = build(state.get("mode", "native"), dev)
    net.load_state_dict(state["model"])
    net.eval()
    ev = make_loader(PACK, "test", batch_size=8, window=120, train=False, num_workers=0)
    b = next(iter(ev))
    x_gt = b["motion"].to(dev)
    m = b["mask"].float().to(dev)
    cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True,
                         start_pose_drop=0.0)
    diffusion = create_gaussian_diffusion(respacing="ddim100")
    outs = {}
    for tag, rep in (("hard", True), ("free", False)):
        torch.manual_seed(123)
        with torch.no_grad():
            outs[tag] = diffusion.sample(
                net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                text_emb=b["text_emb"].to(dev), guidance=1.0, replace_known=rep,
                bps=b["bps"].to(dev), obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
    meta = json.load(open(os.path.join(PACK, "meta.json")))["seqs"]
    os.makedirs(OUT, exist_ok=True)
    ref = b["obj_ref_rot"].to(dev)
    ds = ev.dataset
    for i in range(n_clips):
        name = b["name"][i]
        obj = meta.get(name, {}).get("object", "largebox")
        xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
        valid = int(m[i].sum().item())
        anchors = sorted(set([0] + list(range(29, valid, 30)) + [valid - 1]))
        raw_h = ds.denormalize(outs["hard"][i])[:valid]
        raw_f = ds.denormalize(outs["free"][i])[:valid]
        raw_k = ds.denormalize(x_gt[i])[:valid]
        raw_b = blend_object(raw_f, raw_k, anchors)
        q_h = R.decode(raw_h, ref[i])["qpos"].cpu().numpy().astype(np.float64)
        q_b = R.decode(raw_b, ref[i])["qpos"].cpu().numpy().astype(np.float64)
        path = os.path.join(OUT, f"blend_{i}_{obj}.mp4")
        render_two(xml, q_h, q_b, ("hard replace", "ramp blend"), path,
                   f"{obj} {name[:24]}")
        print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    main()
