"""GT | sample replay pairs with the CONDITIONING made visible:

  yellow translucent spheres   every waypoint target, on screen the whole time
  green sphere + orange object the +-2 frames around each anchor -- the moment
                               the condition bites; the object should be inside
                               the sphere right then
  blue-tinted robot, t<3       the imposed frame-0 start pose
  text stamps                  WAYPOINT / START POSE markers

    python draft_scripts/cond_vis_render.py <ckpt> <pack> <obj1,..> [n]
"""
import ctypes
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
from sample_fixab import XML_DIR, build, stamp            # noqa: E402

CKPT = PACK = None
WANT = ()
N = 3
OUT = os.path.join(HOID, "draft_scripts/cond_vis")
W, H, FPS = 480, 360, 30


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0], dtype=np.float64),
                        np.asarray(pos, dtype=np.float64),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1


def render_cond_pair(xml, obj, q_gt, q_sm, anchors, targets, path, title):
    m = mujoco.MjModel.from_xml_path(xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    obj_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, obj)
    base_rgba = m.geom_rgba.copy()
    robot_gids = [g for g in range(m.ngeom)
                  if g != obj_gid and base_rgba[g, 3] > 0.5]
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.4, 140.0, -12.0
    look = q_gt[0, 0:3].astype(np.float64).copy()
    look[2] = 0.8
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    T = len(q_gt)
    for t in range(T):
        near = any(abs(t - a) <= 2 for a in anchors)
        frames = []
        for q, tag in ((q_gt, "GT"), (q_sm, "sample")):
            m.geom_rgba[:] = base_rgba
            if t < 3:
                m.geom_rgba[robot_gids] = [0.45, 0.62, 1.0, 1.0]
            if near:
                m.geom_rgba[obj_gid] = [1.0, 0.45, 0.05, 1.0]
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            look[:2] += 0.08 * (q_gt[t, 0:2] - look[:2])
            cam.lookat[:] = look
            r.update_scene(d, camera=cam)
            for a, p in zip(anchors, targets):
                if abs(t - a) <= 2:
                    add_sphere(r.scene, p, 0.055, [0.15, 0.9, 0.25, 0.85])
                else:
                    add_sphere(r.scene, p, 0.035, [1.0, 0.85, 0.15, 0.4])
            lines = [f"{tag}  {title}", f"t {t}/{T - 1}"]
            if t < 3:
                lines.append("START POSE (imposed)")
            if near:
                lines.append("WAYPOINT frame")
            frames.append(stamp(r.render(), lines))
        w.append_data(np.hstack(frames))
    w.close()
    r.close()


def main():
    dev = "cuda"
    state = torch.load(CKPT, map_location=dev)
    net = build(state.get("mode", "native"), dev)
    net.load_state_dict(state["model"])
    net.eval()
    ev = make_loader(PACK, "test", batch_size=64, window=120, train=False,
                     num_workers=0)
    ds = ev.dataset
    seen, keep = set(), []
    for k, (nm, _) in enumerate(ds.index):
        if ds.objects.get(nm) in WANT and nm not in seen:
            seen.add(nm)
            keep.append(k)
    keep = keep[:N]
    if not keep:
        raise SystemExit(f"no {WANT} in {PACK} test split")
    from torch.utils.data import DataLoader, Subset
    b = next(iter(DataLoader(Subset(ds, keep), batch_size=len(keep))))
    idx = list(range(len(keep)))
    x_gt = b["motion"].to(dev)
    mk = b["mask"].float().to(dev)
    cm = build_cond_mask(x_gt, mk, waypoint_every=30, start_pose=True,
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
        valid = int(mk[i].sum().item())
        anchors = sorted(set([0] + list(range(29, valid, 30)) + [valid - 1]))
        raw_g = ds.denormalize(x_gt[i])[:valid]
        raw_s = ds.denormalize(out[i])[:valid]
        targets = raw_g[anchors][:, R.OBJ_TRANS].cpu().numpy().astype(float)
        q_g = R.decode(raw_g, ref[i])["qpos"].cpu().numpy().astype(float)
        q_s = R.decode(raw_s, ref[i])["qpos"].cpu().numpy().astype(float)
        xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
        path = os.path.join(OUT, f"condvis_{i}_{obj}.mp4")
        render_cond_pair(xml, obj, q_g, q_s, anchors, targets, path,
                         f"{obj} {name[:22]}")
        print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    CKPT, PACK = sys.argv[1], sys.argv[2]
    WANT = tuple(sys.argv[3].split(","))
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    main()
