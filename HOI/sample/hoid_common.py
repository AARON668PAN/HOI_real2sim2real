"""Shared bits of the draft scripts: the scene XML directory, checkpoint -> model,
text stamping on rendered frames, and a GT | sample side-by-side renderer."""
import ctypes
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from OpenGL import EGL  # noqa: E402
if not hasattr(EGL, "EGLDeviceEXT"):
    EGL.EGLDeviceEXT = ctypes.c_void_p

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
from HOI.configs import RECIPES                 # noqa: E402
from HOI.model.coarsenet import OliCoarseNet    # noqa: E402

XML_DIR = os.path.join(HOID, "retargeting/models/hu_d04")
W, H, FPS = 640, 480, 30
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 14)
except OSError:
    FONT = ImageFont.load_default()


def build(mode, device, model_cfg=None):
    """Model from a checkpoint's recipe_dict["model"] (mode is a legacy field, ignored)."""
    net = OliCoarseNet(**(model_cfg or RECIPES["waypoint_pos"]["model"]))
    return net.to(device)


def stamp(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    y = 6
    for s in lines:
        dr.text((8, y), s, fill=(255, 255, 60), font=FONT)
        y += 18
    return np.asarray(im)


def render_pair(xml, q_gt, q_sm, path, title, tags=("GT", "sample")):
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
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"], macro_block_size=1)
    T = len(q_gt)
    for t in range(T):
        frames = []
        look[:2] += 0.08 * (q_gt[t, 0:2] - look[:2])
        cam.lookat[:] = look
        for q, tag in ((q_gt, tags[0]), (q_sm, tags[1])):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            frames.append(stamp(r.render(), [f"{tag}  {title}", f"t {t}/{T-1}"]))
        w.append_data(np.hstack(frames))
    w.close()
    r.close()


def add_sphere(scn, pos, radius, rgba):
    """Add a marker sphere to a MuJoCo render scene."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0], dtype=np.float64),
                        np.asarray(pos, dtype=np.float64),
                        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1
