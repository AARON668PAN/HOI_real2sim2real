"""Headless MuJoCo robot videos for 10 successful solves per corpus.

Needs the EGLDeviceEXT PyOpenGL stub on this machine:

    PYOPENGL_PLATFORM=egl MUJOCO_GL=egl python draft_scripts/render_robot10.py
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from collections import defaultdict

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL  # noqa: E402

if not hasattr(EGL, "EGLDeviceEXT"):
    EGL.EGLDeviceEXT = ctypes.c_void_p

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from retargeting.utils.assets import asset_name, clip_id  # noqa: E402

OUT = os.path.join(HOID, "data/processed/v1/preview_10")
XML_DIR = os.path.join(HOID, "retargeting/models/hu_d04")
W, H = 640, 480
FPS = 30
MAX_FRAMES = 240
AZIM, ELEV = 140.0, -12.0
SEED = 0

try:
    FONT = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 16)
except OSError:
    FONT = ImageFont.load_default()


def pick_clips(corpus, n=10):
    man = json.load(open(os.path.join(HOID, f"data/manifests/{corpus}_carry.json")))
    dest = os.path.join(HOID, f"data/processed/v1/{corpus}")
    by = defaultdict(list)
    for e in man:
        cid = clip_id(corpus, e)
        if os.path.isfile(os.path.join(dest, cid + ".npz")):
            by[e["obj"]].append((cid, e["obj"]))
    objs = sorted(by, key=lambda o: -len(by[o]))
    rng = np.random.default_rng(SEED)
    out, used, i = [], set(), 0
    while len(out) < n and objs:
        o = objs[i % len(objs)]
        cands = [x for x in by[o] if x[0] not in used]
        if cands:
            hit = cands[int(rng.integers(0, len(cands)))]
            out.append(hit)
            used.add(hit[0])
        i += 1
        if i > 800:
            break
    return out


def stamp(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    w = 12 + max(int(dr.textlength(t, font=FONT)) for t in lines)
    dr.rectangle((4, 4, w, 8 + 20 * len(lines)), fill=(0, 0, 0))
    for i, t in enumerate(lines):
        dr.text((10, 8 + 20 * i), t, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def scene_option(model, asset):
    """Visual robot meshes + object + floor; hide collision capsules."""
    for name in (asset, "ground"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            model.geom_group[gid] = 1
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    return opt


def camera_setup(model, asset, q0):
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, asset)
    ext = 0.3
    if gid >= 0:
        mid = int(model.geom_dataid[gid])
        if mid >= 0:
            v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            verts = np.asarray(model.mesh_vert[v0:v0 + nv])
            ext = float(np.max(verts.max(0) - verts.min(0)))
    cam.distance = float(np.clip(2.4 + 1.4 * ext, 2.5, 5.8))
    cam.azimuth, cam.elevation = AZIM, ELEV
    look = q0[0:3].astype(np.float64).copy()
    look[2] = float(np.clip(0.55 + 0.25 * ext, 0.65, 1.25))
    cam.lookat[:] = look
    return cam, look


def render_clip(corpus, cid, obj):
    asset = asset_name(corpus, obj)
    xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{asset}.xml")
    npz = os.path.join(HOID, f"data/processed/v1/{corpus}", cid + ".npz")
    q = np.asarray(np.load(npz)["qpos"], np.float64)
    if not os.path.isfile(xml):
        raise FileNotFoundError(xml)
    m = mujoco.MjModel.from_xml_path(xml)
    if m.nq != q.shape[1]:
        raise ValueError(f"nq {m.nq} vs qpos {q.shape}")
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    m.vis.quality.shadowsize = 1024
    d = mujoco.MjData(m)
    opt = scene_option(m, asset)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    cam, look = camera_setup(m, asset, q[0])
    T = len(q)
    step = max(1, int(np.ceil(T / MAX_FRAMES)))
    idxs = list(range(0, T, step))
    rel = os.path.join(corpus, f"{obj}_{cid}.mp4")
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = imageio.get_writer(
        path, fps=FPS, codec="libx264",
        output_params=["-crf", "20", "-pix_fmt", "yuv420p"],
        macro_block_size=1)
    still = None
    for k, t in enumerate(idxs):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        look[:2] += 0.08 * (q[t, 0:2] - look[:2])
        cam.lookat[:2] = look[:2]
        r.update_scene(d, camera=cam, scene_option=opt)
        img = stamp(r.render(), [f"{corpus}  {obj}", cid, f"t {t}/{T - 1}"])
        w.append_data(img)
        if still is None and k >= len(idxs) // 2:
            still = img
    w.close()
    r.close()
    Image.fromarray(still).save(path.replace(".mp4", ".png"))
    print(" ", rel, f"{len(idxs)}f step={step}", flush=True)
    return rel


def write_html(cards):
    blocks = []
    for corpus, rows in cards.items():
        items = []
        for obj, cid, mp4 in rows:
            items.append(
                f'<div class="card"><div class="tag">{obj}</div>'
                f'<video src="{mp4}" controls loop muted></video>'
                f'<p>{cid}</p></div>')
        blocks.append(f"<h2>{corpus}</h2><div class=\"grid\">{''.join(items)}</div>")
    html = f"""<!doctype html><meta charset="utf-8">
<title>preview 10 / robot</title>
<style>
body {{ font: 14px/1.4 system-ui; background:#111; color:#eee; margin:24px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(400px,1fr)); gap:14px; }}
.card {{ background:#1c1c1c; border-radius:8px; overflow:hidden; }}
.tag {{ padding:6px 10px; font-weight:600; background:#333; }}
video {{ width:100%; display:block; background:#000; }}
p {{ margin:8px 10px 12px; color:#bbb; word-break:break-all; }}
</style>
<h1>HU_D04 retargeting — 10 clips × 3 corpora</h1>
<p>MuJoCo robot mesh + object. Same solved qpos as
<code>data/processed/v1/&lt;corpus&gt;</code>.</p>
{''.join(blocks)}
"""
    p = os.path.join(OUT, "index.html")
    open(p, "w").write(html)
    print("html", p)


def main():
    os.makedirs(OUT, exist_ok=True)
    cards = {}
    for corpus in ("grab", "parahome", "omomo"):
        print(corpus, flush=True)
        rows = []
        for cid, obj in pick_clips(corpus):
            mp4 = render_clip(corpus, cid, obj)
            rows.append((obj, cid, mp4))
        cards[corpus] = rows
    write_html(cards)


if __name__ == "__main__":
    main()
