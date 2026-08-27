"""10 successful solves per corpus, headless wireframe (no GL)."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

os.environ.setdefault("MUJOCO_GL", "disable")

import imageio.v2 as imageio
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from HOI.utils.fk import ForwardKinematics  # noqa: E402
from HOI.utils.paths import URDF  # noqa: E402
from retargeting.utils.assets import MODELS, asset_name, clip_id  # noqa: E402

OUT = os.path.join(HOID, "data/processed/v1/preview_10")
STEP = 2
MAX_OUT = 90
FPS = 15
W, H = 640, 400
SEED = 0

BONES_H = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (12, 13),
    (11, 14), (14, 15), (15, 16), (16, 17),
    (11, 33), (33, 34), (34, 35), (35, 36),
]
BONES_X = (
    (0, 1), (0, 2), (0, 3),
    (1, 4), (2, 5), (3, 6),
    (4, 7), (5, 8), (6, 9),
    (7, 10), (8, 11), (9, 12), (9, 13), (9, 14),
    (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19),
    (18, 20), (19, 21),
)
BONES_R = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    (15, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),
    (15, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31),
]
SKEL = {
    "omomo": dict(bones=BONES_H, wrists=(17, 36), toes=(4, 8)),
    "grab": dict(bones=BONES_X, wrists=(20, 21), toes=(10, 11)),
    "parahome": dict(bones=BONES_X, wrists=(20, 21), toes=(10, 11)),
}

try:
    FONT = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
except OSError:
    FONT = ImageFont.load_default()

_MESH = {}
_FK = None


def fk():
    global _FK
    if _FK is None:
        _FK = ForwardKinematics(URDF, device="cpu")
    return _FK


def mesh_verts(asset):
    if asset not in _MESH:
        m = trimesh.load(os.path.join(MODELS, asset, f"{asset}.obj"), force="mesh")
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
        if len(f) > 800:
            f = f[np.random.default_rng(0).choice(len(f), 800, replace=False)]
        _MESH[asset] = (v, f, float(np.max(m.extents)))
    return _MESH[asset]


def pose_apply(pose, verts):
    rot = R.from_quat(pose[[1, 2, 3, 0]])
    return rot.apply(verts) + pose[4:7]


def project(pts, look, dist):
    az, el = np.deg2rad(145.0), np.deg2rad(-18.0)
    eye = look + dist * np.array([
        np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = look - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / (np.linalg.norm(right) + 1e-9)
    up = np.cross(right, fwd)
    rel = pts - eye
    x, y, z = rel @ right, rel @ up, np.clip(rel @ fwd, 0.05, None)
    fl = 0.9 * H
    u = W * 0.5 + fl * x / z
    v = H * 0.55 - fl * y / z
    return np.stack([u, v], 1), z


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


def render_clip(corpus, cid, obj):
    asset = asset_name(corpus, obj)
    z = np.load(os.path.join(HOID, f"data/processed/v1/{corpus}", cid + ".npz"))
    q = np.asarray(z["qpos"], np.float32)
    human = np.asarray(z["human_joints"], np.float64)
    T = min(len(q), len(human))
    robot = fk().from_qpos(torch.from_numpy(q[:T]))[0].numpy()
    _, _, ext = mesh_verts(asset)
    dist = float(np.clip(2.6 + 1.2 * ext, 2.8, 5.5))
    sk = SKEL[corpus]
    rel = os.path.join(corpus, f"{obj}_{cid}.mp4")
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = imageio.get_writer(
        path, fps=FPS, codec="libx264",
        output_params=["-crf", "24", "-pix_fmt", "yuv420p"],
        macro_block_size=1)
    look = q[0, 0:3].astype(np.float64).copy()
    look[2] = 0.7
    idxs = list(range(0, T, STEP))[:MAX_OUT]
    still = None
    for t in idxs:
        im = Image.new("RGB", (W, H), (18, 20, 24))
        dr = ImageDraw.Draw(im)
        look[:2] = 0.85 * look[:2] + 0.15 * q[t, 0:2]
        pose = np.concatenate([q[t, 41:45], q[t, 38:41]])
        v, f, _ = mesh_verts(asset)
        uv, zz = project(pose_apply(pose, v), look, dist)
        tri, depth = uv[f], zz[f].mean(1)
        for k in np.argsort(-depth)[::2]:
            tt = tri[k]
            if np.any(~np.isfinite(tt)):
                continue
            dr.polygon([tuple(p) for p in tt], outline=(160, 185, 210))
        gpts, gz = project(np.array([
            [look[0] + x, look[1] + y, 0.0]
            for x in np.linspace(-2, 2, 9) for y in (-2, 2)] + [
            [look[0] + x, look[1] + y, 0.0]
            for y in np.linspace(-2, 2, 9) for x in (-2, 2)]), look, dist)
        for i in range(0, len(gpts), 2):
            dr.line([tuple(gpts[i]), tuple(gpts[i + 1])], fill=(50, 60, 70), width=1)
        for joints, bones, col, wr, toe in (
            (human[min(t, len(human) - 1)], sk["bones"], (180, 180, 185),
             sk["wrists"], sk["toes"]),
            (robot[t], BONES_R, (80, 170, 255), (24, 31), ()),
        ):
            uv, zz = project(joints, look, dist)
            for a, b in bones:
                if a >= len(uv) or b >= len(uv):
                    continue
                dr.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=3)
            for i in wr:
                r = 6
                dr.ellipse([uv[i, 0] - r, uv[i, 1] - r, uv[i, 0] + r, uv[i, 1] + r],
                           fill=(220, 40, 40))
            for i in toe:
                r = 5
                dr.ellipse([uv[i, 0] - r, uv[i, 1] - r, uv[i, 0] + r, uv[i, 1] + r],
                           fill=(40, 200, 80))
        tag = f"{corpus}  {obj}  {cid}"
        box = ImageDraw.Draw(im)
        box.rectangle((4, 4, 12 + int(box.textlength(tag, font=FONT)), 26), fill=(0, 0, 0))
        box.text((10, 6), tag, fill=(255, 255, 255), font=FONT)
        arr = np.asarray(im)
        w.append_data(arr)
        if still is None and t >= idxs[len(idxs) // 2]:
            still = arr
    w.close()
    png = path.replace(".mp4", ".png")
    Image.fromarray(still).save(png)
    print(" ", rel, flush=True)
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
<title>preview 10 / corpus</title>
<style>
body {{ font: 14px/1.4 system-ui; background:#111; color:#eee; margin:24px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(400px,1fr)); gap:14px; }}
.card {{ background:#1c1c1c; border-radius:8px; overflow:hidden; }}
.tag {{ padding:6px 10px; font-weight:600; background:#333; }}
video {{ width:100%; display:block; background:#000; }}
p {{ margin:8px 10px 12px; color:#bbb; word-break:break-all; }}
</style>
<h1>10 solves × 3 corpora</h1>
<p>Cyan = robot, grey = human, red = wrists. Open in a browser if the editor
preview is blank.</p>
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
