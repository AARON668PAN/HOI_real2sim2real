"""Headless preview of omomo_sample100 (no GL). Robot FK + projected object mesh."""
from __future__ import annotations

import json
import os
import sys

# MuJoCo is pulled in via pytorch_kinematics; default EGL backend crashes here.
os.environ.setdefault("MUJOCO_GL", "disable")

import imageio.v2 as imageio
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from HOI.utils.fk import BODY_NAMES, ForwardKinematics  # noqa: E402
from HOI.utils.paths import URDF  # noqa: E402
from retargeting.loaders.omomo import load  # noqa: E402
from retargeting.utils.mesh_utils import ensure_object_z_min  # noqa: E402

DEST = os.path.join(HOID, "data/processed/v1/omomo")
OUT = os.path.join(DEST, "preview")
MODELS = os.path.join(HOID, "retargeting/models")
ROBOT_H = 1.613
STEP = 2
FPS = 15
W, H = 640, 400

BONES_H = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (12, 13),
    (11, 14), (14, 15), (15, 16), (16, 17),
    (11, 33), (33, 34), (34, 35), (35, 36),
]
LW, RW, LTOE, RTOE = 17, 36, 4, 8
BONES_R = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    (15, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),
    (15, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31),
]

OK = [
    ("plasticbox", "sub8_plasticbox_022"),
    ("suitcase", "sub1_suitcase_010"),
    ("largebox", "sub7_largebox_028"),
    ("woodchair", "sub13_woodchair_037"),
    ("tripod", "sub14_tripod_043"),
    ("trashcan", "sub16_trashcan_018"),
    ("monitor", "sub11_monitor_064"),
]
FAIL = [
    ("smalltable", "sub6_smalltable_024"),
    ("largetable", "sub3_largetable_005"),
    ("floorlamp", "sub11_floorlamp_006"),
    ("whitechair", "sub16_whitechair_013"),
    ("woodchair", "sub13_woodchair_014"),
]

try:
    FONT = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
except OSError:
    FONT = ImageFont.load_default()

_MESH = {}
_FK = None


def mesh_verts(obj):
    if obj not in _MESH:
        m = trimesh.load(os.path.join(MODELS, obj, f"{obj}.obj"), force="mesh")
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
        if len(f) > 800:
            rng = np.random.default_rng(0)
            f = f[rng.choice(len(f), 800, replace=False)]
        _MESH[obj] = (v, f)
    return _MESH[obj]


def fk():
    global _FK
    if _FK is None:
        _FK = ForwardKinematics(URDF, device="cpu")
    return _FK


def pose_apply(pose, verts):
    rot = R.from_quat(pose[[1, 2, 3, 0]])  # xyzw from qwxyz
    return rot.apply(verts) + pose[4:7]


def project(pts, look, azim=145.0, elev=-18.0, dist=3.2):
    az, el = np.deg2rad(azim), np.deg2rad(elev)
    eye = look + dist * np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el),
    ])
    fwd = look - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / (np.linalg.norm(right) + 1e-9)
    up = np.cross(right, fwd)
    rel = pts - eye
    x = rel @ right
    y = rel @ up
    z = rel @ fwd
    z = np.clip(z, 0.05, None)
    fl = 0.9 * H
    u = W * 0.5 + fl * x / z
    v = H * 0.55 - fl * y / z
    return np.stack([u, v], 1), z


def stamp(im, lines, hot=False):
    dr = ImageDraw.Draw(im)
    width = 12 + max(int(dr.textlength(t, font=FONT)) for t in lines) + 12
    box_h = 8 + 18 * len(lines)
    dr.rectangle((4, 4, width, box_h), fill=(140, 20, 20) if hot else (0, 0, 0))
    for i, t in enumerate(lines):
        dr.text((10, 6 + 18 * i), t, fill=(255, 220, 80) if hot else (255, 255, 255),
                font=FONT)
    return im


def draw_grid(dr, look):
    xs = np.linspace(-2, 2, 9) + look[0]
    ys = np.linspace(-2, 2, 9) + look[1]
    pts = []
    segs = []
    for x in xs:
        a, b = np.array([x, ys[0], 0.0]), np.array([x, ys[-1], 0.0])
        segs.append((len(pts), len(pts) + 1)); pts.extend([a, b])
    for y in ys:
        a, b = np.array([xs[0], y, 0.0]), np.array([xs[-1], y, 0.0])
        segs.append((len(pts), len(pts) + 1)); pts.extend([a, b])
    uv, z = project(np.asarray(pts), look)
    for i, j in segs:
        if z[i] < 0.1 or z[j] < 0.1:
            continue
        dr.line([tuple(uv[i]), tuple(uv[j])], fill=(50, 60, 70), width=1)


def draw_object(dr, obj, pose, look):
    v, f = mesh_verts(obj)
    wld = pose_apply(pose, v)
    uv, z = project(wld, look)
    tri = uv[f]
    depth = z[f].mean(1)
    order = np.argsort(-depth)
    for k in order[::2]:
        t = tri[k]
        if np.any(~np.isfinite(t)):
            continue
        dr.polygon([tuple(p) for p in t], outline=(160, 185, 210))


def draw_skel(dr, joints, bones, look, color, wrists=(), toes=()):
    uv, z = project(joints, look)
    for a, b in bones:
        if z[a] < 0.1 or z[b] < 0.1:
            continue
        dr.line([tuple(uv[a]), tuple(uv[b])], fill=color, width=3)
    for i, fill, r in [(i, (220, 40, 40), 6) for i in wrists] + [
            (i, (40, 200, 80), 5) for i in toes]:
        dr.ellipse([uv[i, 0] - r, uv[i, 1] - r, uv[i, 0] + r, uv[i, 1] + r],
                   fill=fill)


def writer(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return imageio.get_writer(
        path, fps=FPS, codec="libx264",
        output_params=["-crf", "24", "-pix_fmt", "yuv420p"],
        macro_block_size=1)


def prep_demo(seq):
    d = load(seq, ROBOT_H)
    human = np.asarray(d["human_joints"], np.float64).copy()
    objp = np.asarray(d["obj_pose"], np.float64).copy()
    z_min = human[:, [LTOE, RTOE], 2].min()
    if z_min >= 0.1:
        z_min -= 0.1
    human[:, :, 2] -= z_min
    s = float(d["scale"])
    human = human * s
    objp[:, -3:-1] *= s
    objp[:, -1] = objp[0, -1] + (objp[:, -1] - objp[0, -1]) * s
    lifted, z_rest, lift, _ = ensure_object_z_min(objp, z_min=0.40)
    return human, objp, lifted, z_rest, lift


def render_ok(obj, cid):
    z = np.load(os.path.join(DEST, cid + ".npz"))
    q = np.asarray(z["qpos"], np.float32)
    human = np.asarray(z["human_joints"], np.float64)
    T = min(len(q), len(human))
    pos, _ = fk().from_qpos(torch.from_numpy(q[:T]))
    robot = pos.numpy()
    path = os.path.join(OUT, f"ok_{obj}_{cid}.mp4")
    w = writer(path)
    look = q[0, 0:3].astype(np.float64).copy()
    look[2] = 0.7
    for t in range(0, T, STEP):
        im = Image.new("RGB", (W, H), (18, 20, 24))
        dr = ImageDraw.Draw(im)
        look[:2] = 0.85 * look[:2] + 0.15 * q[t, 0:2]
        pose = np.concatenate([q[t, 41:45], q[t, 38:41]])  # qwxyz + xyz
        draw_grid(dr, look)
        draw_object(dr, obj, pose, look)
        ht = human[min(t, len(human) - 1)]
        draw_skel(dr, ht, BONES_H, look, color=(180, 180, 185),
                  wrists=(LW, RW), toes=(LTOE, RTOE))
        draw_skel(dr, robot[t], BONES_R, look, color=(80, 170, 255),
                  wrists=(24, 31))
        stamp(im, [f"OK  {obj}  {cid}", f"f{t:03d}/{T-1}  cyan=robot  grey=human"])
        w.append_data(np.asarray(im))
    w.close()
    print("ok", path, flush=True)
    return os.path.basename(path)


def render_fail(obj, cid):
    human, _raw, lifted, z_rest, lift = prep_demo(cid)
    path = os.path.join(OUT, f"fail_{obj}_{cid}.mp4")
    w = writer(path)
    T = len(human)
    look = human[0, 0].astype(np.float64).copy()
    why = (f"lift {z_rest*100:.0f}->{(z_rest+lift)*100:.0f}cm + feet locked"
           if lift > 1e-3 else "no lift; SQP infeasible (reach/collision/feet)")
    for t in range(0, T, STEP):
        im = Image.new("RGB", (W, H), (18, 20, 24))
        dr = ImageDraw.Draw(im)
        look[:2] = 0.85 * look[:2] + 0.15 * human[t, 0, :2]
        look[2] = 0.7
        draw_grid(dr, look)
        draw_object(dr, obj, lifted[t], look)
        draw_skel(dr, human[t], BONES_H, look, color=(220, 220, 225),
                  wrists=(LW, RW), toes=(LTOE, RTOE))
        hz = 0.5 * (human[t, LW, 2] + human[t, RW, 2])
        stamp(im, [
            f"FAIL  {obj}  {cid}",
            why,
            f"f{t:03d}  wrist_z={hz*100:.0f}cm  obj_z={lifted[t,6]*100:.0f}cm  "
            f"toe={human[t,LTOE,2]*100:.0f}cm",
        ], hot=True)
        w.append_data(np.asarray(im))
    w.close()
    print("fail", path, "rest", round(z_rest, 3), "lift", round(lift, 3), flush=True)
    return os.path.basename(path), z_rest, lift


def write_html(ok_rows, fail_rows):
    cards = []
    for kind, obj, cid, mp4, extra in ok_rows + fail_rows:
        color = "#1a7f37" if kind == "OK" else "#b42318"
        cards.append(
            f'<div class="card"><div class="tag" style="background:{color}">{kind} · {obj}</div>'
            f'<video src="{mp4}" controls loop muted></video>'
            f'<p>{cid}<br>{extra}</p></div>')
    html = f"""<!doctype html><meta charset="utf-8">
<title>omomo sample100 preview</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; background: #111; color: #eee; margin: 24px; }}
h1 {{ font-size: 18px; font-weight: 600; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
.card {{ background: #1c1c1c; border-radius: 8px; overflow: hidden; }}
.tag {{ padding: 6px 10px; font-weight: 600; }}
video {{ width: 100%; display: block; background: #000; }}
p {{ margin: 8px 10px 12px; color: #bbb; }}
</style>
<h1>OMOMO sample100 — robot OK vs solver-view FAIL</h1>
<p>Cyan = robot, grey = human, red = wrists, green = toes, object = metric mesh
in the pose the SQP sees (including the 40 cm rest-height lift). Open in a
browser if the editor preview is blank.</p>
<div class="grid">{''.join(cards)}</div>
"""
    p = os.path.join(OUT, "index.html")
    open(p, "w").write(html)
    print("html", p)


def main():
    os.makedirs(OUT, exist_ok=True)
    ok_rows, fail_rows = [], []
    for obj, cid in OK:
        mp4 = render_ok(obj, cid)
        ok_rows.append(("OK", obj, cid, mp4, "robot qpos + human ghost"))
    for obj, cid in FAIL:
        mp4, z_rest, lift = render_fail(obj, cid)
        extra = f"rest {z_rest*100:.0f}cm · lift {lift*100:.0f}cm · infeasible"
        fail_rows.append(("FAIL", obj, cid, mp4, extra))
    write_html(ok_rows, fail_rows)


if __name__ == "__main__":
    main()
