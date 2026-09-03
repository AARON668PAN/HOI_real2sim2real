"""Find candidate START poses for the designed tasks: frames of real clips where the
robot holds the object with an UPRIGHT waist (the user, 2026-09-03: the current
start clip is twisted and ugly). Ranks every candidate frame of the pack split by
waist + root tilt, renders the best ones, writes a contact sheet and a JSON list.

    MUJOCO_GL=egl python HOI/sample/find_start_pose.py <pack> <out_dir>
      env  SPLIT=test  HAND=left  OBJ=fakebox_cube  STRIDE=30 (frames 0,30,60,90 of each window; 0 = frame 0 only)
           ZLO/ZHI  (frame object height window, e.g. 0.85 1.10; unset = any)  TOPN=12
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
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.loader import make_loader          # noqa: E402
from dataset import representation as R         # noqa: E402
from hoid_common import XML_DIR, stamp         # noqa: E402

PACK, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SPLIT = os.environ.get("SPLIT", "test")
HAND = os.environ.get("HAND", "left")
OBJ = os.environ.get("OBJ", "fakebox_cube")
STRIDE = int(os.environ.get("STRIDE", "30"))
ZLO = float(os.environ["ZLO"]) if os.environ.get("ZLO") else None
ZHI = float(os.environ["ZHI"]) if os.environ.get("ZHI") else None
TOPN = int(os.environ.get("TOPN", "12"))
dev = "cpu"

ev = make_loader(PACK, SPLIT, batch_size=64, window=120, train=False, num_workers=0)
ds = ev.dataset
frames = [0] if STRIDE <= 0 else list(range(0, 120, STRIDE))
cands = []
for b in ev:
    for i, nm in enumerate(b["name"]):
        if ds.objects.get(nm) != OBJ:
            continue
        raw = ds.denormalize(b["motion"][i])
        qs = R.decode(raw, b["obj_ref_rot"][i])["qpos"].cpu().numpy().astype(float)   # [T,45]
        wc = b["wrist_contact"][i].cpu().numpy()
        for f in frames:
            if not bool(b["mask"][i][f]):
                continue
            hold = "left" if wc[f, 0] > 0.5 else ("right" if wc[f, 1] > 0.5 else "none")
            if hold != HAND:
                continue
            q = qs[f]
            root_xy, root_z = q[0:2], q[2]
            yaw, pitch, roll = Rot.from_quat([q[4], q[5], q[6], q[3]]).as_euler("zyx")
            waist = np.degrees(q[19:22])                           # yaw, roll, pitch (qpos order)
            rel = q[38:40] - root_xy
            fwd = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
            lat = -np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1]
            obj_z = q[40]
            Rb = Rot.from_quat(q[[42, 43, 44, 41]]).as_matrix()
            tilt = float(np.degrees(np.arccos(np.abs(Rb[2, :]).max())))
            ok = root_z > 0.82 and fwd > 0.10 and np.linalg.norm(rel) > 0.16
            if ZLO is not None and not (ZLO <= obj_z <= ZHI):
                ok = False
            if not ok:
                continue
            score = float(np.abs(waist).sum() + 2.0 * np.degrees(abs(pitch) + abs(roll)))
            cands.append(dict(name=nm, frame=f, score=score,
                              waist_yaw=float(waist[0]), waist_roll=float(waist[1]), waist_pitch=float(waist[2]),
                              root_pitch=float(np.degrees(pitch)), root_roll=float(np.degrees(roll)), root_z=float(root_z),
                              obj_z=float(obj_z), obj_fwd=float(fwd), obj_lat=float(lat), box_tilt=tilt,
                              qpos=q.tolist()))
cands.sort(key=lambda c: c["score"])
print(f"[scan] {len(cands)} candidate frames ({SPLIT}, hand={HAND}, obj={OBJ}, frames={frames}, z=[{ZLO},{ZHI}])")
print(f"{'rank':>4} {'score':>6} {'waist y/r/p':>16} {'root p/r':>10} {'obj z':>5} {'fwd/lat':>10}  name@frame")
for k, c in enumerate(cands[:TOPN * 2]):
    print(f"{k:4d} {c['score']:6.1f} {c['waist_yaw']:5.1f}/{c['waist_roll']:5.1f}/{c['waist_pitch']:5.1f} "
          f"{c['root_pitch']:5.1f}/{c['root_roll']:4.1f} {c['obj_z']:5.2f} {c['obj_fwd']:5.2f}/{c['obj_lat']:5.2f}  {c['name']}@{c['frame']}")
with open(os.path.join(OUT, "candidates.json"), "w") as fh:
    json.dump(cands[:max(TOPN * 4, 40)], fh, indent=1)

# ---- render the top N (two views) ----
m = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, f"hu_d04_31dof_w_{OBJ}.xml"))
d = mujoco.MjData(m)
W, H = 480, 480
m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
tiles = []
for k, c in enumerate(cands[:TOPN]):
    d.qpos[:] = np.asarray(c["qpos"])
    mujoco.mj_forward(m, d)
    views = []
    for az in (150.0, 90.0):
        cam.distance, cam.azimuth, cam.elevation = 2.2, az, -8.0
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.9]
        r.update_scene(d, camera=cam)
        views.append(r.render())
    img = np.concatenate(views, axis=1)
    img = stamp(img, [f"#{k}  {c['name'][:52]} @ frame {c['frame']}",
                      f"waist yaw/roll/pitch {c['waist_yaw']:.0f}/{c['waist_roll']:.0f}/{c['waist_pitch']:.0f} deg   root pitch/roll {c['root_pitch']:.0f}/{c['root_roll']:.0f}",
                      f"object z {c['obj_z']:.2f} m  fwd {c['obj_fwd']:.2f}  lat {c['obj_lat']:.2f}   box tilt {c['box_tilt']:.0f} deg"])
    imageio.imwrite(os.path.join(OUT, f"cand_{k:02d}.png"), img)
    tiles.append(img)
if tiles:
    cols = 3
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        rr, cc = divmod(k, cols)
        sheet[rr * h:(rr + 1) * h, cc * w:(cc + 1) * w] = t[:, :, :3]
    imageio.imwrite(os.path.join(OUT, "sheet.png"), sheet)
    print(f"[scan] wrote {OUT}/sheet.png and cand_XX.png for the top {len(tiles)}")
