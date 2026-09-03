"""Overlay render: HU_D04 solve + scaled human J22 + GRAIL object contact cloud, one camera.
    python grail_overlay_render.py <solve_npz> <out_dir> [tag] [scene_xml]
"""
import os, sys, ctypes, json
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, mujoco, imageio.v2 as imageio, torch
from PIL import Image, ImageDraw, ImageFont
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, HOID)
from retargeting.loaders import grail
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
W, H = 800, 600
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
except OSError: FONT = ImageFont.load_default()

def add_sphere(scene, p, r, rgba):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), np.asarray(p, np.float64), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1

def add_capsule(scene, a, b, r, rgba):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, np.asarray(a, np.float64), np.asarray(b, np.float64))
    scene.ngeom += 1

def main(npz, out_dir, tag="pilot", xml=None):
    seq = os.path.basename(npz)[:-4]
    z = np.load(npz, allow_pickle=True); q = np.asarray(z["qpos"], np.float64); Hn = np.asarray(z["human_joints"], np.float64)
    d = grail.load(seq, 1.613); s = d["scale"]; a, b = d["window"]
    op = d["obj_pose"].copy(); op[:, 4:6] *= s; op[:, 6] = op[0, 6] + (op[:, 6] - op[0, 6]) * s   # preprocess_motion_data rule
    raw = grail.read_raw(seq); R = np.asarray(raw["obj_data"]["obj_R"], np.float64); cp = raw["obj_data"]["obj_contact_points"]
    cloud = [v for h in cp for v in cp[h].values() if len(v)]
    cloud = np.unique(np.round(np.concatenate(cloud), 3), axis=0) if cloud else np.zeros((0, 3))
    if len(cloud) > 250: cloud = cloud[np.random.default_rng(0).choice(len(cloud), 250, replace=False)]
    side = 31 if d["side"] == "right" else 24; hj = 21 if d["side"] == "right" else 20
    fk = ForwardKinematics(URDF)
    with torch.no_grad(): pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
    pos = pos.numpy(); rw = pos[:, side]
    werr = np.linalg.norm(rw - Hn[:, hj], axis=1)
    m = mujoco.MjModel.from_xml_path(xml or f"{HOID}/retargeting/models/hu_d04/hu_d04_31dof_w_largebox.xml")
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W); m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    md = mujoco.MjData(m); r = mujoco.Renderer(m, H, W, max_geom=6000)
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.6, 140.0, -14.0
    look = q[0, :3].copy(); look[2] = 0.85
    os.makedirs(out_dir, exist_ok=True)
    w = imageio.get_writer(f"{out_dir}/{tag}_{seq}_overlay.mp4", fps=30, codec="libx264", output_params=["-crf", "24"], macro_block_size=1)
    keep = sorted({0, a, (a + b) // 2, b - 1})
    for t in range(len(q)):
        md.qpos[:] = q[t]; mujoco.mj_forward(m, md)
        look[:2] += 0.08 * (q[t, :2] - look[:2]); cam.lookat[:] = look
        r.update_scene(md, camera=cam); sc = r.scene
        for j, p in enumerate(PARENTS):
            if p >= 0: add_capsule(sc, Hn[t, j], Hn[t, p], 0.012, (0.95, 0.95, 1.0, 0.9))
        for j in range(22): add_sphere(sc, Hn[t, j], 0.022, (0.3, 0.55, 1.0, 1.0))
        wc = cloud @ R[t].T + op[t, 4:7]
        for p in wc: add_sphere(sc, p, 0.006, (0.2, 0.9, 0.35, 0.9))
        for hand, col in (("left_hand", (1, 0.3, 0.3, 1)), ("right_hand", (1, 0.2, 0.2, 1))):
            v = cp[hand].get(t)
            if v is not None and len(v):
                vv = np.asarray(v)[:: max(1, len(v) // 40)] @ R[t].T + op[t, 4:7]
                for p in vv: add_sphere(sc, p, 0.009, col)
        add_sphere(sc, rw[t], 0.03, (1.0, 0.85, 0.1, 0.9))
        img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
        lines = [f"{seq}", f"t {t}/{len(q)-1}  {'INTERACTION' if a <= t < b else 'approach'}  side {d['side']}",
                 f"robot wrist(yellow) - human wrist err {werr[t]*100:4.1f} cm   scale {s:.3f}  floor {d['floor_z']:+.3f}",
                 "blue=human J22 (scaled)  green=object contact cloud  red=live contact pts"]
        y = 8
        for sline in lines: dr.text((10, y), sline, fill=(255, 235, 90), font=FONT); y += 19
        fr = np.asarray(img); w.append_data(fr)
        if t in keep: img.save(f"{out_dir}/{tag}_{seq}_f{t:03d}.png")
    w.close()
    stats = {"seq": seq, "window": [a, b], "side": d["side"], "scale": s, "floor_z": d["floor_z"],
             "wrist_err_cm_median_window": float(np.median(werr[a:b]) * 100), "wrist_err_cm_max": float(werr.max() * 100),
             "root_z_median": float(np.median(q[:, 2])), "frames": int(len(q)), "keyframes": keep}
    txt = json.dumps(stats, indent=1, default=float)
    with open(f"{out_dir}/{tag}_{seq}_stats.json", "w") as f:
        f.write(txt)
    print(txt.replace("\n", " "))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "pilot", sys.argv[4] if len(sys.argv) > 4 else None)
