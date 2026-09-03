"""Diagnostic render: WHAT point the palm IK is solving for, frame by frame.

Draws on the proxy-box scene:  magenta = IK target (human palm -> object frame ->
snapped onto the box AABB + margin), yellow = robot palm centre (wrist_roll + (0,0,-0.115)),
blue = human palm point (loader hand_point="palm"), cyan line = palm -> target error.
Second panel: collision geoms only (group 0), so hand-mesh vs box penetration is visible.

    python retargeting/scripts/grail_ik_target_vis.py <solve_npz> <meta_json> <out_dir> [qpos_key] [frames...]
"""
import os, sys, ctypes, json
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, mujoco, torch
from PIL import Image, ImageDraw, ImageFont
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, HOID)
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
from retargeting.utils.hand_ik import (_PALM_LOCAL, _hand_collision_geoms, _hand_penetration, _object_geom_id,
                                       human_wrist_world)
from retargeting.configs.data_type import SMPLX_DEMO_JOINTS
W, H = 640, 480
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
except OSError: FONT = ImageFont.load_default()

def sphere(scene, p, r, rgba):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32)); scene.ngeom += 1

def line(scene, a, b, r, rgba):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, np.asarray(a, float), np.asarray(b, float)); scene.ngeom += 1

def main(npz, meta_path, out_dir, key="qpos", frames=None):
    meta = json.load(open(meta_path)); z = np.load(npz, allow_pickle=True)
    q = np.asarray(z[key], float); Hn = np.asarray(z["human_joints"], float); a, b = meta["window"]
    side = "right"; jkey = "R_Wrist"; wb = 31
    xml = f"{HOID}/retargeting/models/hu_d04/hu_d04_31dof_w_{meta['proxy']}.xml"
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    gids = _hand_collision_geoms(m, side); obj = _object_geom_id(m, meta["proxy"])
    lo, hi = -np.asarray(meta["dims"]) / 2, np.asarray(meta["dims"]) / 2
    fk = ForwardKinematics(URDF)
    with torch.no_grad(): pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
    pos, rot = pos.numpy(), rot.numpy(); palm = pos[:, wb] + np.einsum("tij,j->ti", rot[:, wb], [0, 0, -0.115])
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W); m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    r = mujoco.Renderer(m, H, W, max_geom=4000); cam = mujoco.MjvCamera()
    opt_all = mujoco.MjvOption(); opt_col = mujoco.MjvOption(); opt_col.geomgroup[:] = 0; opt_col.geomgroup[0] = 1
    os.makedirs(out_dir, exist_ok=True); tag = os.path.basename(npz)[:-4]
    frames = frames or sorted({a, a + 8, (a + b) // 2, b - 12, b - 1})
    rows = []
    for t in frames:
        d.qpos[:] = q[t]; mujoco.mj_forward(m, d)
        op = q[t, 38:45]                                   # MuJoCo order [x y z qw qx qy qz]; demo == aug here (no lift/tilt)
        if "ik_target" in z.files and not np.isnan(z["ik_target"][t]).any():
            tgt = np.asarray(z["ik_target"][t], float)                     # v3: stored locked-face target
        else:
            tgt = human_wrist_world(Hn[t], SMPLX_DEMO_JOINTS, op, op, jkey, snap_aabb=(lo, hi), snap_margin=meta.get("snap_margin", 0.01))
        pen = _hand_penetration(m, d, gids, obj, 0.0) * 100
        cam.lookat[:] = op[:3]; cam.distance, cam.azimuth, cam.elevation = 0.9, 140.0, -20.0     # hand close-up, camera on the box
        panels = []
        for opt, label in ((opt_all, "visual"), (opt_col, "collision geoms only")):
            r.update_scene(d, camera=cam, scene_option=opt); sc = r.scene
            sphere(sc, tgt, 0.012, (1, 0.2, 1, 1)); sphere(sc, palm[t], 0.012, (1, 0.85, 0.1, 1)); sphere(sc, Hn[t, 21], 0.010, (0.3, 0.55, 1, 1))
            line(sc, palm[t], tgt, 0.003, (0.2, 0.9, 1, 1))
            img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
            err = np.linalg.norm(palm[t] - tgt) * 100
            for i, s in enumerate([f"{tag} [{key}] t={t} {'IK-ON' if a <= t < b else 'off'}  ({label})",
                                   f"magenta=IK target  yellow=robot palm  blue=human palm   palm->target {err:4.1f} cm",
                                   f"hand HULL (thumb incl.) penetration: {pen:4.1f} cm"]):
                dr.text((8, 6 + 17 * i), s, fill=(255, 235, 90), font=FONT)
            panels.append(img)
        row = Image.new("RGB", (2 * W + 8, H), (15, 15, 20)); row.paste(panels[0], (0, 0)); row.paste(panels[1], (W + 8, 0)); rows.append(row)
        row.save(f"{out_dir}/target_{tag}_{key}_f{t:03d}.png")
    sheet = Image.new("RGB", (rows[0].width, len(rows) * (H + 8)), (15, 15, 20))
    for i, row in enumerate(rows): sheet.paste(row, (0, i * (H + 8)))
    sheet.save(f"{out_dir}/target_{tag}_{key}_sheet.png"); print("wrote", f"{out_dir}/target_{tag}_{key}_sheet.png", "frames", frames)

if __name__ == "__main__":
    fr = [int(x) for x in sys.argv[5:]] or None
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "qpos", fr)
