"""Visualise the hand-following error of a designed task: blue = palm point (wrist + PALM_OFF), red = grasp
target on the designed box face, green = centre of the MODEL-OWN object (pre-blend), capsule = palm->target.
Left panel: raw model output; right: after grip-IK. Also writes a distance-vs-time plot.
    MUJOCO_GL=egl python draft_scripts/task_vis_error.py <task_pass.npz> <out_prefix>"""
import ctypes, os, sys
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, mujoco, imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HOID); sys.path.insert(0, os.path.join(HOID, "draft_scripts"))
from sample_fixab import XML_DIR, stamp
z = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]; obj = str(z["obj"]); q, qr = z["q"], z["q_raw"]; tg = z["targets"]; go = z["gen_obj"]; T = len(q); hs = int(z["hold_side"])
m = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")); d = mujoco.MjData(m)
_wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{'left' if hs == 0 else 'right'}_wrist_roll_link")
def palm_of(qq):                                   # palm point = wrist_roll + R*(0,0,-0.115), computed here (not trusted from the npz)
    P = np.zeros((len(qq), 3))
    for k in range(len(qq)):
        d.qpos[:] = qq[k]; mujoco.mj_forward(m, d); P[k] = d.xpos[_wb] + d.xmat[_wb].reshape(3, 3) @ np.array([0, 0, -0.115])
    return P
pr, pf = palm_of(qr), palm_of(q)
d_raw = np.linalg.norm(pr - tg, axis=1) * 100; d_fix = np.linalg.norm(pf - tg, axis=1) * 100; d_own = np.linalg.norm(pr - go, axis=1) * 100; d_obj = np.linalg.norm(go - q[:, 38:41], axis=1) * 100
print(f"{os.path.basename(sys.argv[1])}: palm->target RAW p50 {np.median(d_raw):.1f} max {d_raw.max():.1f} cm | after grip-IK p50 {np.median(d_fix):.1f} max {d_fix.max():.1f} | palm->model-own-object p50 {np.median(d_own):.1f} | model-own object -> designed object p50 {np.median(d_obj):.1f} max {d_obj.max():.1f}")
fig, ax = plt.subplots(figsize=(9, 3.2)); t = np.arange(T) / 30
ax.plot(t, d_raw, "b", label="palm(model raw) -> target on designed box"); ax.plot(t, d_own, "g", label="palm(model raw) -> model-own box centre"); ax.plot(t, d_obj, "k--", label="model-own box -> designed box"); ax.plot(t, d_fix, "r", label="palm after grip-IK -> target")
for a in range(29, T, 30): ax.axvline(a / 30, color="gray", lw=0.5)
ax.set_xlabel("s"); ax.set_ylabel("cm"); ax.set_title(os.path.basename(sys.argv[1])[:60]); ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(out + "_dist.png", dpi=110)
W, H = 640, 480
m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W); m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
r = mujoco.Renderer(m, H, W, max_geom=4000); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 1.9, 150.0, -8.0
def sphere(scn, p, rad, rgba):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0.]), np.asarray(p, float), np.eye(3).flatten(), np.asarray(rgba, np.float32)); scn.ngeom += 1
def line(scn, a, b, rad, rgba):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, np.asarray(a, float), np.asarray(b, float)); scn.ngeom += 1
wr = imageio.get_writer(out + ".mp4", fps=30, codec="libx264", output_params=["-crf", "22"], macro_block_size=1)
for k in range(T):
    frames = []
    for qq, palm, dist, tag in ((qr, pr, d_raw, "MODEL RAW (no IK)"), (q, pf, d_fix, "after grip-IK")):
        d.qpos[:] = qq[k]; mujoco.mj_forward(m, d); cam.lookat[:] = 0.5 * (palm[k] + tg[k]); r.update_scene(d, camera=cam)
        sphere(r.scene, palm[k], 0.03, [0.15, 0.4, 1.0, 1.0]); sphere(r.scene, tg[k], 0.03, [1.0, 0.1, 0.1, 1.0]); line(r.scene, palm[k], tg[k], 0.008, [1.0, 0.9, 0.2, 1.0])
        if tag.startswith("MODEL"): sphere(r.scene, go[k], 0.035, [0.1, 0.9, 0.2, 0.55])
        frames.append(stamp(r.render(), [f"{tag}   t {k}/{T-1}", f"BLUE palm point   RED target on designed box   {'GREEN model-own box centre' if tag.startswith('MODEL') else ''}", f"palm -> target: {dist[k]:5.1f} cm" + (f"    palm -> own box: {d_own[k]:5.1f} cm    own box -> designed: {d_obj[k]:5.1f} cm" if tag.startswith("MODEL") else "")]))
    wr.append_data(np.hstack(frames))
wr.close(); print("wrote", out + ".mp4")
