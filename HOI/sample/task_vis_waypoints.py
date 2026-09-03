"""Show WHICH frames are the given waypoints and where they are. Single panel, model RAW output (no IK, no blend):
yellow box = model-own object; ghost boxes = the GIVEN waypoint poses (one colour per waypoint, labelled with its frame);
grey line = the designed path between them; blue = palm point. When the current frame IS a waypoint frame the ghost turns
solid white and the header says so.   MUJOCO_GL=egl python HOI/sample/task_vis_waypoints.py <task_pass.npz> <out_prefix>"""
import ctypes, os, sys
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, mujoco, imageio.v2 as imageio
from PIL import Image
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, HOID); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoid_common import XML_DIR, stamp
z = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]; obj = str(z["obj"]); q, qr = z["q"], z["q_raw"]; T = len(q)
hs = int(z["hold_side"]) if "hold_side" in z.files else (0 if str(z["hold"]) == "left" else 1)   # GRIP_IK=0 runs store only the hold string
anchors = [int(a) for a in z["anchors"]] if "anchors" in z.files else sorted(set([0] + list(range(29, T, 30)) + [T - 1]))
m = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")); d = mujoco.MjData(m)
_wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{'left' if hs == 0 else 'right'}_wrist_roll_link")
# the object's box size from the model (first box geom of the free body)
_ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object") >= 0 else m.nbody - 1
size = None
for gi in range(m.ngeom):
    if m.geom_bodyid[gi] == _ob and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX: size = m.geom_size[gi].copy(); break
if size is None: size = np.array([0.04, 0.04, 0.04])
def quat2mat(wxyz):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(wxyz, float)); return R
def palm_of(qq):
    P = np.zeros((len(qq), 3))
    for k in range(len(qq)):
        d.qpos[:] = qq[k]; mujoco.mj_forward(m, d); P[k] = d.xpos[_wb] + d.xmat[_wb].reshape(3, 3) @ np.array([0, 0, -0.115])
    return P
pr = palm_of(qr)
wp_pos = q[anchors, 38:41]; wp_quat = q[anchors, 41:45]            # after blend the object AT the anchors == the given waypoint pose
own = qr[:, 38:41]
cols = [(1.0, 0.3, 0.3), (1.0, 0.6, 0.1), (0.2, 0.9, 0.3), (0.2, 0.6, 1.0), (0.8, 0.3, 1.0), (0.1, 0.9, 0.9)]
W, H = 800, 600
m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W); m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
r = mujoco.Renderer(m, H, W, max_geom=4000); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.0, 150.0, -10.0
def geom(scn, typ, size3, pos, mat9, rgba):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, typ, np.asarray(size3, float), np.asarray(pos, float), np.asarray(mat9, float), np.asarray(rgba, np.float32)); scn.ngeom += 1
def line(scn, a, b, rad, rgba):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, np.asarray(a, float), np.asarray(b, float)); scn.ngeom += 1
wr = imageio.get_writer(out + ".mp4", fps=30, codec="libx264", output_params=["-crf", "22"], macro_block_size=1); keep = {}
for k in range(T):
    d.qpos[:] = qr[k]; mujoco.mj_forward(m, d); cam.lookat[:] = wp_pos.mean(0); r.update_scene(d, camera=cam)
    for i in range(len(anchors) - 1): line(r.scene, wp_pos[i], wp_pos[i + 1], 0.004, [0.7, 0.7, 0.7, 0.8])
    now = None
    for i, a in enumerate(anchors):
        hot = abs(k - a) <= 1
        if hot: now = a
        c = cols[i % len(cols)]; geom(r.scene, mujoco.mjtGeom.mjGEOM_BOX, size * (1.08 if hot else 1.0), wp_pos[i], quat2mat(wp_quat[i]), [1, 1, 1, 0.95] if hot else [c[0], c[1], c[2], 0.35])
        geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], wp_pos[i], np.eye(3).flatten(), [c[0], c[1], c[2], 1.0])
    geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.025, 0, 0], pr[k], np.eye(3).flatten(), [0.15, 0.4, 1.0, 1.0])
    # distance of the model-own box to the NEAREST-IN-TIME waypoint, and of the palm to it
    j = int(np.argmin([abs(k - a) for a in anchors])); d_obj = np.linalg.norm(own[k] - wp_pos[j]) * 100; d_palm = np.linalg.norm(pr[k] - wp_pos[j]) * 100
    head = f"WAYPOINT FRAME {now}  (given: object pose imposed here)" if now is not None else f"t {k}/{T-1}   between waypoints (object generated)"
    lines = [head, "waypoint frames: " + ", ".join(str(a) for a in anchors) + "   ghost boxes = given poses, yellow = model-own box, blue = palm",
             f"model-own box -> waypoint@{anchors[j]}: {d_obj:4.1f} cm    palm -> waypoint@{anchors[j]}: {d_palm:4.1f} cm"]
    img = stamp(r.render(), lines); wr.append_data(img)
    if k in anchors: keep[k] = img
wr.close()
tiles = [Image.fromarray(keep[a]) for a in anchors if a in keep]
mont = Image.new("RGB", (W * len(tiles), H)); [mont.paste(t, (i * W, 0)) for i, t in enumerate(tiles)]; mont.save(out + "_waypoint_frames.png")
print("wrote", out + ".mp4", "and", out + "_waypoint_frames.png", "anchors", anchors)
