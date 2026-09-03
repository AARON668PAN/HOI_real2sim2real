"""Take one start-pose candidate (find_start_pose.py candidates.json), LEVEL the box
(world-axis-aligned, yaw = body yaw, position kept) and re-solve the holding arm so
the palm sits flush on the nearest box face (grip_ik_palm). Renders before/after
(front + side) and saves the new qpos for task_pass (TASK_START_QPOS).

    MUJOCO_GL=egl python HOI/sample/level_start_pose.py <candidates.json> <rank> <out_prefix>
      env  HAND=left  OBJ=fakebox_cube  ITERS=400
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
from HOI.utils.fk import ForwardKinematics, HAND_BODIES   # noqa: E402
from HOI.utils.paths import URDF                          # noqa: E402
from retargeting.utils.fakebox import PALM_OFF, VARIANTS  # noqa: E402
from grip_ik_render import grip_ik_palm                   # noqa: E402
from hoid_common import XML_DIR, stamp                   # noqa: E402

CJ, RANK, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
HAND = os.environ.get("HAND", "left")
OBJ = os.environ.get("OBJ", "fakebox_cube")
ITERS = int(os.environ.get("ITERS", "400"))
dims = VARIANTS[OBJ]
hs = 0 if HAND == "left" else 1

cand = json.load(open(CJ))[RANK]
q0 = np.asarray(cand["qpos"], float)
print(f"[level] #{RANK} {cand['name']} @ frame {cand['frame']}  waist {cand['waist_yaw']:.0f}/{cand['waist_roll']:.0f}/{cand['waist_pitch']:.0f}  box tilt {cand['box_tilt']:.0f} deg")

# 1) level the box: keep its position, rotation = yaw of the body only.
#    OPEN / FWD / UP (metres, body frame: +OPEN = away from the body on the holding
#    side, +FWD = forward, +UP = up) shift the box, and the arm follows through the IK
#    below -- the user (2026-09-03): "the arm is tucked in too much, open it outward".
yaw = Rot.from_quat(q0[[4, 5, 6, 3]]).as_euler("zyx")[0]
R_box = Rot.from_euler("z", yaw).as_matrix()
OPEN, FWD, UP = (float(os.environ.get(k, "0")) for k in ("OPEN", "FWD", "UP"))
side = 1.0 if hs == 0 else -1.0                       # +y_body is the body's left
shift = R_box @ np.array([FWD, side * OPEN, 0.0]) + np.array([0.0, 0.0, UP])
q1 = q0.copy()
q1[38:41] = q0[38:41] + shift
q1[41:45] = Rot.from_matrix(R_box).as_quat()[[3, 0, 1, 2]]
if np.any(shift != 0):
    print(f"[level] box shifted by open {OPEN:.2f} fwd {FWD:.2f} up {UP:.2f} m (body frame)")

# 2) re-solve the holding arm: palm flush on the OUTER face (the face on the holding
#    side, box between palm and body -- the grasp the clip has), palm normal pressing
#    inward. grip_ik_palm picks the face nearest the palm, which flips to the inner
#    face once the box is shifted outward, so the face is fixed explicitly here.
fk = ForwardKinematics(URDF)
ARM = list(range(17, 24)) if hs == 0 else list(range(24, 31))
hb = HAND_BODIES[hs]
face_dir = np.array([0.0, side, 0.0])                       # +y_box = body's left = outer face for the left hand
tgt_np = q1[38:41] + R_box @ (face_dir * (dims[1] / 2 + 0.005))
n_tgt_np = -(R_box @ face_dir)                             # palm normal must point at the box
tgt, n_tgt = torch.as_tensor(tgt_np, dtype=torch.float32), torch.as_tensor(n_tgt_np, dtype=torch.float32)
nvec = torch.tensor([0.0, -1.0 if hs == 0 else 1.0, 0.0])  # palm normal in the wrist frame
rp, rq = torch.as_tensor(q1[None, :3], dtype=torch.float32), torch.as_tensor(q1[None, 3:7], dtype=torch.float32)
base = torch.as_tensor(q1[None, 7:38], dtype=torch.float32)
idx = torch.tensor(ARM)
delta = torch.zeros(1, len(ARM), requires_grad=True)
opt = torch.optim.Adam([delta], lr=0.05)
for it in range(ITERS):
    qq = base.index_copy(1, idx, base[:, idx] + delta)
    pos, rot = fk(rp, rq, qq)
    palm_p = pos[0, hb] + rot[0, hb] @ PALM_OFF
    palm_n = rot[0, hb] @ nvec
    loss = ((palm_p - tgt) ** 2).sum() + 0.05 * (1.0 - (palm_n * n_tgt).sum()) + 0.02 * (delta ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
q2 = q1.copy()
q2[7:38] = base.index_copy(1, idx, base[:, idx] + delta.detach())[0].numpy()
targets = torch.zeros(1, 2, 3); targets[0, hs] = tgt

def palm_of(qq):
    with torch.no_grad():
        pos, rot = fk(torch.as_tensor(qq[None, :3], dtype=torch.float32), torch.as_tensor(qq[None, 3:7], dtype=torch.float32),
                      torch.as_tensor(qq[None, 7:38], dtype=torch.float32))
    hb = HAND_BODIES[hs]
    p = pos[0, hb] + rot[0, hb] @ PALM_OFF
    n = rot[0, hb] @ torch.tensor([0.0, -1.0 if hs == 0 else 1.0, 0.0])
    return p.numpy(), n.numpy()

tgt = targets[0, hs].numpy()
for tag, qq in (("original", q0), ("levelled box, old arm", q1), ("levelled + arm IK", q2)):
    p, n = palm_of(qq)
    Rb = Rot.from_quat(qq[[42, 43, 44, 41]]).as_matrix()
    tilt = float(np.degrees(np.arccos(np.abs(Rb[2, :]).max())))
    loc = Rb.T @ (p - qq[38:41])
    print(f"[level] {tag:24s} palm->face-centre {np.linalg.norm(p - tgt)*100:4.1f} cm   palm in box frame {np.round(loc*100,1)} cm   box tilt {tilt:.0f} deg")
dq = np.degrees(q2[7:38] - q0[7:38])
print(f"[level] arm joint change (deg): {np.round(dq[17:24] if hs == 0 else dq[24:31], 1)}")

np.savez(OUT + "_qpos.npz", qpos=q2, qpos_orig=q0, name=cand["name"], frame=cand["frame"], hold_side=hs, obj=OBJ)
json.dump(dict(name=cand["name"], frame=cand["frame"], hold=HAND, obj=OBJ, qpos=q2.tolist(), qpos_orig=q0.tolist()),
          open(OUT + "_qpos.json", "w"), indent=1)

# 3) render before / after, front + side, plus a close-up of the hand
m = mujoco.MjModel.from_xml_path(os.path.join(XML_DIR, f"hu_d04_31dof_w_{OBJ}.xml"))
d = mujoco.MjData(m)
W, H = 480, 480
m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
rows = []
for tag, qq in (("BEFORE (candidate as is)", q0), ("AFTER (box levelled + arm IK)", q2)):
    d.qpos[:] = qq
    mujoco.mj_forward(m, d)
    p, _ = palm_of(qq)
    views = []
    for az, dist, look in ((150.0, 2.2, [qq[0], qq[1], 0.9]), (90.0, 2.2, [qq[0], qq[1], 0.9]), (120.0, 0.6, list(qq[38:41]))):
        cam.distance, cam.azimuth, cam.elevation = dist, az, -8.0
        cam.lookat[:] = look
        r.update_scene(d, camera=cam)
        views.append(r.render())
    img = np.concatenate(views, axis=1)
    Rb = Rot.from_quat(qq[[42, 43, 44, 41]]).as_matrix()
    tilt = float(np.degrees(np.arccos(np.abs(Rb[2, :]).max())))
    img = stamp(img, [f"{tag}   {cand['name'][:50]} @ {cand['frame']}",
                      f"box tilt {tilt:.0f} deg   palm->face-centre {np.linalg.norm(p - tgt)*100:.1f} cm   (front | side | hand close-up)"])
    rows.append(img)
imageio.imwrite(OUT + ".png", np.concatenate(rows, axis=0))
print(f"[level] wrote {OUT}.png, {OUT}_qpos.npz/json")
