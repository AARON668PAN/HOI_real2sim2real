"""BONES virtual-object smoke test: solved robot qpos + rigid palm-mounted
fake box (the onehand_fakebox recipe, HOID imports) -> box written into the
object slot -> rendered with the fakebox scene.

    python draft_scripts/bones_smoke.py <v1_npz> [--side right] [--size 0.16]
"""
import argparse
import ctypes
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
from scipy.spatial.transform import Rotation  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

from HOI.utils.fk import ForwardKinematics  # noqa: E402
from HOI.utils.paths import URDF            # noqa: E402
from sample_fixab import stamp              # noqa: E402

# Palm CENTER, not the hand base: the hand mesh spans z -0.156..-0.06 in
# the wrist frame, so -0.058 sat right at the wrist joint (looked wrong).
OFF = torch.tensor([0.0, 0.0, -0.115])
XML = os.path.join(HOID, "retargeting/models/hu_d04/hu_d04_31dof_w_fakebox1h.xml")
OUT = os.path.join(HOID, "draft_scripts/bones_vis")
W, H, FPS = 480, 360, 30


VARIANTS = {                       # boxify_v10 taxonomy (bigbox dropped: too big)
    "cube": (0.08, 0.08, 0.08),
    "bar": (0.26, 0.06, 0.05),
}


def mount_box(qpos, side="right", size=0.16):
    hb = 31 if side == "right" else 24
    palm_sign = 1.0 if side == "right" else -1.0
    fk = ForwardKinematics(URDF)
    with torch.no_grad():
        pos, rot = fk.from_qpos(torch.as_tensor(qpos[:, :45], dtype=torch.float32))
    p_hc = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy().astype(float)
    R_hc = rot[:, hb].numpy().astype(float)
    yaw = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]
    fwd = (np.cos(yaw) * (p_hc[:, 0] - qpos[:, 0])
           + np.sin(yaw) * (p_hc[:, 1] - qpos[:, 1]))
    a0 = int(np.argmax(fwd))
    n_w = R_hc[a0] @ np.array([0.0, palm_sign, 0.0])
    # Grasp-conform orientation: the box LONG axis lies along the knuckle
    # line (hand local x, levelled) so a bar rests ACROSS the palm like a
    # carried stick; the palm presses on the y face. The old construction
    # pointed the long axis out of the palm sideways -- ungraspable.
    x_h = R_hc[a0] @ np.array([1.0, 0.0, 0.0])
    xb = x_h - x_h[2] * np.array([0.0, 0.0, 1.0])
    xb /= np.linalg.norm(xb) + 1e-9
    yb = -n_w - np.dot(-n_w, xb) * xb
    yb /= np.linalg.norm(yb) + 1e-9
    zb = np.cross(xb, yb)
    R_box0 = np.stack([xb, yb, zb], axis=1)
    R_rel = R_hc[a0].T @ R_box0
    sy = size[1] if hasattr(size, "__len__") else size
    p_rel = R_hc[a0].T @ (n_w * (sy / 2 + 0.005))
    p_box = p_hc + np.einsum("tij,j->ti", R_hc, p_rel)
    R_box = R_hc @ R_rel
    q_box = Rotation.from_matrix(R_box).as_quat()[:, [3, 0, 1, 2]]
    out = qpos.copy()
    out[:, 38:41] = p_box
    out[:, 41:45] = q_box
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--side", default="right")
    ap.add_argument("--size", type=float, default=0.16)
    ap.add_argument("--variant", default=None, choices=sorted(VARIANTS))
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    qpos = np.asarray(z["qpos"], np.float64)
    dims = VARIANTS[args.variant] if args.variant else (args.size,) * 3
    q = mount_box(qpos, args.side, dims)
    m = mujoco.MjModel.from_xml_path(XML)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fitbox")
    if gid >= 0:
        m.geom_size[gid] = [dims[0] / 2, dims[1] / 2, dims[2] / 2]
    assert m.nq == q.shape[1], (m.nq, q.shape)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.2, 140.0, -12.0
    look = q[0, 0:3].copy()
    look[2] = 0.8
    os.makedirs(OUT, exist_ok=True)
    name = os.path.basename(args.npz)[:-4]
    vtag = args.variant or "cube016"
    path = os.path.join(OUT, f"smoke_{vtag}_{name}.mp4")
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        look[:2] += 0.08 * (q[t, 0:2] - look[:2])
        cam.lookat[:] = look
        r.update_scene(d, camera=cam)
        tag = args.variant or f"s={args.size}"
        w.append_data(stamp(r.render(), [f"BONES smoke: {tag} {dims} "
                                         f"{args.side}", f"t {t}/{len(q)-1}"]))
    w.close()
    r.close()
    print(f"[smoke] wrote {path}")


if __name__ == "__main__":
    main()
