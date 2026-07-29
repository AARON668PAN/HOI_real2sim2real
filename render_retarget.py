"""Render a retargeted G1 trajectory (robot + object) to mp4 with MuJoCo.

The retargeting output's qpos is already in MuJoCo order and matches the
auto-generated `g1_29dof_w_<object>.xml` model's nq exactly, so playback is just
`data.qpos[:] = qpos[t]` + `mj_forward`. No physics is stepped -- this is a
kinematic replay of the reference, which is what the retargeter produced.

NOTE on layout: the RAW retargeting output uses MuJoCo's freejoint convention
  [x, y, z, qw, qx, qy, qz, ...]
while the published OmniRetarget_Dataset README documents
  [qw, qx, qy, qz, x, y, z, ...]
i.e. the two are swapped. Files from the HF dataset need reordering before they
can be fed to MuJoCo; pass --published for that.

Usage:
  python render_retarget.py --npz <file.npz> --model <mjcf.xml> --out out.mp4
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless

import imageio.v2 as imageio
import mujoco
import numpy as np


def reorder_published_to_mujoco(q: np.ndarray) -> np.ndarray:
    """[qw,qx,qy,qz,x,y,z | joints | obj(quat,pos)] -> MuJoCo [x,y,z,qw..| joints | obj(pos,quat)]"""
    out = q.copy()
    out[:, 0:3] = q[:, 4:7]
    out[:, 3:7] = q[:, 0:4]
    if q.shape[1] >= 43:
        out[:, 36:39] = q[:, 40:43]
        out[:, 39:43] = q[:, 36:40]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--published", action="store_true",
                    help="input is from the HF dataset (needs field reordering)")
    ap.add_argument("--distance", type=float, default=3.5)
    ap.add_argument("--elevation", type=float, default=-15.0)
    ap.add_argument("--azimuth", type=float, default=135.0)
    args = ap.parse_args()

    d = np.load(args.npz)
    qpos, fps = d["qpos"], float(d["fps"])
    if args.published:
        qpos = reorder_published_to_mujoco(qpos)

    model = mujoco.MjModel.from_xml_path(args.model)
    if model.nq != qpos.shape[1]:
        raise SystemExit(f"model nq={model.nq} but qpos has {qpos.shape[1]} dims")
    # The MJCF's default offscreen framebuffer is smaller than our render size;
    # bump it here instead of editing the auto-generated model file.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = args.distance, args.elevation, args.azimuth

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with imageio.get_writer(args.out, fps=fps, macro_block_size=1) as w:
        for t in range(len(qpos)):
            data.qpos[:] = qpos[t]
            mujoco.mj_forward(model, data)
            cam.lookat[:] = data.qpos[:3]          # follow the robot's base
            renderer.update_scene(data, camera=cam)
            w.append_data(renderer.render())

    print(f"{len(qpos)} frames @ {fps:g}fps -> {args.out}")


if __name__ == "__main__":
    main()
