"""Render the object's actual sample points -- both the uniform-by-area ones and the
grip-focused extra ones -- directly in the MuJoCo scene, moving with the object.

Built to answer one question: the grip-focused sampling (find_grip_point +
weighted_surface_sampling in src/utils.py) barely moved floorlamp's hand-to-object
distance. Is the grip point actually landing where the hand grips, or somewhere else?
Are the extra points actually clustering there, or spread out? A table of numbers can't
show that; this can.

    python scripts/render_samples.py --object floorlamp --seq sub10_floorlamp_000 \
        --grip-count 100 --grip-sigma 0.08 --out samples.mp4

Colors:
    yellow   base uniform-by-area samples (object_sample_count)
    magenta  grip-focused extra samples (grip_sample_count)
    green    the computed grip point itself (bigger)
    red      human wrist position this frame (whichever hand is closer to the object)
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src")]

SCENE = """
<mujoco model="samples">
  <compiler meshdir="{meshdir}"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.15 0.15 0.15" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <quality shadowsize="4096" offsamples="8"/>
  </visual>
  <asset>
    <texture name="tex" type="2d" builtin="checker" width="512" height="512"
             rgb1=".2 .3 .4" rgb2=".1 .15 .2"/>
    <material name="grid" texture="tex" texrepeat="1 1" texuniform="true"
              reflectance="0.4" shininess="0.01" specular="0.1"/>
    <mesh name="object" file="{mesh}" scale="1 1 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="10 10 0.1" material="grid" condim="1"/>
    <light pos="0 0 4" dir="0 0 -1" directional="true" castshadow="true"/>
    <light name="sun" pos="2 -2 5" dir="-0.3 0.3 -1" directional="true"
           diffuse="0.7 0.7 0.7" castshadow="true"/>
    <body name="object">
      <freejoint/>
      <geom type="mesh" mesh="object" rgba="0.75 0.8 0.88 0.28"/>
    </body>
  </worldbody>
</mujoco>
"""

_FONT = None


def font(size):
    global _FONT
    if _FONT is None or _FONT.size != size:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            if os.path.exists(p):
                _FONT = ImageFont.truetype(p, size)
                return _FONT
        _FONT = ImageFont.load_default()
    return _FONT


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        np.asarray(pos, np.float64), np.eye(3).flatten(),
                        np.array(rgba, np.float32))
    scn.ngeom += 1


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--grip-count", type=int, default=100)
    ap.add_argument("--grip-sigma", type=float, default=0.08)
    ap.add_argument("--base-count", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--zoom", action="store_true", help="follow the grip point closely")
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)

    cwd = os.getcwd()
    os.chdir(PKG)
    from utils import (  # noqa: E402
        find_grip_point, load_intermimic_data, weighted_surface_sampling,
    )
    from config_types.data_type import DEMO_JOINTS_REGISTRY  # noqa: E402

    demo_joints = DEMO_JOINTS_REGISTRY["smplh"]
    human, pose = load_intermimic_data(os.path.join(ROOT, "data/omomo_source", f"{args.seq}.pt"))
    human, pose = np.asarray(human), np.asarray(pose)

    mesh_path = os.path.join(PKG, f"models/{args.object}/{args.object}.obj")
    obj_mesh = trimesh.load(mesh_path, force="mesh")

    base_pts, _ = trimesh.sample.sample_surface_even(obj_mesh, args.base_count, seed=42)
    base_pts = np.asarray(base_pts)

    grip_point = find_grip_point(obj_mesh, human, pose, demo_joints)
    grip_pts = np.zeros((0, 3))
    if grip_point is not None and args.grip_count > 0:
        sigma2 = args.grip_sigma ** 2
        grip_pts = weighted_surface_sampling(
            obj_mesh, args.grip_count,
            lambda c: float(np.exp(-np.sum((c - grip_point) ** 2) / (2 * sigma2))),
            seed=42,
        )
    print(f"grip point (raw local frame): {grip_point}")
    print(f"base samples: {len(base_pts)}   grip-focused samples: {len(grip_pts)}")

    # which wrist is the grip -- whichever's raw local-frame distance to grip_point is
    # smaller, on average. Only used to color the right joint red for reference.
    lw, rw = demo_joints.index("L_Wrist"), demo_joints.index("R_Wrist")

    os.chdir(cwd)
    model = mujoco.MjModel.from_xml_string(SCENE.format(
        meshdir=os.path.join(PKG, f"models/{args.object}"), mesh=f"{args.object}.obj"))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=2000)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = (0.9, -8.0, 130.0) if args.zoom else (2.6, -12.0, 130.0)

    with imageio.get_writer(args.out, fps=30, macro_block_size=1) as w:
        for t in range(len(human)):
            data.qpos[0:3] = pose[t, 4:7]
            data.qpos[3:7] = pose[t, 0:4]
            mujoco.mj_forward(model, data)

            Rm = quat_to_mat(pose[t, 0:4])
            p = pose[t, 4:7]
            if grip_point is not None:
                cam.lookat[:] = Rm @ grip_point + p if args.zoom else p
            else:
                cam.lookat[:] = p

            renderer.update_scene(data, camera=cam)
            scn = renderer.scene
            for pt in base_pts:
                add_sphere(scn, Rm @ pt + p, 0.006, (0.95, 0.85, 0.15, 1.0))
            for pt in grip_pts:
                add_sphere(scn, Rm @ pt + p, 0.007, (0.95, 0.15, 0.85, 1.0))
            if grip_point is not None:
                add_sphere(scn, Rm @ grip_point + p, 0.028, (0.15, 0.95, 0.95, 1.0))
            grip_side = lw if np.linalg.norm(human[t, lw] - (Rm @ grip_point + p if grip_point is not None else 0)) < \
                np.linalg.norm(human[t, rw] - (Rm @ grip_point + p if grip_point is not None else 0)) else rw
            add_sphere(scn, human[t, grip_side], 0.02, (0.95, 0.15, 0.15, 1.0))

            img = renderer.render()
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im, "RGBA")
            f = font(max(13, im.width // 44))
            lines = [f"frame {t}", f"base samples: {len(base_pts)} (yellow)",
                     f"grip-focused: {len(grip_pts)} (magenta)", "grip point (green)",
                     "human wrist, closer hand (red)"]
            y = 6
            for text in lines:
                box = dr.textbbox((0, 0), text, font=f)
                dr.rectangle((6, y, 12 + box[2] - box[0], y + box[3] - box[1] + 8), fill=(0, 0, 0, 150))
                dr.text((9, y + 2), text, font=f, fill=(255, 255, 255))
                y += box[3] - box[1] + 10
            w.append_data(np.asarray(im))

    print(f"{len(human)} frames -> {args.out}")


if __name__ == "__main__":
    main()
