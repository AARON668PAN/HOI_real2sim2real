"""Draw where the head camera is bolted on, so the mount can be checked by eye.

`hu_d04_31dof.urdf` defines no camera link, so the numbers in `aim_head` come from the
official `loco_mani_env_cfg.py` TiledCameraCfg instead: offset (0.07453, 0.04711, 0.11500) m
on `head_pitch_link`, with a quaternion that pre-tilts the optical axis 30 deg down. This
renders that: a marker at the optical centre, the optical axis, and the d435's
54.2 x 42.0 deg frustum (computed from fx = fy = 625.23, so slightly tighter than the
54.7 x 42.4 quoted from the datasheet), from several angles and at several head poses.

The red marker sits 4.7 cm off the head's centreline because the real camera does -- the
blue marker is its mirror, drawn only so that can be judged rather than guessed.

    python scripts/show_camera_mount.py --out figures/fov/mount.png
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import aim_head as ah
from render_traj import add_sphere, font

HFOV = 2 * ah.HFOV_HALF
VFOV = 2 * ah.VFOV_HALF
RAY = 0.9          # how far to draw the axis and the frustum edges, metres


def add_line(scn, a, b, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.asarray(a, np.float64), np.asarray(b, np.float64))
    scn.ngeom += 1


def draw(renderer, model, data, cam_body, scene_cam):
    renderer.update_scene(data, camera=scene_cam)
    eye, Rc = ah.camera_frame(model, data, cam_body)
    # ROS convention: +x image-right, +y image-DOWN, +z optical axis.
    fwd, left, up = Rc[:, 2], -Rc[:, 0], -Rc[:, 1]

    # The mirror of the official position (see the module docstring).
    R_link = data.xmat[cam_body].reshape(3, 3)
    mirror = data.xpos[cam_body] + R_link @ (ah.CAM_OFFSET * np.array([1.0, -1.0, 1.0]))
    add_sphere(renderer.scene, mirror, 0.014, (0.16, 0.47, 0.84, 0.85))

    # the link origin, for scale: the offset is measured from it
    add_sphere(renderer.scene, data.xpos[cam_body], 0.010, (0.55, 0.55, 0.58, 0.9))
    add_line(renderer.scene, data.xpos[cam_body], eye, 0.004, (0.55, 0.55, 0.58, 0.9))
    # the optical centre and axis
    add_sphere(renderer.scene, eye, 0.016, (0.92, 0.26, 0.21, 1.0))
    add_line(renderer.scene, eye, eye + fwd * RAY, 0.005, (0.92, 0.26, 0.21, 0.95))
    # the frustum: four corner rays at the half-angles, and the rectangle they cut
    th, tv = np.tan(np.radians(HFOV / 2)), np.tan(np.radians(VFOV / 2))
    corners = [eye + RAY * (fwd + sh * th * left + sv * tv * up)
               for sh, sv in ((+1, +1), (-1, +1), (-1, -1), (+1, -1))]
    for c in corners:
        add_line(renderer.scene, eye, c, 0.0025, (0.11, 0.69, 0.48, 0.85))
    for i in range(4):
        add_line(renderer.scene, corners[i], corners[(i + 1) % 4], 0.0025,
                 (0.11, 0.69, 0.48, 0.85))
    return renderer.render()


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    f = font(max(13, im.width // 34))
    box = dr.textbbox((0, 0), text, font=f)
    dr.rectangle((6, 6, 12 + box[2] - box[0], 14 + box[3] - box[1]), fill=(0, 0, 0, 160))
    dr.text((9, 8), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/fov/mount.png")
    ap.add_argument("--object", default="smallbox")
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=560)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(
        f"{ah.PKG}/models/hu_d04/hu_d04_31dof_w_{args.object}.xml")
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=3000)
    cam_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ah.CAM_LINK)
    pa = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                             "head_pitch_joint")]
    ya = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                             "head_yaw_joint")]

    scene_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(scene_cam)

    tiles = []
    # (distance, elevation, azimuth, lookat_z, head yaw/pitch in deg, caption)
    shots = [
        (0.46, 0, 180, 1.62, (0, 0), "HEAD ON  ·  red = official, blue = its mirror"),
        (0.95, 78, 180, 1.62, (0, 0), "FROM ABOVE  ·  red sits 4.7 cm off the centreline"),
        (0.50, 6, 235, 1.62, (0, 0), "from the side  ·  axis pre-tilted 30 deg down"),
        (2.4, -12, 150, 1.20, (0, 0), "whole robot  ·  camera 1.70 m, axis 30 deg down"),
        (2.4, -12, 150, 1.20, (0, 45), "head nodded to its +45 deg limit"),
        (1.6, -30, 150, 1.10, (0, 45), "from below  ·  the cone at full nod"),
    ]
    for dist, elev, azim, lz, (hy, hp), cap in shots:
        data.qpos[:] = model.qpos0
        data.qpos[ya] = np.radians(hy)
        data.qpos[pa] = np.radians(hp)
        mujoco.mj_forward(model, data)
        scene_cam.distance, scene_cam.elevation, scene_cam.azimuth = dist, elev, azim
        scene_cam.lookat[:] = [data.qpos[0], data.qpos[1], lz]
        tiles.append(label(draw(renderer, model, data, cam_body, scene_cam), cap))

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    h, w, _ = tiles[0].shape
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = t

    eye_link = data.xpos[cam_body]
    out = args.out if os.path.isabs(args.out) else os.path.join(ah.ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(sheet).save(out)
    print(f"-> {out}")
    print(f"   CAM_LINK   = {ah.CAM_LINK}  (link origin at z = {eye_link[2]:.3f} m, zero pose)")
    print(f"   CAM_OFFSET = {ah.CAM_OFFSET}  -> optical centre z = "
          f"{(eye_link + ah.CAM_OFFSET)[2]:.3f} m")
    print(f"   红球 = 官方光心, 蓝球 = 它的镜像(y 取负), 红线 = 光轴,")
    print(f"   绿框 = {HFOV:.2f} x {VFOV:.2f} deg 视锥, 灰球 = link 原点")


if __name__ == "__main__":
    main()
