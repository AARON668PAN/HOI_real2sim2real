"""Render OMOMO human skeleton for sub10_largebox_100, same camera as robot clips.

Outputs under experiments/drafts/omomo_retarget/:
  render_100_human.mp4           whole body, azim 200 / elev -8
  render_100_human_hands.mp4     wrists framed (red = L/R_Wrist)
  render_100_human_vs_noext.mp4  human | robot noext, frame numbers
"""
import os
import sys
import re

os.environ["MUJOCO_GL"] = "glfw"

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
from retargeting.utils.mesh_utils import load_intermimic_data  # noqa: E402

OUT = os.path.join(HOID, "experiments/drafts/omomo_retarget")
PT = os.path.join(HOID, "data/raw/omomo/sub10_largebox_100.pt")
MESHDIR = os.path.join(HOID, "retargeting/models/largebox")
ROBOT_XML = os.path.join(HOID, "retargeting/models/hu_d04/hu_d04_31dof_w_largebox.xml")
ROBOT_NPZ = os.path.join(OUT, "sub10_largebox_100__noext.npz")

JOINTS = [
    "Pelvis", "L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe",
    "Torso", "Spine", "Chest", "Neck", "Head",
    "L_Thorax", "L_Shoulder", "L_Elbow", "L_Wrist",
    "L_Index1", "L_Index2", "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3",
    "L_Pinky1", "L_Pinky2", "L_Pinky3", "L_Ring1", "L_Ring2", "L_Ring3",
    "L_Thumb1", "L_Thumb2", "L_Thumb3",
    "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist",
    "R_Index1", "R_Index2", "R_Index3", "R_Middle1", "R_Middle2", "R_Middle3",
    "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
]
BONES = (
    [("Pelvis", "L_Hip"), ("L_Hip", "L_Knee"), ("L_Knee", "L_Ankle"), ("L_Ankle", "L_Toe"),
     ("Pelvis", "R_Hip"), ("R_Hip", "R_Knee"), ("R_Knee", "R_Ankle"), ("R_Ankle", "R_Toe"),
     ("Pelvis", "Torso"), ("Torso", "Spine"), ("Spine", "Chest"), ("Chest", "Neck"),
     ("Neck", "Head"),
     ("Chest", "L_Thorax"), ("L_Thorax", "L_Shoulder"), ("L_Shoulder", "L_Elbow"),
     ("L_Elbow", "L_Wrist"),
     ("Chest", "R_Thorax"), ("R_Thorax", "R_Shoulder"), ("R_Shoulder", "R_Elbow"),
     ("R_Elbow", "R_Wrist")]
    + [(f"{s}_Wrist", f"{s}_{f}1") for s in "LR" for f in ("Index", "Middle", "Pinky", "Ring", "Thumb")]
    + [(f"{s}_{f}{i}", f"{s}_{f}{i+1}") for s in "LR"
       for f in ("Index", "Middle", "Pinky", "Ring", "Thumb") for i in (1, 2)]
)
FINGERS = re.compile(r"Index|Middle|Pinky|Ring|Thumb")
IDX = {n: i for i, n in enumerate(JOINTS)}

SCENE = """
<mujoco model="omomo_human">
  <compiler meshdir="{meshdir}"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <asset>
    <texture name="tex" type="2d" builtin="checker" width="256" height="256"
             rgb1=".2 .3 .4" rgb2=".1 .15 .2"/>
    <material name="grid" texture="tex" texrepeat="1 1" texuniform="true"/>
    <mesh name="object" file="largebox.obj" scale="1 1 1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="10 10 0.1" material="grid"/>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <body name="object"><freejoint/><geom type="mesh" mesh="object" rgba="0.75 0.8 0.88 0.7"/></body>
  </worldbody>
</mujoco>
"""

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
except OSError:
    FONT = ImageFont.load_default()


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        pos.astype(np.float64), np.eye(3).flatten(), np.array(rgba, np.float32))
    scn.ngeom += 1


def add_capsule(scn, a, b, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         a.astype(np.float64), b.astype(np.float64))
    scn.ngeom += 1


def stamp(img, text, hot=False):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle((8, 8, 220, 40), fill=(160, 0, 0, 200) if hot else (0, 0, 0, 160))
    dr.text((16, 12), text, fill=(255, 220, 80) if hot else (255, 255, 255), font=FONT)
    return np.asarray(im)


def render_human(human, obj, path, azim, elev, dist, look_fn, W=640, H=480):
    model = mujoco.MjModel.from_xml_string(SCENE.format(meshdir=MESHDIR))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, H)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=H, width=W, max_geom=3000)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = dist, azim, elev
    look = look_fn(human[0]).astype(np.float64).copy()
    w = imageio.get_writer(path, fps=30, codec="libx264",
                           output_params=["-crf", "22", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    frames = []
    for t in range(len(human)):
        data.qpos[0:3] = obj[t, 4:7]
        data.qpos[3:7] = obj[t, 0:4]
        mujoco.mj_forward(model, data)
        tgt = look_fn(human[t]).astype(np.float64)
        look[:2] += 0.06 * (tgt[:2] - look[:2])
        look[2] = tgt[2]
        cam.lookat[:] = look
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        j = human[t]
        for a, b in BONES:
            fine = FINGERS.search(a) or FINGERS.search(b)
            add_capsule(scn, j[IDX[a]], j[IDX[b]], 0.008 if fine else 0.018,
                        (0.95, 0.75, 0.2, 1) if fine else (0.85, 0.87, 0.9, 1))
        for n, i in IDX.items():
            if n.endswith("_Wrist"):
                add_sphere(scn, j[i], 0.032, (0.95, 0.15, 0.15, 1))
            elif FINGERS.search(n):
                add_sphere(scn, j[i], 0.010, (1.0, 0.85, 0.3, 1))
            else:
                add_sphere(scn, j[i], 0.018, (0.4, 0.65, 0.95, 1))
        img = stamp(renderer.render(), f"HUMAN  f{t:03d}", hot=(t in (27, 28, 29)))
        w.append_data(img)
        frames.append(img)
    w.close()
    renderer.close()
    print("wrote", path, len(frames), "frames")
    return frames


def render_robot(qpos, path, azim, elev, dist, W=640, H=480):
    m = mujoco.MjModel.from_xml_path(ROBOT_XML)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = dist, azim, elev
    look = qpos[0, 0:3].astype(np.float64).copy()
    look[2] = 0.75
    w = imageio.get_writer(path, fps=30, codec="libx264",
                           output_params=["-crf", "22", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    frames = []
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        look[:2] += 0.06 * (qpos[t, 0:2] - look[:2])
        cam.lookat[:] = look
        r.update_scene(d, camera=cam)
        img = stamp(r.render(), f"ROBOT  f{t:03d}", hot=(t in (27, 28, 29)))
        w.append_data(img)
        frames.append(img)
    w.close()
    r.close()
    print("wrote", path, len(frames), "frames")
    return frames


def hstack_files(a_path, b_frames, path):
    ar = imageio.get_reader(a_path)
    n = len(b_frames)
    w = imageio.get_writer(path, fps=30, codec="libx264",
                           output_params=["-crf", "22", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    for i in range(n):
        fa = ar.get_data(min(i, n - 1))
        fb = b_frames[i]
        h = max(fa.shape[0], fb.shape[0])
        if fa.shape[0] < h:
            p = np.zeros((h, fa.shape[1], 3), np.uint8)
            p[:fa.shape[0]] = fa
            fa = p
        w.append_data(np.concatenate([fa, fb], axis=1))
    w.close()
    print("wrote", path)


def main():
    human, obj = load_intermimic_data(PT)
    human, obj = np.asarray(human), np.asarray(obj)
    qpos = np.load(ROBOT_NPZ)["qpos"]
    azim, elev, dist = 200.0, -8.0, 2.9
    r_body = render_robot(qpos, os.path.join(OUT, "render_100_noext_labeled.mp4"),
                          azim, elev, dist)
    hstack_files(os.path.join(OUT, "render_100_human.mp4"), r_body,
                 os.path.join(OUT, "render_100_human_vs_noext.mp4"))
    print("red spheres = human wrists; frames 27-29 highlighted (robot R-hand snap)")


if __name__ == "__main__":
    main()
