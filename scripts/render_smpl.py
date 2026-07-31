"""Render the OMOMO human skeleton with its object, to see what actually touches what.

The retargeting maps SMPL-H's `L_Wrist` onto the robot's hand frame, so the robot's palm
centre lands where the human's *wrist joint* was -- while a person pushing a box does it
with the palm, 5-10 cm further out. That gap is why `preprocess_omomo.py` drops 51 source
sequences as uncontacted. The data carries all 15 finger joints per hand, so the question
is answerable directly: draw the skeleton, colour the wrist apart from the fingers, and
look.

    python scripts/render_smpl.py --seq sub10_largebox_001 --out out.mp4

Joints come out of the `.pt` unscaled -- this is the human as captured, not the retarget
target, so no smpl_scale is applied.
"""

import argparse
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")

# The joint order this dataset uses, from config_types/data_type.py.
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

SCENE = """
<mujoco model="omomo_human">
  <compiler meshdir="{meshdir}"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0.9 0.9 0.9"/>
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
      <geom type="mesh" mesh="object" rgba="0.75 0.8 0.88 0.55"/>
    </body>
  </worldbody>
</mujoco>
"""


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="e.g. sub10_largebox_001")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=os.path.join(ROOT, "data/omomo_source"))
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--distance", type=float, default=3.2)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--zoom-hands", action="store_true",
                    help="frame the hands instead of the whole body")
    args = ap.parse_args()

    sys.path.insert(0, PKG)
    sys.path.insert(0, os.path.join(PKG, "src"))
    cwd = os.getcwd()
    os.chdir(PKG)  # load_intermimic_data resolves nothing, but height_dict does
    from utils import load_intermimic_data  # noqa: E402
    human, obj = load_intermimic_data(os.path.join(args.src, f"{args.seq}.pt"))
    os.chdir(cwd)
    human = np.asarray(human)

    name = args.seq.split("_")[1]
    mesh_dir = os.path.join(PKG, "models", name)
    model = mujoco.MjModel.from_xml_string(
        SCENE.format(meshdir=mesh_dir, mesh=f"{name}.obj")
    )
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=3000)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = args.distance, args.elevation, args.azimuth

    idx = {n: i for i, n in enumerate(JOINTS)}
    fps = 30.0
    with imageio.get_writer(args.out, fps=fps, macro_block_size=1) as w:
        for t in range(len(human)):
            # object_poses arrive as [qw,qx,qy,qz,x,y,z]; a freejoint wants pos first.
            data.qpos[0:3] = obj[t, 4:7]
            data.qpos[3:7] = obj[t, 0:4]
            mujoco.mj_forward(model, data)

            j = human[t]
            cam.lookat[:] = (j[idx["L_Wrist"]] + j[idx["R_Wrist"]]) / 2 if args.zoom_hands \
                else j[idx["Pelvis"]]
            renderer.update_scene(data, camera=cam)
            scn = renderer.scene

            for a, b in BONES:
                if a not in idx or b not in idx:
                    continue
                fine = FINGERS.search(a) or FINGERS.search(b)
                add_capsule(scn, j[idx[a]], j[idx[b]],
                            0.008 if fine else 0.018,
                            (0.95, 0.75, 0.2, 1) if fine else (0.85, 0.87, 0.9, 1))
            for n, i in idx.items():
                if n.endswith("_Wrist"):
                    add_sphere(scn, j[i], 0.028, (0.95, 0.2, 0.2, 1))      # wrist: red
                elif FINGERS.search(n):
                    add_sphere(scn, j[i], 0.010, (1.0, 0.85, 0.3, 1))      # fingers: yellow
                else:
                    add_sphere(scn, j[i], 0.020, (0.4, 0.65, 0.95, 1))     # body: blue
            w.append_data(renderer.render())

    print(f"{len(human)} frames @ {fps:g}fps -> {args.out}")
    print("red = wrist joint (what retargeting targets), yellow = fingers, blue = body")


if __name__ == "__main__":
    main()
