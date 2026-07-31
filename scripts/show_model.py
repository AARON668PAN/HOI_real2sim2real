"""Hold a model at a fixed pose in the MuJoCo viewer, with no physics.

`python -m mujoco.viewer` steps the simulation, so a floating-base humanoid collapses
the moment you open it. This pins qpos every frame and only runs mj_forward, which is
what you want for inspecting geometry, joint frames and the default pose.

  python scripts/show_model.py --model <mjcf.xml>              # zero pose, held in the air
  python scripts/show_model.py --model <mjcf.xml> --on-ground  # dropped so the feet touch
  python scripts/show_model.py --model <mjcf.xml> --joint left_wrist_roll_joint --angle 0.4

Keys: the viewer's own bindings all work -- Tab for the panels, and the Group section
under Rendering toggles geom groups (collision geometry lives in group 3 here).
"""

import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import numpy as np


def lowest_point(model, data):
    """World z of the lowest mesh vertex, so the model can be set down on the floor."""
    lo = np.inf
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        v0, nv = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        verts = model.mesh_vert[v0:v0 + nv].reshape(-1, 3)
        world = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        lo = min(lo, world[:, 2].min())
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--on-ground", action="store_true",
                    help="drop the model so its lowest point rests at z=0")
    ap.add_argument("--joint", action="append", default=[],
                    help="joint to set away from zero (repeatable, pairs with --angle)")
    ap.add_argument("--angle", action="append", type=float, default=[])
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)

    data.qpos[:] = 0
    if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        data.qpos[3] = 1.0  # unit quaternion; a zeroed one is not a valid rotation
    for name, angle in zip(args.joint, args.angle):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise SystemExit(f"no joint named {name}")
        data.qpos[model.jnt_qposadr[jid]] = angle
    mujoco.mj_forward(model, data)

    if args.on_ground and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        data.qpos[2] -= lowest_point(model, data)
        mujoco.mj_forward(model, data)

    held = data.qpos.copy()
    print(f"{os.path.basename(args.model)}  nq={model.nq}  nbody={model.nbody}  "
          f"held at {'ground level' if args.on_ground else 'the model default'}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -10.0
        viewer.cam.azimuth = 135.0
        viewer.cam.lookat[:] = [held[0], held[1], 0.8]
        while viewer.is_running():
            data.qpos[:] = held          # re-pin every frame: nothing may drift or fall
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
