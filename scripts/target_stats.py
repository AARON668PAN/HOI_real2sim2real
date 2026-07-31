"""Per-joint residual stats for the 15 mapped points -- the numeric companion to
render_targets.py. Same target computation, no rendering.

    python scripts/target_stats.py --npz <retargeted>.npz --object floorlamp --seq sub10_floorlamp_000
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--seq", required=True)
    args = ap.parse_args()
    args.npz = os.path.abspath(args.npz)
    os.chdir(PKG)

    from types import SimpleNamespace
    from config_types.robot import RobotConfig
    from config_types.retargeter import RetargeterConfig
    from config_types.data_type import MotionDataConfig
    from examples.robot_retarget import build_retargeter_kwargs_from_config, create_task_constants
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from render_targets import build_targets  # noqa: E402 -- reuse, don't duplicate

    robot_cfg = RobotConfig(robot_type="hu_d04")
    motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=args.object, object_dir=None)
    constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")
    object_urdf = os.path.join(PKG, f"models/{args.object}/{args.object}.urdf")
    kwargs = build_retargeter_kwargs_from_config(RetargeterConfig(), constants, object_urdf,
                                                 "object_interaction")
    retargeter = InteractionMeshRetargeter(**kwargs)
    targets, keys, scale = build_targets(args.seq, args.object, retargeter)

    model = retargeter.robot_model
    data = mujoco.MjData(model)
    body_ids = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
               for k, link in retargeter.laplacian_match_links.items()}
    qpos = np.load(args.npz)["qpos"]
    n = min(len(qpos), len(targets))

    resid = {k: [] for k in keys}
    for t in range(n):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        for i, k in enumerate(keys):
            if k in body_ids:
                resid[k].append(np.linalg.norm(data.xpos[body_ids[k]] - targets[t, i]))

    print(f"{args.object} / {args.seq}  (scale {scale:.4f}, {n} frames)")
    print(f"{'joint':12s} {'link':26s} {'median cm':>10s} {'max cm':>8s}")
    for k in keys:
        r = np.asarray(resid[k]) * 100
        print(f"{k:12s} {retargeter.laplacian_match_links[k]:26s} {np.median(r):9.2f} {r.max():7.2f}")


if __name__ == "__main__":
    main()
