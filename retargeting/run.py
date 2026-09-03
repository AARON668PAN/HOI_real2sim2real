"""Retargeting entry: loader yields human joints, solver yields robot qpos.

Usage (cwd = HOID/):

    MUJOCO_GL=disable python -m retargeting.run --bvh <path.bvh> [...]

Writes to data/processed/v1/bones/ by default.
"""
import argparse
import os
import time
from types import SimpleNamespace

import numpy as np

from .configs import MotionDataConfig, RobotConfig
from .configs.retargeter import ObjectHeightConfig, RetargeterConfig
from .loaders.bones import load as load_bvh
from .pipeline import (_compute_q_init_base, build_retargeter_kwargs_from_config,
                       create_task_constants, prepare_scene, setup_object_data)
from .utils.solver import InteractionMeshRetargeter

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(HOID, "data/processed/v1/bones")


def retarget_joints(J, scale, dest_res_path, mc, c, tc, hand_frame_z=None):
    """Human [T,22,3] + scale -> robot npz.

    hand_frame_z: move the `*_hand_contact` tracking bodies along the wrist
    frame's z (default -0.058 = hand base in the XML; -0.115 = palm centre,
    the fakebox PALM_OFF). Runtime edit of the MjModel, no asset change.
    """
    lp, lpd, ourdf = setup_object_data("object_interaction", c, None,
                                       scale, tc, augmentation=False)
    # Dummy object far away; skip the 40 cm rest-height warp (no real pickup).
    rcfg = RetargeterConfig(object_height=ObjectHeightConfig(z_min=None))
    kw = build_retargeter_kwargs_from_config(rcfg, c, ourdf, "object_interaction")
    rt = InteractionMeshRetargeter(**kw)
    if hand_frame_z is not None:
        import mujoco
        for side in ("left", "right"):
            bid = mujoco.mj_name2id(rt.robot_model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_contact")
            rt.robot_model.body_pos[bid, 2] = hand_frame_z
    dummy = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 8.0, 8.0, 0.5]), (len(J), 1))
    scene = prepare_scene(J, dummy, rt, mc, rcfg, scale=scale)
    qi = _compute_q_init_base(
        "object_interaction", "smplx", scene.human, scene.object_poses_raw, c, rt)
    rt.retarget_motion(
        human_joint_motions=scene.human,
        object_poses=scene.object_poses,
        object_poses_augmented=scene.object_poses_augmented,
        object_points_local_demo=lpd, object_points_local=lp,
        foot_sticking_sequences=scene.foot_sticking, q_a_init=qi,
        q_nominal_list=None, original=True, dest_res_path=dest_res_path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", action="append", required=True)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")
    rc = RobotConfig(robot_type="hu_d04")
    mc = MotionDataConfig(data_format="smplx", robot_type="hu_d04")
    tc = SimpleNamespace(object_name="largebox", object_dir=None, object_sample_count=300,
                         ground_range=(-3.0, 3.0), ground_size=8)
    c = create_task_constants(rc, mc, tc, "object_interaction")

    for path in args.bvh:
        t0 = time.time()
        out = os.path.join(out_dir, os.path.basename(path).replace(".bvh", "") + ".npz")
        if os.path.exists(out):
            print(f"  skip {os.path.basename(path)}")
            continue
        J, scale = load_bvh(path)
        retarget_joints(J, scale, out, mc, c, tc)
        print(f"  -> {out}  ({time.time()-t0:.0f}s)", flush=True)
    print("PILOT DONE")


if __name__ == "__main__":
    main()
