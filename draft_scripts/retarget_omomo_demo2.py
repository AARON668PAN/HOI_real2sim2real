"""OMOMO demo round 2: fade (stick-flip jumps) + lift50 (height-gated +50 cm).

warp_object_z / foot_ceiling copied from scripts/augment_grasp_height.py.
The lift uses the round-1 noext solve as nominal (foot ceiling = that solve's
foot height + 2 cm, so the robot cannot float). One-shot, lives in draft_scripts/.
"""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ.setdefault(f"{v}_NUM_THREADS", "1")
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

import mujoco                                                          # noqa: E402
from retargeting.configs import MotionDataConfig                       # noqa: E402
from retargeting.configs.limits import gentle_robot_config             # noqa: E402
from retargeting.configs.retargeter import FootLockConfig, RetargeterConfig  # noqa: E402
from retargeting.utils.mesh_utils import (extract_foot_sticking_sequence_velocity,  # noqa: E402
                                    preprocess_motion_data)
from retargeting.pipeline import (_compute_q_init_base,                # noqa: E402
                                  build_retargeter_kwargs_from_config,
                                  convert_object_poses_to_mujoco_order,
                                  create_task_constants, load_motion_data,
                                  setup_object_data)
from retargeting.utils.solver import InteractionMeshRetargeter         # noqa: E402

OMOMO = Path(HOID) / "data/raw/omomo"
OUT = Path(HOID) / "experiments/drafts/omomo_retarget"
SEQS = ("sub3_largebox_017", "sub10_largebox_100")


def warp_object_z(object_poses, lift, blend, skip_above=0.50):
    """Height-gated z offset in [qw,qx,qy,qz,x,y,z] order. From augment_grasp_height.py."""
    if lift >= blend:
        raise SystemExit(f"lift({lift}) must be < blend({blend})")
    z = object_poses[:, -1]
    z_rest = float(np.percentile(z, 5))
    if skip_above is not None and z_rest >= skip_above:
        return object_poses.copy(), z_rest, np.zeros(len(z))
    offset = lift * np.clip(1.0 - (z - z_rest) / blend, 0.0, 1.0)
    out = object_poses.copy()
    out[:, -1] = z + offset
    return out, z_rest, offset


def foot_ceiling(model, q_nominal, margin):
    """Per-contact, per-frame foot-z ceiling = nominal foot height + margin."""
    d = mujoco.MjData(model)
    names = [f"{s}_foot_contact_{p}" for s in ("left", "right")
             for p in ("heel", "center", "tip")]
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    z = {n: [] for n in names}
    for t in range(len(q_nominal)):
        d.qpos[:] = q_nominal[t]
        mujoco.mj_forward(model, d)
        for n, b in ids.items():
            z[n].append(float(d.xpos[b][2]) + margin)
    return {n: tuple(v) for n, v in z.items()}


def solve_one(seq, tag, lift=None):
    out = OUT / f"{seq}__{tag}.npz"
    if out.exists():
        print("skip", out.name, flush=True)
        return
    t0 = time.time()
    rc = gentle_robot_config(root_floor=0.75, object_name="largebox",
                             posture=True, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    tcg = SimpleNamespace(object_name="largebox", object_dir=None,
                          object_sample_count=300, ground_range=1.0, ground_size=10)
    c = create_task_constants(rc, mc, tcg, "object_interaction")
    human, obj_poses, scale = load_motion_data(
        "object_interaction", "smplh", OMOMO, seq, c, mc)
    opts, opts_demo, obj_urdf = setup_object_data(
        "object_interaction", c, None, scale, tcg, augmentation=False)
    rcfg = RetargeterConfig(penetration_tolerance=0.001)
    rt = InteractionMeshRetargeter(
        **build_retargeter_kwargs_from_config(rcfg, c, obj_urdf, "object_interaction"))
    rt.foot_sticking_ramp = 3            # fade: XY box eases in/out over 3 frames around a flip
    human, obj_poses, _ = preprocess_motion_data(
        human, rt, mc.toe_names, scale=scale, object_poses=obj_poses)
    aug = obj_poses
    if lift:
        aug, z_rest, off = warp_object_z(obj_poses, lift, blend=0.7)
        print(f"  {seq}: object rest z={z_rest:.2f} -> {z_rest+lift:.2f}, "
              f"warp peak {off.max():.2f}m", flush=True)
        nominal = np.load(OUT / f"{seq}__noext.npz")["qpos"]
        rt._init_foot_lock(FootLockConfig(
            enable=True, z_floor=0.0,
            ceiling=foot_ceiling(rt.robot_model, nominal, margin=0.02)))
    foot = extract_foot_sticking_sequence_velocity(human, rt.demo_joints, mc.toe_names)
    foot[0][mc.toe_names[0]] = False
    foot[0][mc.toe_names[1]] = False
    mj = convert_object_poses_to_mujoco_order(obj_poses)
    mj_aug = convert_object_poses_to_mujoco_order(aug)
    qi = _compute_q_init_base("object_interaction", "smplh", human, obj_poses, c, rt)
    rt.retarget_motion(human_joint_motions=human, object_poses=mj,
                       object_poses_augmented=mj_aug,
                       object_points_local_demo=opts_demo, object_points_local=opts,
                       foot_sticking_sequences=foot, q_a_init=qi,
                       q_nominal_list=None, original=True, dest_res_path=str(out))
    print(f"{seq}__{tag}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for seq in SEQS:
        solve_one(seq, "fade")
        solve_one(seq, "lift50", lift=0.50)
    print("ROUND2 DONE", flush=True)
