"""OMOMO demo round 3: three fixes for jumps.

  A first-frame settle  -> prepend K=12 still frames (solver warmup), drop after
  B stick flip          -> fade ramp 3 -> 8 (tolerance ramp covers ±8 frames)
  C arm chain           -> non-penetration probe 0.1 -> 0.3 (constraint rows
                           come in early, silent when slack) + per-joint
                           null-space smooth (ankle roll 1.0, shoulder yaw 0.6)
One-shot, lives in draft_scripts/.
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

from retargeting.configs import MotionDataConfig                       # noqa: E402
from retargeting.configs.limits import gentle_robot_config             # noqa: E402
from retargeting.configs.retargeter import RetargeterConfig  # noqa: E402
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
PAD = 12


def solve_one(seq):
    out = OUT / f"{seq}__v3.npz"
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
    rt.foot_sticking_ramp = 8                       # B: wider tolerance ramp
    rt.collision_detection_threshold = 0.30        # C: non-penetration rows come in early
    w = np.full(rt.nq_a, 0.2)                      # C: per-joint null-space smooth
    w[[12, 18]] = 1.0                              #   ankle roll (same as production)
    w[[26, 33]] = 0.6                              #   shoulder yaw (axis the mesh cannot see)
    rt.smooth_weight = w
    human, obj_poses, _ = preprocess_motion_data(
        human, rt, mc.toe_names, scale=scale, object_poses=obj_poses)
    # A: still pad — repeat frame 0 K times, warmup, drop after the solve
    human = np.concatenate([np.repeat(human[:1], PAD, 0), human])
    obj_poses = np.concatenate([np.repeat(obj_poses[:1], PAD, 0), obj_poses])
    foot = extract_foot_sticking_sequence_velocity(human, rt.demo_joints, mc.toe_names)
    for t in range(PAD + 1):                       # feet free during the pad so they can settle
        foot[t][mc.toe_names[0]] = False
        foot[t][mc.toe_names[1]] = False
    mj = convert_object_poses_to_mujoco_order(obj_poses)
    qi = _compute_q_init_base("object_interaction", "smplh", human, obj_poses, c, rt)
    tmp = OUT / f".{seq}__v3_padded.npz"
    rt.retarget_motion(human_joint_motions=human, object_poses=mj,
                       object_poses_augmented=mj,
                       object_points_local_demo=opts_demo, object_points_local=opts,
                       foot_sticking_sequences=foot, q_a_init=qi,
                       q_nominal_list=None, original=True, dest_res_path=str(tmp))
    z = dict(np.load(tmp, allow_pickle=True))
    for k in ("qpos", "human_joints"):
        if k in z and len(z[k]) > PAD:
            z[k] = z[k][PAD:]                      # drop the warmup
    np.savez(out, **z)
    os.remove(tmp)
    print(f"{seq}__v3: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for seq in ("sub3_largebox_017", "sub10_largebox_100"):
        solve_one(seq)
    print("ROUND3 DONE", flush=True)
