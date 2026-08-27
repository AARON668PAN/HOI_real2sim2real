"""OMOMO demo: real largebox retarget on the new package, baseline vs anti-toe-out.

Replays the old retarget_tasks.py core chain (gentle limits + hard floor +
pen_tol 0.001), without fade / foot_policy. Purpose is to check the package
and the constraints, not to clone production. One-shot, lives in draft_scripts/.
"""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
SEQS = ("sub3_largebox_017", "sub10_largebox_100")
VARIANTS = {"base": None, "noext": 0.2}      # hip_yaw_cost


def solve_one(seq, tag, hip_yaw_cost):
    out = OUT / f"{seq}__{tag}.npz"
    if out.exists():
        print("skip", out.name, flush=True)
        return
    t0 = time.time()
    rc = gentle_robot_config(root_floor=0.75, object_name="largebox",
                             posture=True, hip_yaw_cost=hip_yaw_cost)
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
    human, obj_poses, _ = preprocess_motion_data(
        human, rt, mc.toe_names, scale=scale, object_poses=obj_poses)
    foot = extract_foot_sticking_sequence_velocity(human, rt.demo_joints, mc.toe_names)
    foot[0][mc.toe_names[0]] = False
    foot[0][mc.toe_names[1]] = False
    mj = convert_object_poses_to_mujoco_order(obj_poses)
    qi = _compute_q_init_base("object_interaction", "smplh", human, obj_poses, c, rt)
    rt.retarget_motion(human_joint_motions=human, object_poses=mj,
                       object_poses_augmented=mj,
                       object_points_local_demo=opts_demo, object_points_local=opts,
                       foot_sticking_sequences=foot, q_a_init=qi,
                       q_nominal_list=None, original=True, dest_res_path=str(out))
    print(f"{seq}__{tag}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for seq in SEQS:
        for tag, hyc in VARIANTS.items():
            solve_one(seq, tag, hyc)
    print("OMOMO DEMO DONE", flush=True)
