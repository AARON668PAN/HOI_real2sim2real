"""OMOMO object-interaction solve using the packaged scene policy.

Defaults (RetargeterConfig): object rest z >= 40 cm, human-toe foot ceiling
on that vertical raise, tip-only XY stick, ankle-roll smoothness, contact IK.
Gold-standard two-pass remains sub10_largebox_100__lift40c (do not overwrite).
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
from retargeting.configs.retargeter import FootConfig, RetargeterConfig  # noqa: E402
from retargeting.pipeline import (                                     # noqa: E402
    _compute_q_init_base,
    build_retargeter_kwargs_from_config,
    create_task_constants,
    load_motion_data,
    prepare_scene,
    setup_object_data,
)
from retargeting.utils.solver import InteractionMeshRetargeter         # noqa: E402

OMOMO = Path(HOID) / "data/raw/omomo"
OUT = Path(HOID) / "experiments/drafts/omomo_retarget"
TAG = "lift40h"
STICK = True
SEQS = (
    "sub10_largebox_100",
    "sub3_largebox_017",
    "sub10_largebox_000",
    "sub3_largebox_003",
    "sub16_largebox_022",
)


def solve_one(seq):
    out = OUT / f"{seq}__{TAG}.npz"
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
    rcfg = RetargeterConfig(foot=FootConfig(stick=STICK))
    rt = InteractionMeshRetargeter(
        **build_retargeter_kwargs_from_config(rcfg, c, obj_urdf, "object_interaction"))
    scene = prepare_scene(human, obj_poses, rt, mc, rcfg, scale=scale)
    print(f"{seq}: scale={scale:.3f} {scene.summary()}", flush=True)
    qi = _compute_q_init_base(
        "object_interaction", "smplh", scene.human, scene.object_poses_raw, c, rt)
    rt.retarget_motion(
        human_joint_motions=scene.human,
        object_poses=scene.object_poses,
        object_poses_augmented=scene.object_poses_augmented,
        object_points_local_demo=opts_demo, object_points_local=opts,
        foot_sticking_sequences=scene.foot_sticking, q_a_init=qi,
        q_nominal_list=None, original=True, dest_res_path=str(out),
    )
    print(f"{seq}__{TAG}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    if "--no-stick" in sys.argv:
        STICK = False
        TAG = "lift40h_ns"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"TAG={TAG} stick={STICK}", flush=True)
    for seq in SEQS:
        solve_one(seq)
    print(f"{TAG.upper()} DONE", flush=True)
