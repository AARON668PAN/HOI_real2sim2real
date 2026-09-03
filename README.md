# HOID — human carry motion → HU_D04 humanoid, waypoint-conditioned diffusion

Three stages, three folders:

| stage | folder | what it does |
|---|---|---|
| retarget | `retargeting/` | raw mocap corpora → robot `qpos` clips with the object welded to the palm (carve schema `{qpos [T,45], contact [T,2], feet [T,4], fps}`) |
| pack | `dataset/` | carve clips → one immutable training pack (`train.npz / test.npz / geometry.npz / meta.json`) |
| model | `HOI/` | diffusion model, training recipe (`HOI/configs.py`), sampling + evaluation (`HOI/sample/`) |

`data/` and `HOI/ckpts/` are not in git (74 GB / weights); only `data/manifests/` (the selection decisions) is tracked. Environment: `environment.yml` (conda env `hoi`, python 3.10); on the compute box the env is `hoi3090`. Run everything from this directory with `MUJOCO_GL=egl` (rendering) or `MUJOCO_GL=disable` (solves).

## Quick start: play with the trained model

![four designed tasks: fwd20 right25 up25 | right40 up25 | left30 up25 | fwd30 up40](docs/demo_four_tasks.gif)

The four default tasks, final trajectories after filter + IK palm-down finish
([mp4](docs/demo_four_tasks.mp4), [numbers](docs/demo_four_tasks_metrics.txt)).

The adopted recipe is the sparse **position** waypoint model (`waypoint_pos`): you give the
object position at frame 0, every 30th frame and the last frame, the model plans the object in
between and invents the whole body, in-loop guidance keeps the box rigid in the palm and the
feet planted, a 4 Hz zero-phase filter takes out the residual jitter, and an arm-IK pass at the
end turns the palm to whatever attitude you ask for.
One command runs the chain on four designed tasks and writes a 2x2 video of the final
trajectories:

```bash
conda env create -f environment.yml && conda activate hoi
# checkpoint + training pack (not in git): on the compute box py_limx they are
#   HOI/ckpts/waypoint_pos_cube40k/model-best.pt   (60 MB)
#   data/trainsets/bones_grail_limx_cube/           (167 MB; the sampler needs its stats/geometry)
bash HOI/sample/demo.sh HOI/ckpts/waypoint_pos_cube40k/model-best.pt data/trainsets/bones_grail_limx_cube
#                       ^ckpt                                        ^pack   [end palm normal] [name]
GPUS=0,1,2,3 bash HOI/sample/demo.sh <ckpt> <pack>                 # one task per GPU
TASKS="up30 0 0 0.30|fwd40 0.40 0 0.20" bash HOI/sample/demo.sh <ckpt> <pack> none mine   # own tasks, no IK finish
```

Default tasks (object displacement over 4 s; x forward, y left, z up): fwd 20 right 25 up 25,
right 40 up 25, left 30 up 25, fwd 30 up 40; the end palm attitude defaults to palm down.
Output goes to `data/anchor_eval/demo/<name>/`: `demo.mp4` (2x2, final trajectories),
per task `<task>/final.npz` (`q` = qpos `[T,45]`: root 7 | 31 joints | object 7, 30 fps) with the
raw / filtered / IK stages beside it, and `metrics.txt` (waypoint miss, palm-to-face distance,
box drift in the palm, box tilt, waist, root drift, joint velocity / acceleration). One task takes
a few minutes on one GPU (20 DDIM steps x 100 in-loop Adam iterations on a batch of 256 candidates).

Knobs, all environment variables of `HOI/sample/task_pass.py`: `TASK_ANCHORS="1,15,19,32,60-80"`
(which frames get a waypoint), `TASK_W_LOCK/FEET/SMOOTH/POSTURE` (guidance weights),
`TASK_START_QPOS` (another start pose, made with `level_start_pose.py`), `TASK_HAND=right`;
`FILTER_HZ=0` skips the post-filter.

## 1. Raw data → `data/raw/<corpus>/`

| corpus | source | put at | used for |
|---|---|---|---|
| OMOMO | https://github.com/lijiaman/omomo_release (SMPL-H sequences `*.pt` + `captured_objects/*.obj`) | `data/raw/omomo/` | two-hand carry (largebox etc.) |
| BONES-SEED | Hugging Face, gated (AIDVISORY licence): BVH takes + `metadata/` csv/parquet/jsonl | `data/raw/bones/` | one-hand hold / shelf |
| GRAIL | Hugging Face `nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL` — only `<class>/recon/*.pkl` + meta are needed (`pickup_table` is what we use) | `data/raw/grail/` | one-hand table pickup |
| SMPL-X models | https://smpl-x.is.tue.mpg.de | `data/raw/smplx_models/smplx/` | GRAIL loader (SMPL-X parameters → joints) |
| LIMX bags | internal Fixed-Feet-Mani teleop recordings (rosbag); extracted with `retargeting/scripts/limx_bag_extract.py` on the data server | `data/raw/limx_bag/<object>/` | real-robot one-hand clips |

GRAB and ParaHome were tried and dropped; their code is in git history (tag `sparse_pos_v1` and earlier).

## 2. Build the training pack

Each corpus: select (manifest) → solve (robot qpos, `data/processed/v1/`) → objectize/carve (`data/processed/carry/`). Then everything is re-objectized with one common 8 cm cube and packed.

```bash
# OMOMO (two-hand carry)
python -m retargeting.scripts.select_omomo                       # -> data/manifests/omomo_carry.json
python -m retargeting.scripts.solve_corpus --dataset omomo --execute --jobs 16
python -m retargeting.scripts.carve_corpus --dataset omomo       # -> data/processed/carry/omomo/<object>/

# BONES (one-hand hold; fake box welded to the palm)
python -m retargeting.scripts.select_bones                       # -> data/manifests/bones_onehand.json
python -m retargeting.scripts.select_shelf_windows               # -> data/manifests/bones_shelf_windows.json
python -m retargeting.scripts.solve_bones_windows --shard 0/16   # one worker per shard
python -m retargeting.scripts.objectize_bones                    # -> data/processed/carry/bones/<variant>/

# GRAIL (one-hand table pickup; measured hold window, per-clip box proxy)
python -m retargeting.scripts.select_grail --jobs 8              # -> data/manifests/grail_table_onehand.json
python retargeting/scripts/grail_rot_scan.py                     # rot<=45 cut  -> grail_table_onehand_rot45.json
python retargeting/scripts/grail_twohand_scan.py ...             # two-hand cut -> grail_table_onehand_rot45_clean.json (1167 clips)
MUJOCO_GL=disable python -m retargeting.scripts.solve_grail --shard 0/8
retargeting/scripts/grail_ik_run_one.sh <seq> v9_full            # per clip: attach-hand SQP -> locked-grasp layer -> measure
python -m retargeting.scripts.objectize_grail --solve grail_ik_v9_full   # -> data/processed/carry/grail/<proxy>/

# LIMX bags (real robot)
python retargeting/scripts/objectize_limx_bag.py --segment hold  # -> data/processed/carry/limx_bag_hold/<variant>/

# one object for every clip, then the pack
python retargeting/scripts/cubify_carve.py --src data/processed/carry/bones --src data/processed/carry/grail \
    --src data/processed/carry/limx_bag_hold --out data/processed/carry/cube_all
python -m dataset.build --src data/processed/carry/cube_all --pattern '*/*/*.npz' --out data/trainsets/bones_grail_limx_cube
```

`data/manifests/` already holds the selection results, so the `select_*` / scan steps can be skipped when reproducing.

## 3. Train

```bash
MUJOCO_GL=disable python -m HOI.train --pack data/trainsets/bones_grail_limx_cube --recipe waypoint_pos --steps 40000
# -> HOI/ckpts/waypoint_pos_bones_grail_limx_cube/model-{step,best}.pt
```

Recipes live in `HOI/configs.py`: `waypoint_pos` (adopted: object position at frame 0 / every 30th frame / last frame, rotation at frame 0, the rest generated) and `waypoint_rand` (random-density waypoints, optional end pose).

## 4. Sample a task

```bash
export MUJOCO_GL=egl TASK_OBJS=fakebox_cube TASK_HAND=left TASK_LEVEL=1 \
       TASK_START_QPOS=HOI/sample/start_pose/pick2_open0.15_qpos.npz TASK_OUT=data/anchor_eval/demo/f20r25
python HOI/sample/task_pass.py HOI/ckpts/<run>/model-best.pt data/trainsets/bones_grail_limx_cube 0.20 -0.25 0.25 4.0
python HOI/sample/task_vis_waypoints.py $TASK_OUT/task_pass_fakebox_cube.npz $TASK_OUT/waypoints     # video
python HOI/sample/traj_metrics.py data/anchor_eval/demo f20r25                                        # numbers
python HOI/sample/palm_ik_finish.py $TASK_OUT/task_pass_fakebox_cube.npz out.npz --normal 0,0,-1     # end palm attitude (optional)
```

Arguments are `dx dy dz seconds` of the object displacement; `TASK_ANCHORS` picks the waypoint frames, `TASK_W_*` the in-loop guidance weights (defaults = the adopted recipe: lock 5, feet 1, smooth 20, waist posture 1). Batch drivers: `HOI/sample/run_pos_inloop.sh`, `run_pos_teleop.sh`, `run_pos_irregular.sh`, `eval_anchor_ckpt.sh`. See `HOI/sample/__init__.py` for the index and `retargeting/README.md` for the retargeting internals.
