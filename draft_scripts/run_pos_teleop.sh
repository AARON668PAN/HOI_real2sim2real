#!/bin/bash
# A real teleop (LIMX bag) clip through a waypoint_pos checkpoint: the clip's own object
# path as sparse position waypoints + its own frame-0 pose (head zeroed); the body is
# generated with the in-loop optimisation. Renders the real motion next to it.
#   bash run_pos_teleop.sh <ckpt> <pack> <tag> <gpu>      env TAKE=<take substring> OBJZ=lo,hi
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=$1; PACK=$2; TAG=$3; export CUDA_VISIBLE_DEVICES=$4
export TASK_OBJS=fakebox_cube TASK_HAND=left TASK_TAKE=${TAKE:-pink_cube} TASK_OBJ_Z=${OBJZ:-0.6,1.3} TASK_BATCH=64 TASK_GT=1 TASK_HEAD_ZERO=1
for cfg in "limx_g0 0" "limx_opt 1"; do set -- $cfg; OUT=draft_scripts/anchor_eval/$TAG/$1; mkdir -p $OUT
  TASK_OUT=$OUT TASK_GUIDE=$2 $PY draft_scripts/task_pass.py $CK $PACK 0 0 0 4.0 2>&1 | grep -v Warning > $OUT.log
  $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
  echo "== $1"; grep -E "start pose|skip|frame-0|guidance at|\[diag\]|Traceback|Error|SystemExit|no such" $OUT.log | cut -c1-200; done
# reference panel: the real teleop motion (gt_q) rendered with the same tool
$PY - "$TAG" <<'PYEOF' 2>&1 | grep -v Warning
import sys, os, numpy as np
tag = sys.argv[1]; z = dict(np.load(f"draft_scripts/anchor_eval/{tag}/limx_g0/task_pass_fakebox_cube.npz", allow_pickle=True))
z["q"] = z["gt_q"]; z["q_raw"] = z["gt_q"]; os.makedirs(f"draft_scripts/anchor_eval/{tag}/limx_ref", exist_ok=True)
np.savez(f"draft_scripts/anchor_eval/{tag}/limx_ref/task_pass_fakebox_cube.npz", **z); print("[ref] wrote limx_ref npz")
PYEOF
$PY draft_scripts/task_vis_waypoints.py draft_scripts/anchor_eval/$TAG/limx_ref/task_pass_fakebox_cube.npz draft_scripts/anchor_eval/$TAG/limx_ref/waypoints 2>&1 | grep -v Warning | tail -1
$PY draft_scripts/traj_metrics.py draft_scripts/anchor_eval/$TAG limx_ref limx_g0 limx_opt 2>&1 | grep -v Warning
