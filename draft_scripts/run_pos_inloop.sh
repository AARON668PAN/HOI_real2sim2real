#!/bin/bash
# Designed lift-then-translate tasks through a waypoint_pos checkpoint with the adopted
# in-loop optimisation (task_pass.py defaults), one directory per task + metrics.
#   bash run_pos_inloop.sh <ckpt> <pack> <tag> <gpu>
#   env CFGS="name guide dx dy dz|..."   (default: the six 2026-09-04 tasks, guide on)
#   env W_POSTURE / W_LOCK / W_FEET / W_SMOOTH override the guidance weights
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=$1; PACK=$2; TAG=$3; export CUDA_VISIBLE_DEVICES=$4
CFGS=${CFGS:-"f20r25 1 0.20 -0.25 0.25|r40 1 0 -0.40 0.25|lift10_r25 1 0 -0.25 0.10|lift25_f30 1 0.30 0 0.25|lift25_l30 1 0 0.30 0.25|lift40_f20 1 0.20 0 0.40"}
export TASK_OBJS=fakebox_cube TASK_HAND=left TASK_OBJ_Z=0.85,1.10 TASK_BATCH=256 TASK_LIFT_S=0.7 TASK_LEVEL=1 TASK_START_QPOS=draft_scripts/start_pose/pick2_open0.15_qpos.npz
[ -n "$W_POSTURE" ] && export TASK_W_POSTURE=$W_POSTURE; [ -n "$W_LOCK" ] && export TASK_W_LOCK=$W_LOCK
[ -n "$W_FEET" ] && export TASK_W_FEET=$W_FEET; [ -n "$W_SMOOTH" ] && export TASK_W_SMOOTH=$W_SMOOTH
NAMES=""
IFS='|' read -ra LIST <<< "$CFGS"
for cfg in "${LIST[@]}"; do set -- $cfg; OUT=draft_scripts/anchor_eval/$TAG/$1; mkdir -p $OUT; NAMES="$NAMES $1"
  TASK_OUT=$OUT TASK_GUIDE=$2 $PY draft_scripts/task_pass.py $CK $PACK $3 $4 $5 4.0 2>&1 | grep -v Warning > $OUT.log
  $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
  echo "== $1 (guide $2, dx $3 dy $4 dz $5)"; grep -E "start pose|guidance at|\[diag\]|Traceback|Error" $OUT.log | cut -c1-200; done
$PY draft_scripts/traj_metrics.py draft_scripts/anchor_eval/$TAG $NAMES 2>&1 | grep -v Warning
