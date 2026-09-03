#!/bin/bash
# Irregular waypoint sets and end-attitude demands through a waypoint_rand checkpoint
# (task_pass.py defaults + TASK_ANCHORS / TASK_END_ROT / TASK_END_RPY per run), lift 25 + fwd 20 + right 25.
#   bash run_pos_irregular.sh <ckpt> <pack> <tag> <gpu>
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=$1; PACK=$2; TAG=$3; export CUDA_VISIBLE_DEVICES=$4
export TASK_OBJS=fakebox_cube TASK_HAND=left TASK_OBJ_Z=0.85,1.10 TASK_BATCH=256 TASK_LIFT_S=0.7 TASK_LEVEL=1 TASK_START_QPOS=draft_scripts/start_pose/pick2_open0.15_qpos.npz
run() { # name anchors end_rot end_rpy dx dy dz
  OUT=draft_scripts/anchor_eval/$TAG/$1; mkdir -p $OUT
  TASK_OUT=$OUT TASK_ANCHORS="$2" TASK_END_ROT=$3 TASK_END_RPY="$4" $PY draft_scripts/task_pass.py $CK $PACK $5 $6 $7 4.0 2>&1 | grep -v Warning > $OUT.log
  $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
  echo "== $1 anchors=$2 end_rot=$3 rpy=$4"; grep -E "waypoints at|guidance at|\[diag\]|Traceback|Error" $OUT.log | cut -c1-200; }
run scatter      "1,15,19,32,119"   0 ""         0.20 -0.25 0.25
run scatter_nend "1,15,19,32"       0 ""         0.20 -0.25 0.25
run dense_gap    "40-70,119"        0 ""         0.20 -0.25 0.25
run dense_early  "1-20"             0 ""         0.20 -0.25 0.25
run dense_all    "0-119"            0 ""         0.20 -0.25 0.25
run end_only     "119"              0 ""         0.20 -0.25 0.25
run end_yaw45    ""                 1 "0,0,45"   0.20 -0.25 0.25
run end_pitch30  ""                 1 "0,-30,0"  0.20 -0.25 0.25
run end_level    ""                 1 "0,0,0"    0 -0.40 0.25
$PY draft_scripts/traj_metrics.py draft_scripts/anchor_eval/$TAG scatter scatter_nend dense_gap dense_early dense_all end_only end_yaw45 end_pitch30 end_level 2>&1 | grep -v Warning
