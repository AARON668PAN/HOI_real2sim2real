#!/bin/bash
# Server-side queue (py_limx, nohup): wait for waypoint_rand_cube40k, then evaluate it --
# standard check (GPU2), irregular / dense-run / end-attitude tasks (GPU3), teleop clip (GPU4).
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=HOI/ckpts/waypoint_rand_cube40k/model-best.pt; PACK=data/trainsets/bones_grail_limx_cube
until [ -f HOI/ckpts/waypoint_rand_cube40k/model-40000.pt ] && ! pgrep -f "[H]OI.train.*waypoint_rand" >/dev/null; do sleep 30; done
echo "== training done $(date +%H:%M): $(grep HELD-OUT HOI/ckpts/train_rand_cube40k.log | tail -1 | cut -c1-110)"
GPU=2 PACK=$PACK bash draft_scripts/eval_anchor_ckpt.sh $CK rand_std > draft_scripts/anchor_eval/rand_std.out 2>&1 &
TAKE=pink_cube bash draft_scripts/run_pos_teleop.sh $CK $PACK rand_teleop 4 > draft_scripts/anchor_eval/rand_teleop.out 2>&1 &
( export CUDA_VISIBLE_DEVICES=3 TASK_OBJ_Z=0.85,1.10 TASK_LIFT_S=0.7 TASK_START_QPOS=draft_scripts/start_pose/pick2_open0.15_qpos.npz
  run() { # name anchors end_rot end_rpy dx dy dz
    OUT=draft_scripts/anchor_eval/rand_irr/$1; mkdir -p $OUT
    TASK_OUT=$OUT TASK_ANCHORS="$2" TASK_END_ROT=$3 TASK_END_RPY="$4" $PY draft_scripts/task_pass.py $CK $PACK $5 $6 $7 4.0 2>&1 | grep -v Warning > $OUT.log
    $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
    echo "== $1 anchors=$2 end_rot=$3 rpy=$4"; grep -E "waypoints at|guidance at|\[diag\]|Traceback|Error" $OUT.log | cut -c1-200; }
  run scatter      "1,15,19,32,119"   0 ""         0.20 -0.25 0.25
  run scatter_nend "1,15,19,32"       0 ""         0.20 -0.25 0.25
  run dense_gap    "40-70,119"        0 ""         0.20 -0.25 0.25
  run dense_early  "1-20"             0 ""         0.20 -0.25 0.25
  run end_only     "119"              0 ""         0.20 -0.25 0.25
  run end_yaw45    ""                 1 "0,0,45"   0.20 -0.25 0.25
  run end_pitch30  ""                 1 "0,-30,0"  0.20 -0.25 0.25
  run end_level    ""                 1 "0,0,0"    0 -0.40 0.25
  $PY draft_scripts/traj_metrics.py draft_scripts/anchor_eval/rand_irr scatter scatter_nend dense_gap dense_early end_only end_yaw45 end_pitch30 end_level 2>&1 | grep -v Warning
) > draft_scripts/anchor_eval/rand_irr.out 2>&1 &
wait
echo "== evals done $(date +%H:%M)"
echo "## standard"; grep -v Warning draft_scripts/anchor_eval/rand_std.out | grep -E "^MED|^[a-z0-9_]+ +waypoint miss|Traceback|Error" | cut -c1-330
echo "## irregular"; grep -v Warning draft_scripts/anchor_eval/rand_irr.out | grep -E "^==|waypoint miss|Traceback|Error" | cut -c1-330
echo "## teleop"; grep -v Warning draft_scripts/anchor_eval/rand_teleop.out | grep -E "^limx|Traceback|Error" | cut -c1-330
echo "== QUEUE_END"
