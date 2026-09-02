#!/bin/bash
# Sampling-time guidance sweep on the two designed left-hand tasks (run on py_limx).
#   GPU=<id> PACK=<pack> bash draft_scripts/guide_sweep.sh <ckpt.pt> <tag> "<scale list>"
# Fixed knobs (env, defaults): STEPS=10 W_FEET=1 W_POSTURE=0.3 W_LOCK=0 W_HAND=0 W_WAY=0  DENSE=1 REPLACE=1
# Writes draft_scripts/anchor_eval/<tag>/g<scale>/<task>/{task_pass_fakebox_cube.*,waypoints.mp4,...} and <task>.log
set -u; cd ~/projects/HOID; PY=~/miniforge3/envs/hoi3090/bin/python; export MUJOCO_GL=egl OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}
CK=$1; TAG=$2; SCALES=${3:-"0 0.05 0.1"}; PACK=${PACK:-data/trainsets/bones_grail}
export SM_REPLACE=${REPLACE:-1} SM_DENSE=${DENSE:-1} TASK_COND_DENSE=${DENSE:-1}; IMP=$([ "${DENSE:-1}" = 1 ] && echo 2 || echo 1)
export TASK_GUIDE_STEPS=${STEPS:-10} TASK_W_FEET=${W_FEET:-1} TASK_W_POSTURE=${W_POSTURE:-0.3} TASK_W_LOCK=${W_LOCK:-0} TASK_W_HAND=${W_HAND:-0} TASK_W_WAY=${W_WAY:-0}
run_task() { # out name hand take dx dy dz [objz] [batch]
  TASK_OUT=$1/$2 TASK_OBJS=fakebox_cube TASK_HAND=$3 TASK_TAKE=$4 TASK_OBJ_Z=${8:-} TASK_BATCH=${9:-64} TASK_PROFILE=liftmove TASK_LIFT_S=0.7 TASK_LEVEL=1 GRIP_IK=palm TASK_IMPOSE_ANCHORS=$IMP \
    $PY draft_scripts/task_pass.py $CK $PACK $5 $6 $7 4.0 2>&1 | grep -v Warning > $1/$2.log
  $PY draft_scripts/task_vis_waypoints.py $1/$2/task_pass_fakebox_cube.npz $1/$2/waypoints 2>&1 | grep -v Warning | tail -1 >> $1/$2.log; }
# MODE=opt: the list is Adam learning rates (TASK_GUIDE_LR), ITERS inner iterations per step; MODE=grad (default): eps-correction scales.
export TASK_GUIDE_MODE=${MODE:-grad} TASK_GUIDE_ITERS=${ITERS:-10}
for g in $SCALES; do OUT=draft_scripts/anchor_eval/$TAG/g$g; mkdir -p $OUT
  if [ "$TASK_GUIDE_MODE" = opt ]; then export TASK_GUIDE=$([ "$g" = 0 ] && echo 0 || echo 1) TASK_GUIDE_LR=$g; else export TASK_GUIDE=$g; fi
  run_task $OUT L_up25_right40 left front_medium_to_behind_medium_R_001 0 -0.40 0.25
  run_task $OUT L_up25_right40_hi left "" 0 -0.40 0.25 0.85,1.10 256
  echo "== $TAG mode=$TASK_GUIDE_MODE guide=$g iters=$TASK_GUIDE_ITERS steps=$TASK_GUIDE_STEPS feet=$TASK_W_FEET posture=$TASK_W_POSTURE lock=$TASK_W_LOCK hand=$TASK_W_HAND"
  for t in L_up25_right40 L_up25_right40_hi; do echo "-- $t"; grep "guidance at\|\[diag\] palm\|\[task\] raw\|\[task\] grip\|wrist-to" $OUT/$t.log | cut -c1-200; done
done
