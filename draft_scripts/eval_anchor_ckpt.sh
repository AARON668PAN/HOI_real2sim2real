#!/bin/bash
# Waypoint-obedience evaluation of one checkpoint on the BONES one-hand pack (run on py_limx).
#   bash draft_scripts/eval_anchor_ckpt.sh <ckpt.pt> <tag>      (env GPU=<id>)
# Writes draft_scripts/anchor_eval/<tag>/: anchor_resp_{x,y,z}.log, heldout.log, task L_up25_right40 + R_up25_left25 (npz/mp4/log/overlay).
set -u; cd ~/projects/HOID; PY=~/miniforge3/envs/hoi3090/bin/python; export MUJOCO_GL=egl OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}
# WPROT=0: position-only waypoints (waypoint_pos recipe), rotation generated
CK=$1; TAG=$2; export SM_REPLACE=${REPLACE:-0} SM_WPG=${WPG:-1} SM_DENSE=${DENSE:-0} TASK_COND_DENSE=${DENSE:-0} SM_WP_ROT=${WPROT:-1} TASK_WP_ROT=${WPROT:-1}
IMP=$([ "${DENSE:-0}" = 1 ] && echo 2 || ([ "${REPLACE:-0}" = 1 ] && echo 1 || echo 0)); OUT=draft_scripts/anchor_eval/$TAG; mkdir -p $OUT; PACK=${PACK:-data/trainsets/bones_onehand}
for ax in x y z; do case $ax in x) S=0.2,0,0;; y) S=0,0.2,0;; z) S=0,0,0.2;; esac
  SM_SPLIT=test SM_SHIFT=$S $PY draft_scripts/anchor_response.py $CK $PACK 12 2>&1 | grep -v Warning > $OUT/anchor_resp_$ax.log; done
SM_NOVIDEO=1 SM_SPLIT=test $PY draft_scripts/sample_merged.py $CK $PACK $OUT/heldout 12 2>&1 | grep -v Warning > $OUT/heldout.log
run_task() { # name hand take dx dy dz [objz]
  TASK_OUT=$OUT/$1 TASK_OBJS=fakebox_cube TASK_HAND=$2 TASK_TAKE=$3 TASK_OBJ_Z=${7:-} TASK_BATCH=${8:-64} TASK_PROFILE=liftmove TASK_LIFT_S=0.7 TASK_LEVEL=1 GRIP_IK=palm TASK_IMPOSE_ANCHORS=$IMP \
    $PY draft_scripts/task_pass.py $CK $PACK $4 $5 $6 4.0 2>&1 | grep -v Warning > $OUT/$1.log
  $PY draft_scripts/task_vis_error.py $OUT/$1/task_pass_fakebox_cube.npz $OUT/$1/overlay 2>&1 | grep -v Warning | tail -2 >> $OUT/$1.log; }
run_task L_up25_right40 left front_medium_to_behind_medium_R_001 0 -0.40 0.25
run_task R_up25_left25 right "" 0 0.25 0.25
run_task L_up25_right40_hi left "" 0 -0.40 0.25 0.85,1.10 256    # table-height start (user 2026-09-02: the low start looked wrong)
echo "== $TAG replace=$SM_REPLACE wpg=$SM_WPG dense=$SM_DENSE"; for f in anchor_resp_x anchor_resp_y anchor_resp_z heldout; do grep "^MED" $OUT/$f.log | cut -c1-240; done
for t in L_up25_right40 R_up25_left25 L_up25_right40_hi; do echo "-- $t"; grep "\[task\]\|\[diag\]" $OUT/$t.log | cut -c1-200; done
