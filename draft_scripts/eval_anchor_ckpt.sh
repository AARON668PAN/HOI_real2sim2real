#!/bin/bash
# Standard check of a waypoint_pos checkpoint (run on py_limx): waypoint response (x/y/z shifts),
# held-out rollouts, and the six designed tasks with the in-loop optimisation.
#   GPU=<id> PACK=<pack> bash draft_scripts/eval_anchor_ckpt.sh <ckpt.pt> <tag>
# Writes draft_scripts/anchor_eval/<tag>/: anchor_resp_{x,y,z}.log, heldout.log, <task>/ + <task>.log, tasks.log
set -u; cd ~/projects/HOID; PY=~/miniforge3/envs/hoi3090/bin/python; export MUJOCO_GL=egl OMP_NUM_THREADS=8
CK=$1; TAG=$2; PACK=${PACK:-data/trainsets/bones_grail_limx_cube}; OUT=draft_scripts/anchor_eval/$TAG; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=${GPU:-0}
for ax in x y z; do case $ax in x) S=0.2,0,0;; y) S=0,0.2,0;; z) S=0,0,0.2;; esac
  SM_SPLIT=test SM_SHIFT=$S $PY draft_scripts/anchor_response.py $CK $PACK 12 2>&1 | grep -v Warning > $OUT/anchor_resp_$ax.log; done
SM_NOVIDEO=1 SM_SPLIT=test $PY draft_scripts/sample_merged.py $CK $PACK $OUT/heldout 12 2>&1 | grep -v Warning > $OUT/heldout.log
bash draft_scripts/run_pos_inloop.sh $CK $PACK $TAG ${GPU:-0} > $OUT/tasks.log 2>&1
echo "== $TAG"; for f in anchor_resp_x anchor_resp_y anchor_resp_z heldout; do grep "^MED" $OUT/$f.log | cut -c1-240; done
grep -v "^==\|\[task\]\|guidance at\|\[diag\]" $OUT/tasks.log | cut -c1-330
