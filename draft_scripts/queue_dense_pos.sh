#!/bin/bash
# Server-side queue (py_limx, nohup): wait for both waypoint_dense_pos trainings, then run
# the in-loop designed tasks (DENSE=1) and the standard eval (DENSE=1 WPROT=0) for each.
#   nohup bash draft_scripts/queue_dense_pos.sh > draft_scripts/anchor_eval/queue_dense_pos.out 2>&1 &
cd ~/projects/HOID
until [ -f HOI/ckpts/waypoint_dense_pos_bgl40k/model-40000.pt ] && [ -f HOI/ckpts/waypoint_dense_pos_cube40k/model-40000.pt ] \
      && ! pgrep -f "[H]OI.train.*waypoint_dense_pos" >/dev/null; do sleep 30; done
echo "== dense_pos trainings done $(date +%H:%M)"
for t in bgl cube; do grep "HELD-OUT" HOI/ckpts/train_dense_pos_${t}40k.log | tail -1 | cut -c1-120; done
DENSE=1 bash draft_scripts/run_pos_inloop.sh HOI/ckpts/waypoint_dense_pos_bgl40k/model-best.pt data/trainsets/bones_grail_limx dpos_bgl_inloop 3 > draft_scripts/anchor_eval/dpos_bgl_inloop.out 2>&1 &
DENSE=1 bash draft_scripts/run_pos_inloop.sh HOI/ckpts/waypoint_dense_pos_cube40k/model-best.pt data/trainsets/bones_grail_limx_cube dpos_cube_inloop 4 > draft_scripts/anchor_eval/dpos_cube_inloop.out 2>&1 &
env GPU=2 REPLACE=1 DENSE=1 WPROT=0 PACK=data/trainsets/bones_grail_limx bash draft_scripts/eval_anchor_ckpt.sh HOI/ckpts/waypoint_dense_pos_bgl40k/model-best.pt dpos_bgl > draft_scripts/anchor_eval/dpos_bgl.out 2>&1 &
env GPU=5 REPLACE=1 DENSE=1 WPROT=0 PACK=data/trainsets/bones_grail_limx_cube bash draft_scripts/eval_anchor_ckpt.sh HOI/ckpts/waypoint_dense_pos_cube40k/model-best.pt dpos_cube > draft_scripts/anchor_eval/dpos_cube.out 2>&1 &
wait
echo "== dense_pos evals done $(date +%H:%M)"
for t in dpos_bgl_inloop dpos_cube_inloop; do echo "## $t"; grep -v Warning draft_scripts/anchor_eval/$t.out | grep -E "^==|^pos_|^ +box|Traceback|Error|start pose from" | cut -c1-300; done
for t in dpos_bgl dpos_cube; do echo "## $t"; grep -v Warning draft_scripts/anchor_eval/$t.out | grep -E "^MED|^==|^--|\[diag\] palm|Traceback" | cut -c1-230; done
echo "== QUEUE_END"
