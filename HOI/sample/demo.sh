#!/bin/bash
# The adopted chain on four designed tasks, from a clean checkout:
#   sparse position waypoints (frame 0 / every 30th / last) -> in-loop guided sampling
#   -> 4 Hz zero-phase post-filter -> arm-IK finish for the end palm attitude
#   -> one 2x2 video of the final trajectories + a number sheet.
#
#   bash HOI/sample/demo.sh <ckpt.pt> <pack_dir> [end_palm_normal] [name]
#
#   end_palm_normal   demanded palm direction at the last frame, world xyz
#                     (default 0,0,-1 = palm down; "none" skips the IK finish)
#   name              output folder under data/anchor_eval/demo/ (default demo)
#   TASKS="name dx dy dz|..."   the tasks (metres over 4 s; x forward, y left, z up);
#                     default: four -- fwd20 right25 up25 | right40 up25 | left30 up25 | fwd30 up40
#   GPUS="0,1"        GPUs to spread the tasks over (default 0)   FILTER_HZ=0 skips the filter
#
# Needs: MuJoCo + torch env (environment.yml); ffmpeg if present, imageio otherwise.
# Output: data/anchor_eval/demo/<name>/<task>/{raw,filt,ik}/ (npz + waypoints.mp4), demo.mp4, metrics.txt
set -eu
HOID=$(cd "$(dirname "$0")/../.." && pwd); cd "$HOID"
CK=${1:?ckpt}; PACK=${2:?pack}; NORMAL=${3:-0,0,-1}; NAME=${4:-demo}
PY=${PY:-python}; export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
FILTER_HZ=${FILTER_HZ:-4}; IFS=',' read -ra GPU <<< "${GPUS:-0}"
TASKS=${TASKS:-"f20r25u25 0.20 -0.25 0.25|r40u25 0 -0.40 0.25|l30u25 0 0.30 0.25|f30u40 0.30 0 0.40"}
OUT=data/anchor_eval/demo/$NAME; mkdir -p $OUT
$PY -c "import sys; sys.path.insert(0, '.'); from retargeting.utils.fakebox import ensure_fakebox_assets; ensure_fakebox_assets('fakebox_cube')"

one() {  # name dx dy dz gpu  -> $OUT/<name>/{raw,filt,ik}, prints the step log to <name>.log
  local n=$1 dx=$2 dy=$3 dz=$4 gpu=$5 d=$OUT/$1; mkdir -p $d/raw $d/filt $d/ik
  {
  echo "== sample $n: dx $dx dy $dy dz $dz"
  CUDA_VISIBLE_DEVICES=$gpu TASK_OUT=$d/raw TASK_OBJS=fakebox_cube TASK_HAND=left TASK_LEVEL=1 TASK_BATCH=${TASK_BATCH:-256} \
    TASK_START_QPOS=HOI/sample/start_pose/pick2_open0.15_qpos.npz \
    $PY HOI/sample/task_pass.py $CK $PACK $dx $dy $dz 4.0 2>&1 | grep -v Warning | grep -E "waypoints at|guidance at|\[diag\]" || true
  local last=$d/raw/task_pass_fakebox_cube.npz
  if [ "$FILTER_HZ" != "0" ]; then
    echo "== filter $n ($FILTER_HZ Hz)"; $PY HOI/sample/filter_traj.py $last $d/filt/task_pass_fakebox_cube.npz --hz $FILTER_HZ 2>&1 | grep -v Warning
    last=$d/filt/task_pass_fakebox_cube.npz
  fi
  if [ "$NORMAL" != "none" ]; then
    echo "== IK finish $n: end palm normal $NORMAL"; $PY HOI/sample/palm_ik_finish.py $last $d/ik/task_pass_fakebox_cube.npz --normal $NORMAL 2>&1 | grep -v Warning
    last=$d/ik/task_pass_fakebox_cube.npz
  fi
  cp $last $d/final.npz
  $PY HOI/sample/task_vis_waypoints.py $d/final.npz $d/final 2>&1 | grep -v Warning | tail -1
  } > $d.log 2>&1
}

i=0; NAMES=""
IFS='|' read -ra LIST <<< "$TASKS"
for cfg in "${LIST[@]}"; do set -- $cfg; NAMES="$NAMES $1"
  one $1 $2 $3 $4 ${GPU[$((i % ${#GPU[@]}))]} & i=$((i + 1))
  [ $((i % ${#GPU[@]})) -eq 0 ] && wait
done; wait
cat $OUT/*.log | grep -E "^==|before|after|wrote" | cut -c1-200

echo "== numbers (final trajectories)"
for n in $NAMES; do mkdir -p $OUT/final_$n; cp $OUT/$n/final.npz $OUT/final_$n/task_pass_fakebox_cube.npz; done
$PY HOI/sample/traj_metrics.py $OUT $(for n in $NAMES; do echo -n "final_$n "; done) 2>&1 | grep -v Warning | tee $OUT/metrics.txt
rm -rf $OUT/final_*

VIDS=$(for n in $NAMES; do echo -n "$OUT/$n/final.mp4 "; done); K=$(echo $NAMES | wc -w); COLS=$(( K > 2 ? 2 : K ))
if command -v ffmpeg >/dev/null && [ $K -eq 4 ]; then
  ffmpeg -y -loglevel error $(for v in $VIDS; do echo -n "-i $v "; done) -filter_complex "[0:v][1:v]hstack[t];[2:v][3:v]hstack[b];[t][b]vstack" -c:v libx264 -pix_fmt yuv420p -crf 23 $OUT/demo.mp4
else
  $PY HOI/sample/hstack_videos.py $OUT/demo.mp4 $VIDS --cols $COLS
fi
echo; echo "video: $OUT/demo.mp4"; echo "open:  xdg-open $HOID/$OUT/demo.mp4"
