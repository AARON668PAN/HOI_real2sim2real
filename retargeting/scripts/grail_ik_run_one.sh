#!/bin/bash
# One GRAIL clip through the v9 chain: attach-hand SQP -> locked-grasp layer -> measure -> human render -> target sheet -> overlay video.
# usage: [NORENDER=1] retargeting/scripts/grail_ik_run_one.sh <seq> [out_tag]   (NORENDER: stop after measure)     (cwd = HOID/; results in data/processed/v1/grail_ik_<tag>{_sqp,}/ and .../vis/)
seq=$1; tag=${2:-v9_multi}
HOID=$(cd "$(dirname "$0")/../.." && pwd); cd $HOID
# python: $PY if set, else the first env that has torch (py_limx: hoi3090; local: hoi)
if [ -z "$PY" ]; then for c in $HOME/miniforge3/envs/hoi3090/bin/python $HOME/miniforge3/envs/hoi/bin/python; do [ -x "$c" ] && $c -c "import torch" 2>/dev/null && PY=$c && break; done; fi
echo "python: $PY"
export MUJOCO_GL=disable OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=   # CPU only: 48 parallel SMPL-X forwards OOM the GPU
SQP=data/processed/v1/grail_ik_${tag}_sqp; OUT=data/processed/v1/grail_ik_${tag}; VIS=$OUT/vis; mkdir -p $VIS $OUT/logs
{
$PY retargeting/scripts/grail_ik_pilot.py $seq --lock-face --w-palm 2.0 --attach-hand --out $SQP 2>&1 | tr '\r' '\n' | grep -i "attach_hand\|\-> data\|skip\|error\|traceback" | cut -c1-200
$PY retargeting/scripts/grail_ik_v8.py $seq --src $SQP --out $OUT --seed auto --inface center 2>&1 | grep -i "\-> \|error\|traceback" | sed 's/.*face/face/' | cut -c1-200
$PY retargeting/scripts/grail_ik_measure.py $OUT/$seq.npz 2>&1 | grep -v Warning
if [ -n "$NORENDER" ]; then echo "DONE $seq"; exit 0; fi
$PY retargeting/scripts/grail_attach_vis.py $seq $VIS/human_attach_$seq.png 2>&1 | grep "palm->box\|accel"
w=$($PY -c "import json;m=json.load(open('$OUT/${seq}_meta.json'));a,b=m['window'];print(a-8,a,a+8,a+36,(a+b)//2,b-40,b-5)")
$PY retargeting/scripts/grail_ik_target_vis.py $OUT/$seq.npz $OUT/${seq}_meta.json $VIS/sheet_$seq qpos $w 2>&1 | grep -i "error"; cp $VIS/sheet_$seq/target_${seq}_qpos_sheet.png $VIS/target_v9_${seq}_sheet.png
xml=$($PY -c "import json;m=json.load(open('$OUT/${seq}_meta.json'));print('retargeting/models/hu_d04/hu_d04_31dof_w_'+m['proxy']+'.xml')")
MUJOCO_GL=egl $PY retargeting/scripts/grail_overlay_render.py $OUT/$seq.npz $VIS ik9 $xml 2>&1 | grep -i "error" | head -2
echo "DONE $seq"
} > $OUT/logs/$seq.log 2>&1
