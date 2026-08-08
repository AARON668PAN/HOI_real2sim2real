#!/bin/bash
# 生成完整数据集。为 gpu5090 (192 核) 写的，但不依赖那台机器 —— 它 cd 到自己所在的仓库。
#
# 放在 scripts/ 里是必须的：remote.sh sync 带 --delete，任何 scp 到远端仓库根、
# 又不在本地树里的文件，下一次 sync 就会被删掉。
#
#   pass 0  基准解  GRAB/ParaHome 无 lift 无 aug -> 它们自己的 nominal（OMOMO 用上游的）
#   pass 1  网格    OMOMO: 高度 {20,30,40} x 旋转 {-45,-20,0,+20,+45} = 15
#                   GRAB/ParaHome: 旋转 5 种（高度轴对桌面物体不成立）
#   pass 2  post-IK  只覆盖 OMOMO（build_targets 只读 omomo_source）
#
# 每一 pass 都跳过已存在的输出，所以中断后重跑即可续。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ~/miniforge3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate hoi
PY=python
W=${W:-180}

# One BLAS thread per worker. Each worker solves a small QP where intra-worker parallelism
# buys nothing, and without this every one of the 180 of them starts a thread pool sized to
# the whole machine: measured on gpu5090, 192 cores at 99.6% utilisation with a load average
# of 6668, i.e. thirty-odd runnable threads per core, all of it context switching.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MUJOCO_GL=egl
LOG="$PWD/.remote-logs/gen.log"
mkdir -p "$(dirname $LOG)"; : > $LOG
say(){ echo "$(date +%H:%M:%S) $*" | tee -a $LOG; }

OM="t2_inplace_bimanual_lift:omomo t4_walk_bimanual_lift:omomo"
GP="t1_inplace_onehand_pnp:grab t1_inplace_onehand_pnp:parahome
    t2_inplace_bimanual_lift:parahome t3_walk_onehand_pnp:grab
    t3_walk_onehand_pnp:parahome t4_walk_bimanual_lift:parahome"

say "===== pass 0  基准解 (GRAB/ParaHome)"
for tc in $GP; do
  t=${tc%%:*}; c=${tc##*:}
  say "  $t / $c"
  $PY scripts/retarget_tasks.py --task $t --corpus $c -n 999999 --workers $W \
      --suffix _base >> $LOG 2>&1 || say "  !! $t/$c rc=$?"
done

say "===== pass 1a  OMOMO 网格 15 变体"
for h in 20 30 40; do
  for s in spin-45 spin-20 original spin+20 spin+45; do
    tag="_h${h}_${s/original/spin0}"; tag=${tag/spin/s}
    for tc in $OM; do
      t=${tc%%:*}; c=${tc##*:}
      say "  $t/$c  高度$h  $s  -> $tag"
      A=""; [ "$s" != "original" ] && A="--aug $s"
      $PY scripts/retarget_tasks.py --task $t --corpus $c -n 999999 --workers $W \
          --lift 0.$h --blend 0.75 $A --suffix "$tag" >> $LOG 2>&1 || say "  !! rc=$?"
    done
  done
done

say "===== pass 1b  GRAB/ParaHome 旋转 5 变体"
for s in spin-45 spin-20 original spin+20 spin+45; do
  tag="_${s/original/spin0}"; tag=${tag/spin/s}
  for tc in $GP; do
    t=${tc%%:*}; c=${tc##*:}
    if [ "$s" = "original" ]; then continue; fi   # 基准解就是 spin0
    say "  $t/$c  $s -> $tag"
    $PY scripts/retarget_tasks.py --task $t --corpus $c -n 999999 --workers $W \
        --aug $s --nominal-dir data/hu_d04_tasks/$t --nominal-suffix _base \
        --suffix "$tag" >> $LOG 2>&1 || say "  !! rc=$?"
  done
done

say "===== pass 2  post-IK (OMOMO)"
$PY scripts/batch_ik.py --workers $W >> $LOG 2>&1 || say "  !! post-IK rc=$?"
say "ALL DONE"
