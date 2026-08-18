#!/usr/bin/env bash
# 导航模型（navigation）。--nav 预设 = 换 conditioning mask 的同一个 CoarseNet：
# 给第 0 帧整身姿势、最后一个真实帧的整身姿势（keyframe，20% dropout）、每 30 帧的
# root 位置+朝向、物体位姿；生成中间的全身行走。给定项在采样时逐步硬替换，
# 所以命中是精确的（实测 24 条样本五项条件全部 0.0000 误差）。
#
# 系列记录（held-out 数字不跨 --min-disp 可比，滑行比在同一批 24 条留出片段上量，
# 可比）：
#   nav_v1   全部 25485 窗            held-out 0.0782   滑行比 0.304   ← 目前最好
#   nav_v2a  --min-disp 0.5, feet 3   held-out 0.129    滑行比 0.558   过滤帮了倒忙
#   nav_v2b  --min-disp 0.5, feet 10  held-out 0.137    滑行比 0.448   权重救回一点
#   真值 0.107
# 位移过滤是负结果：语料砍成 1/3 的代价压过了行走密度的收益 —— 被扔掉的低位移
# 窗口恰恰是学支撑接触的地方。缺省因此【不带】--min-disp（MIN_DISP=0.5 可复现
# v2）。真正的杠杆是语料本身：HumanML3D/AMASS（data/raw/humanml3d/，下载中）
# 重定向进来再训。
#
# 用法同 manipulation.sh：
#   bash scripts/remote.sh run nav 'bash train/navigation.sh'
#   EXP=nav_v3 MIN_DISP=0.5 FEET=3.0 bash train/navigation.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../hoifhli_release"

EXP=${EXP:-nav_$(date +%m%d_%H%M)}
DATA=${DATA:-./data/hu_d04_v7}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-128}
LR=${LR:-4e-4}
FEET=${FEET:-3.0}
MIN_DISP=${MIN_DISP:-0}

python -m manip.coarsenet.train_coarsenet \
  --data-folder "$DATA" --exp-name "$EXP" --project ./experiments \
  --nav --use-bps \
  --batch-size "$BATCH" --lr "$LR" --steps "$STEPS" ${MIN_DISP:+--min-disp "$MIN_DISP"} \
  --loss-w-feet "$FEET" --loss-w-pose 0.5 --feet-gt-gate \
  --log-every 200 --val-every 500 --val-batches 20 --save-every 2500 \
  "$@"
