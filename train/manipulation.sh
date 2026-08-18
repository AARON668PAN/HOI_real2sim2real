#!/usr/bin/env bash
# 抓取/操作模型（manipulation）。当前最优配方 = hu_d04_v14b_fast，
# held-out 0.12536 @ 20k 步 / 32 分钟单卡 —— 实测优于 batch 32 + lr 2e-4 + 80k 的
# 慢配方（0.18222 / 72 分钟），见 2026-08-11 的对比。
#
# 它被告知什么：物体的整条位姿轨迹（--full-object）、第 0 帧整身姿势（--start-pose，
# 20% dropout）、BPS 物体形状、CLIP 文本。它生成：机器人全身 + 手腕/脚底接触标签。
# 与导航模型的分工见 ../pipeline/README.md。
#
# 用法（在 gpu5090 上，经 scripts/remote.sh）：
#   bash scripts/remote.sh sync
#   bash scripts/remote.sh run manip 'bash train/manipulation.sh'
# 本地直跑也行：bash train/manipulation.sh
#
# 覆盖任何一项：EXP=my_run STEPS=40000 bash train/manipulation.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../hoifhli_release"

EXP=${EXP:-manip_$(date +%m%d_%H%M)}
DATA=${DATA:-./data/hu_d04_v7}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-128}
LR=${LR:-4e-4}

python -m manip.coarsenet.train_coarsenet \
  --data-folder "$DATA" --exp-name "$EXP" --project ./experiments \
  --conditional --full-object --start-pose --use-bps \
  --batch-size "$BATCH" --lr "$LR" --steps "$STEPS" \
  --loss-w-feet 3.0 --loss-w-pose 0.5 --loss-w-obj-pts-in-hand 0.5 --feet-gt-gate \
  --log-every 200 --val-every 500 --val-batches 20 --save-every 2500 \
  "$@"
