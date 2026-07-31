#!/usr/bin/env bash
# Full-corpus retargeting on the pinned config, staged so the dataset is usable as early
# as possible rather than only at the very end.
#
# Order is deliberate:
#   1. originals for ALL 13 objects  (~3.5-4 h)  -> a complete, trainable dataset
#   2. retry stragglers at 5 cm penetration tolerance -- the sit-down / lift-from-floor
#      clips start with the human's feet a few cm inside the ground plane and the 1 mm
#      default cannot lift them in one step
#   3. arm post-IK on the three thin-pole objects (~30 min) -> fixes hand contact
#   4. augmentation x5 (~18 h) -> runs into the next day; everything above is already
#      usable if this is still going or gets interrupted
#
# Config is whatever the code currently defaults to: wrists clamped, 300 object samples,
# one-sided floor bound (pinned in batch_retarget.py's FOOT_FLOOR).
#
#   nohup bash scripts/retarget_all.sh > /tmp/retarget_all.log 2>&1 &
set -uo pipefail

ROOT=/home/limx/HOI_real2sim2real
source /home/limx/miniforge3/etc/profile.d/conda.sh
conda activate hoi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$ROOT"

W=20
OBJECTS="largebox tripod whitechair woodchair smalltable clothesstand floorlamp largetable suitcase trashcan plasticbox smallbox monitor"
# Measured earlier: these three go infeasible at the 1 mm default on at least some clips.
IK_OBJECTS="floorlamp clothesstand tripod"

say() { echo "[$(date '+%F %T')] $*"; }
count() { find data/hu_d04_retargeted -name "$1" 2>/dev/null | wc -l; }

say "=== stage 1/4: originals, all 13 objects, default 1 mm tolerance"
python scripts/batch_retarget.py --objects $OBJECTS --max-workers $W
say "    stage 1 done: $(count '*_original.npz') originals on disk"

say "=== stage 2/4: retry whatever is missing at 5 cm tolerance"
python scripts/batch_retarget.py --objects $OBJECTS --max-workers $W --pen-tol 0.05
say "    stage 2 done: $(count '*_original.npz') originals on disk"

say "=== stage 3/4: arm post-IK on $IK_OBJECTS (others are below the 8 cm threshold)"
python scripts/batch_postprocess_ik.py --root data/hu_d04_retargeted \
  --objects $IK_OBJECTS --workers $W
say "    stage 3 done"

say "=== checkpoint: dataset is trainable from here on"
for d in data/hu_d04_retargeted/*/; do
  n=$(ls "$d"*_original.npz 2>/dev/null | wc -l)
  [ "$n" != "0" ] && say "      $(basename "$d"): $n originals"
done

say "=== stage 4/4: augmentation x5 (long; safe to interrupt)"
for obj in $OBJECTS; do
  n=$(ls "data/hu_d04_retargeted/$obj"/*_original.npz 2>/dev/null | wc -l)
  [ "$n" = "0" ] && { say "    $obj: no originals, skipped"; continue; }
  say "    $obj: augmenting $n originals"
  python scripts/batch_retarget.py --objects "$obj" --augmentation --max-workers $W
done
say "    stage 4 done"

say "=== all stages complete"
say "total clips: $(count '*.npz')"
for d in data/hu_d04_retargeted/*/; do
  n=$(ls "$d"*.npz 2>/dev/null | wc -l)
  [ "$n" != "0" ] && say "    $(basename "$d"): $n"
done
