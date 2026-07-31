#!/usr/bin/env bash
# Second pass: the rot/trans variants for everything the first pass retargeted.
#
# Both bugs that killed augmentation overnight are fixed (the parallel driver's
# config/instance variable shadowing, and scipy's tightened from_euler shape rule), so
# each original now yields five variants -- rot_0, rot_1, trans_0, trans_1, trans_2 --
# the same set the published G1 dataset ships.
#
# largebox goes first: it is the object the CoarseNet port is built against.
#
#   nohup bash scripts/augment_all.sh > <log> 2>&1 &
set -uo pipefail

ROOT=/home/limx/HOI_real2sim2real
source /home/limx/miniforge3/etc/profile.d/conda.sh
conda activate hoi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$ROOT"

say() { echo "[$(date '+%F %T')] $*"; }

say "=== largebox first"
python scripts/batch_retarget.py --objects largebox --augmentation --max-workers 20

say "=== everything else, largest first"
for obj in woodchair largetable smalltable floorlamp suitcase tripod smallbox clothesstand plasticbox; do
  n=$(ls "data/hu_d04_retargeted/$obj"/*_original.npz 2>/dev/null | wc -l)
  [ "$n" = "0" ] && { say "  $obj: nothing to augment"; continue; }
  say "  $obj: $n originals"
  python scripts/batch_retarget.py --objects "$obj" --augmentation --max-workers 20
done

say "=== done"
find data/hu_d04_retargeted -name '*.npz' | wc -l | xargs -I{} echo "total trajectories: {}"
for d in data/hu_d04_retargeted/*/; do
  n=$(ls "$d"/*.npz 2>/dev/null | wc -l)
  [ "$n" != "0" ] && echo "  $(basename "$d"): $n"
done
