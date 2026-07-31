#!/usr/bin/env bash
# Re-retarget the 12 non-largebox objects, now that their meshes are metric.
#
# The first attempt used captured_objects/, whose meshes share the OMOMO topology but
# not its scale -- largebox came out 2.86x oversized there, plasticbox 22 m across. The
# solver still ran, it just solved against the wrong object: interaction-mesh cost was
# 15-300x the largebox baseline of 0.68, and three objects failed outright. Those 2083
# trajectories are quarantined under data/hu_d04_retargeted_WRONG_OBJECT_SCALE/.
#
# With metric meshes from eden_omomo's objects/ tree, monitor went from infeasible at
# frame 48 (cost 11.2) to a complete solve at cost 0.523.
#
# Two passes, because the right non-penetration tolerance is not the same everywhere:
#   1. the 1 mm default, which is what keeps a carried box out of the torso
#   2. 5 cm for whatever failed -- sitting motions start with the feet a few centimetres
#      into the ground plane, and foot sticking pins their XY so the solver cannot lift
#      them in one step. whitechair: infeasible at frame 4 -> complete, cost 0.453.
#
#   nohup bash scripts/rerun_objects.sh > <log> 2>&1 &
set -uo pipefail

ROOT=/home/limx/HOI_real2sim2real
source /home/limx/miniforge3/etc/profile.d/conda.sh
conda activate hoi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$ROOT"

say() { echo "[$(date '+%F %T')] $*"; }
OBJECTS="woodchair whitechair largetable smalltable floorlamp suitcase tripod trashcan smallbox clothesstand plasticbox monitor"

say "=== waiting for the largebox augmentation to release the cores"
while pgrep -f "scripts/batch_retarget.py" >/dev/null; do
  say "  largebox: $(ls data/hu_d04_retargeted/largebox/*.npz 2>/dev/null | wc -l) files"
  sleep 120
done
say "  largebox finished at $(ls data/hu_d04_retargeted/largebox/*.npz 2>/dev/null | wc -l) files"

say "=== pass 1: default 1 mm penetration tolerance"
python scripts/batch_retarget.py --objects $OBJECTS --max-workers 20

say "=== pass 2: 5 cm tolerance for whatever pass 1 left behind"
python scripts/batch_retarget.py --objects $OBJECTS --max-workers 20 --pen-tol 0.05

say "=== pass 3: augmentation, five variants each"
for obj in $OBJECTS; do
  n=$(ls "data/hu_d04_retargeted/$obj"/*_original.npz 2>/dev/null | wc -l)
  [ "$n" = "0" ] && { say "  $obj: no originals, skipped"; continue; }
  say "  $obj: augmenting $n originals"
  python scripts/batch_retarget.py --objects "$obj" --augmentation --max-workers 20
done

say "=== done"
find data/hu_d04_retargeted -name '*.npz' | wc -l | xargs -I{} echo "total trajectories: {}"
for d in data/hu_d04_retargeted/*/; do
  n=$(ls "$d"/*.npz 2>/dev/null | wc -l)
  [ "$n" != "0" ] && echo "  $(basename "$d"): $n"
done
