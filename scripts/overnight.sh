#!/usr/bin/env bash
# Unattended run: finish the download, build every object's assets, then retarget the
# whole OMOMO corpus onto HU_D04.
#
# Stages are ordered so the valuable part lands first. Originals for all 13 objects is
# ~4400 trajectories, already more than twice the published G1 set; the augmentation
# pass afterwards is a bonus that can be interrupted without losing anything.
#
#   nohup bash scripts/overnight.sh > <log> 2>&1 &
set -uo pipefail

ROOT=/home/limx/HOI_real2sim2real
source /home/limx/miniforge3/etc/profile.d/conda.sh
conda activate hoi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$ROOT"

stamp() { date '+%F %T'; }
say() { echo "[$(stamp)] $*"; }

say "=== stage 1: wait for the OMOMO download"
while pgrep -f "scripts/fetch_omomo.py" >/dev/null; do
  say "  downloading: $(find data/omomo_source -name '*.pt' | wc -l)/4421"
  sleep 120
done
say "  download finished: $(find data/omomo_source -name '*.pt' | wc -l)/4421 sequences"

# The fetch script retries internally, but a hard failure would leave gaps; one more
# pass costs nothing when everything is already local.
say "=== stage 2: top up anything the download missed"
python scripts/fetch_omomo.py --attempts 6 2>&1 | grep -vE "%\|" | tail -3

say "=== stage 3: object assets and robot+object scenes"
python scripts/make_object_assets.py
python scripts/make_hu_d04_models.py 2>&1 | grep -E "SCENE|MJCF|URDF"

say "=== stage 4: retarget every object (originals)"
python scripts/batch_retarget.py --max-workers 20

say "=== stage 5: second pass for anything that failed transiently"
python scripts/batch_retarget.py --max-workers 20

say "=== stage 6: augmentation for largebox (the object CoarseNet is ported against)"
python scripts/batch_retarget.py --objects largebox --max-workers 20 --augmentation

say "=== done"
find data/hu_d04_retargeted -name '*.npz' | wc -l | xargs -I{} echo "total trajectories: {}"
