#!/usr/bin/env bash
# Regenerate results/videos/ -- the clips scripts/report_hu_d04.py embeds.
#
# Those clips were rendered once from scratch directories and the directory was later
# emptied, so rebuilding the report produced a page full of "[missing]" placeholders.
# Every source npz is still on disk, so the fix is to make the mapping explicit and
# re-renderable rather than relying on whatever was lying around at the time.
#
#   bash scripts/rebuild_report_videos.sh
#
# One clip cannot be reproduced faithfully: hu_d04_woodchair_WRONGSCALE was solved against
# an object mesh that has since been replaced with the metric one, so its qpos is replayed
# in the corrected scene. The caption in the report says so.
set -uo pipefail
ROOT=/home/limx/HOI_real2sim2real
PKG=$ROOT/holosoma/src/holosoma_retargeting/holosoma_retargeting
SCRATCH=/tmp/claude-1000/-home-limx/8f2b9d25-eba3-44df-9940-0c8b99abfc74/scratchpad
VID=$ROOT/results/videos
source /home/limx/miniforge3/etc/profile.d/conda.sh
conda activate hoi
unset PYTHONPATH
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
cd "$ROOT"
mkdir -p "$VID" "$VID/logs"

R="python scripts/render_traj.py"
LIST=$(mktemp)

add() { echo "$*" >> "$LIST"; }
have() { [ -f "$1" ] || { echo "!! source gone: $1"; return 1; }; }

# -- the pinned pipeline, and the two variants it is compared against ---------
A=$ROOT/data/hu_d04_retargeted/largebox/sub3_largebox_003_original.npz
have "$A" && add "$R --npz $A --object largebox --label sub3_largebox_003 --view body --out $VID/hu_d04_retarget_sub3_largebox_003.mp4"

# The G1 reference has to come from the published dataset and the G1 scene, not from our
# own retarget of the same sequence name -- the whole point of the clip is that it is not
# ours. `render_traj.py` builds the scene path from the robot name, and G1's file is
# `g1_29dof_w_*`, so this one goes through the older renderer that takes an explicit
# --model, and needs --published because the HF files store the base quaternion first.
B=$ROOT/data/OmniRetarget_Dataset/robot-object/sub10_largebox_000_original.npz
have "$B" && add "python render_retarget.py --npz $B --published --width 520 --height 460 --model $PKG/models/g1/g1_29dof_w_largebox.xml --out $VID/real_sub10_largebox_000.mp4"

D=$SCRATCH/pipeline/lb2_default/sub3_largebox_003_original.npz
F=$SCRATCH/pipeline/lb2_footlock/sub3_largebox_003_original.npz
have "$D" && {
  add "$R --npz $D --object largebox --label 'default' --view body --out $VID/hu_d04_largebox_default_full.mp4"
  add "$R --npz $D --object largebox --label 'default' --view feet --foot-markers --out $VID/hu_d04_largebox_default_feet.mp4"
}
have "$F" && {
  add "$R --npz $F --object largebox --label 'two-sided pin' --view body --out $VID/hu_d04_largebox_footlock_full.mp4"
  add "$R --npz $F --object largebox --label 'two-sided pin' --view feet --foot-markers --out $VID/hu_d04_largebox_footlock_feet.mp4"
}

# -- whitechair: the sequence that was infeasible under the defaults ----------
for pair in "footlock:hu_d04_whitechair_footlock" "segscale:hu_d04_whitechair_segscale" \
            "newmodel/footlock:hu_d04_whitechair_fixed"; do
  src=$SCRATCH/${pair%%:*}/sub10_whitechair_000_original.npz
  have "$src" && add "$R --npz $src --object whitechair --label '${pair##*:}' --view body --out $VID/${pair##*:}.mp4"
done

M=$SCRATCH/scaletest/sub11_monitor_038_original.npz
have "$M" && add "$R --npz $M --object monitor --label 'metric mesh' --view body --out $VID/hu_d04_monitor_fixed.mp4"

W=$ROOT/data/hu_d04_retargeted_WRONG_OBJECT_SCALE/woodchair/sub12_woodchair_000_original.npz
have "$W" && add "$R --npz $W --object woodchair --label 'solved against a 2.9x mesh' --view body --out $VID/hu_d04_woodchair_WRONGSCALE.mp4"

G=$ROOT/results/hu_d04_generated/sample_0.npz
have "$G" && add "$R --npz $G --object largebox --label 'CoarseNet sample_0' --view body --out $VID/hu_d04_generated_smoke.mp4"

# -- whitechair with no foot sticking: regenerate rather than guess which
#    scratch directory it was, so the clip matches its caption exactly ---------
NL=$SCRATCH/rebuild_nolock
if [ ! -f "$NL/sub10_whitechair_000_original.npz" ]; then
  mkdir -p "$NL"
  ( cd "$PKG" && OMP_NUM_THREADS=1 python examples/robot_retarget.py \
      --data-path "$ROOT/data/omomo_source" --task-type object_interaction \
      --task-name sub10_whitechair_000 --data-format smplh --robot hu_d04 \
      --task-config.object-name whitechair --save-dir "$NL" \
      --retargeter.no-activate-foot-sticking \
      > "$VID/logs/nolock.log" 2>&1 ) || echo "!! nolock solve failed, see $VID/logs/nolock.log"
fi
have "$NL/sub10_whitechair_000_original.npz" && add "$R --npz $NL/sub10_whitechair_000_original.npz --object whitechair --label 'no foot sticking' --view body --out $VID/hu_d04_whitechair_nolock.mp4"

echo "=== $(wc -l < "$LIST") clips"
while IFS= read -r cmd; do
  ( eval "$cmd" > "$VID/logs/$(echo "$cmd" | grep -o '[^/]*\.mp4').log" 2>&1 \
      || echo "!! failed: $(echo "$cmd" | grep -o '[^/]*\.mp4')" ) &
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n; done
done < "$LIST"
wait
rm -f "$LIST"

echo "=== results/videos"
ls -la "$VID"/*.mp4 2>/dev/null | awk '{printf "  %-46s %6.0f KB\n", $9, $5/1024}'
