#!/usr/bin/env bash
# Set up a working copy: the dataset, the model files, and the one symlink the training
# code needs. Run from the repository root.
#
# The upstream code is NOT fetched here -- `holosoma/` and `hoifhli_release/` are vendored
# into this repository (hard fork). See README.md for where they came from and the
# licence constraint that keeps this repository private.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() { printf '\n=== %s\n' "$1"; }

step "checking the vendored upstream is present"
for d in holosoma hoifhli_release; do
  [ -d "$d" ] || { echo "$d/ is missing -- it is vendored, so this is a broken checkout" >&2; exit 1; }
done
echo "ok"

step "robot meshes for g1 / h1 / t1"
# 283 MB of meshes for robots this project never retargets to, so they are gitignored
# rather than vendored. Nothing here needs them; fetch only if you want those robots.
M=holosoma/src/holosoma_retargeting/holosoma_retargeting/models
if [ -d "$M/g1" ]; then
  echo "present"
else
  echo "absent (fine -- only hu_d04 is used). To get them:"
  echo "  git clone https://github.com/amazon-far/holosoma /tmp/hs && \\"
  echo "    cp -r /tmp/hs/src/holosoma_retargeting/holosoma_retargeting/models/{g1,h1,t1} $M/"
fi

step "generating robot and object models"
# Derived from the meshes and URDFs, so regenerated rather than committed.
python scripts/make_hu_d04_models.py
python scripts/make_object_assets.py

step "linking coarsenet into hoifhli_release/manip/coarsenet"
# A symlink rather than a copy, so there is one source of truth to edit. The import
# path stays manip.coarsenet.*, which is what lets this code reuse the upstream model classes.
if [ ! -e hoifhli_release/manip/coarsenet ]; then
  ln -s ../../coarsenet hoifhli_release/manip/coarsenet
fi
ls -l hoifhli_release/manip/coarsenet

step "OmniRetarget_Dataset (~773 MB)"
if [ ! -d data/OmniRetarget_Dataset ]; then
  mkdir -p data
  if ! command -v git-lfs >/dev/null; then
    echo "git-lfs is required: apt install git-lfs && git lfs install" >&2
    exit 1
  fi
  git lfs install
  git clone https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset data/OmniRetarget_Dataset
else
  echo "already present, skipping"
fi

cat <<'EOF'

=== done

Two conda environments, because their dependencies conflict:

  hsretarget   retargeting + rendering (mujoco, holosoma_retargeting)
  hoifhli      CoarseNet training (torch, pytorch3d, pytorch_kinematics)

See README.md for how to build them and what to run next.
EOF
