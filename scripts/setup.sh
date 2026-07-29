#!/usr/bin/env bash
# Fetch the upstream repositories and the dataset, and wire the G1 code into
# hoifhli_release. Run from the repository root.
#
# Nothing here is vendored: hoifhli_release ships no licence, and the OmniRetarget
# dataset is 773 MB. Both are pulled from their own sources at the commits this port
# was developed against.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HOIFHLI_COMMIT=2f16006d249acff0e79ec3429a993c086ccc54d4
HOLOSOMA_COMMIT=5b61d5768bc8e44710e2983db6263e174193981c

step() { printf '\n=== %s\n' "$1"; }

step "hoifhli_release (HLI / CoarseNet)"
if [ ! -d hoifhli_release ]; then
  git clone https://github.com/zhenkirito123/hoifhli_release.git
  git -C hoifhli_release checkout "$HOIFHLI_COMMIT"
  # RTX 5090 / recent-PyTorch fixes; see patches/SETUP_RTX5090.md for what and why.
  git -C hoifhli_release apply "$ROOT/patches/hoifhli_rtx5090.patch"
else
  echo "already present, skipping"
fi

step "holosoma (OmniRetarget retargeting)"
if [ ! -d holosoma ]; then
  git clone https://github.com/amazon-far/holosoma.git
  git -C holosoma checkout "$HOLOSOMA_COMMIT"
else
  echo "already present, skipping"
fi

step "linking g1_coarsenet into hoifhli_release/manip/g1"
# A symlink rather than a copy, so there is one source of truth to edit. The import
# path stays manip.g1.*, which is what lets this code reuse the upstream model classes.
if [ ! -e hoifhli_release/manip/g1 ]; then
  ln -s ../../g1_coarsenet hoifhli_release/manip/g1
fi
ls -l hoifhli_release/manip/g1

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
