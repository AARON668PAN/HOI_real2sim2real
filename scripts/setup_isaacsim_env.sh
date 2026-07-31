#!/usr/bin/env bash
# Isaac Sim 6.0.1.0 in its own conda env, on gpu5090. Reproduces what was done by hand.
#
#   bash scripts/setup_isaacsim_env.sh            # local
#   ssh gpu5090 'bash /root/HOI_real2sim2real/scripts/setup_isaacsim_env.sh'
#
# Deliberately separate from the `hoi` env: Isaac Sim 6.0 requires Python 3.12 and
# torch 2.11, while the retargeting/training stack is pinned to Python 3.11 and torch
# 2.7.1. Installing them together breaks both.
#
# Driver: do NOT upgrade past 580. The 6.0 docs list 580.95.05 as the tested version,
# and there is an open issue where 595.79 makes Isaac Sim stop detecting CUDA devices
# (isaac-sim/IsaacSim#537). gpu5090 runs 580.126.09 and works; measured, not assumed.
#
# Takes ~30 min, ~39 GB. The download is the bottleneck: this link is ~100 Mbps and
# isaacsim-extscache-kit alone is a 5.9 GB wheel.
set -euo pipefail

ENV=${1:-isaacsim}
CONDA_SH=${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}
[ -f "$CONDA_SH" ] || CONDA_SH=/home/limx/miniforge3/etc/profile.d/conda.sh
source "$CONDA_SH"

say() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$1"; }

say "env $ENV (python 3.12 -- required by Isaac Sim 6.0)"
conda create -n "$ENV" python=3.12 -y -q
conda activate "$ENV"

say "torch 2.11.0 (cu128)"
pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

say "isaacsim 6.0.1.0 -- the ~39 GB step"
pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com

# Without this, SimulationApp segfaults during startup (exit 139).
#
# Kit ends up with the system libstdc++ resolved first. On Ubuntu 22.04 that is GCC 11's,
# which provides CXXABI up to 1.3.13 -- but conda-forge's icu 78 in this env needs
# CXXABI_1.3.15. omni.kit.test then fails to import, which cascades through
# omni.kit.actions.core -> omni.kit.commands -> omni.usd and ends in a segfault.
#
# A process gets exactly one libstdc++.so.6, and the first one loaded wins for everything
# that follows. RPATH is not enough -- it only affects the search path when resolving a
# given library's own dependencies, and loses if something pulled the system copy in
# first. LD_PRELOAD is loaded ahead of every other shared object by definition, so it is
# the only setting that makes this deterministic. Scoped to this env: `conda deactivate`
# restores the previous value, so the `hoi` and `train` envs are untouched.
say "libstdc++ activation hook"
A="$CONDA_PREFIX/etc/conda/activate.d"; D="$CONDA_PREFIX/etc/conda/deactivate.d"
mkdir -p "$A" "$D"
cat > "$A/zz_libstdcxx.sh" <<'HOOK'
export R2SR_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export R2SR_OLD_LD_PRELOAD="${LD_PRELOAD:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
HOOK
cat > "$D/zz_libstdcxx.sh" <<'HOOK'
export LD_LIBRARY_PATH="${R2SR_OLD_LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${R2SR_OLD_LD_PRELOAD:-}"
unset R2SR_OLD_LD_LIBRARY_PATH R2SR_OLD_LD_PRELOAD
HOOK

say "done -- verify with:"
cat <<'EOF'
  conda activate isaacsim
  python -c "import isaacsim"        # first run prompts for the NVIDIA Omniverse EULA
  python scripts/isaac_smoke.py      # headless RTX render, should step 10 frames
EOF
