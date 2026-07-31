#!/usr/bin/env bash
# The `hoi` env -- retargeting, measurement, rendering, training. Mirrors the local one.
#
#   ssh gpu5090 'bash /root/HOI_real2sim2real/scripts/setup_server_env.sh'
#
# Staged, because the stages have very different risk. Stages 1-3 are ordinary wheels and
# unlock the work that actually wants this machine: retargeting is a per-frame CVXPY QP,
# so it is CPU-bound, and gpu5090 has 192 cores against the workstation's 24. Stage 5 is
# pytorch3d, which has no wheel for this combination and has to be compiled.
#
# pytorch3d is only ever used for `pytorch3d.transforms` -- the 6D rotation helpers in
# repr.py, dataset.py, train_coarsenet.py and sample_coarsenet.py. None of that touches
# its CUDA kernels, so it is built with FORCE_CUDA=0. That matters here because this box
# has no nvcc; a CUDA build would fail and a CPU build is sufficient for what is imported.
# Hiding the GPUs is what actually selects that -- see stage 5.
set -uo pipefail

ENV=${1:-hoi}
ROOT=${R2SR_REMOTE_ROOT:-/root/HOI_real2sim2real}
CONDA_SH=${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}
source "$CONDA_SH"

say() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$1"; }
ok()  { printf '    ok: %s\n' "$1"; }

say "stage 0: env $ENV (python 3.11, matching the workstation)"
conda create -n "$ENV" python=3.11 -y -q || true
conda activate "$ENV" || { echo "could not activate $ENV" >&2; exit 1; }
python -V

say "stage 1: torch 2.7.1 (cu128)"
# Pinned to the workstation's version. Not 2.11 -- that is the Isaac Sim env's, and
# pytorch3d 0.7.9 is not built against it.
#
# Served from the Aliyun mirror, not download.pytorch.org. This box already has Aliyun
# and Tsinghua configured as its pip index and pulls from them at ~130 Mbps, but passing
# --index-url replaces that config wholesale, so pointing it at pytorch.org bypassed the
# mirror and went to the origin at 1 Mbps -- 35 minutes in, torch still was not installed.
# TORCH_INDEX overrides this for a machine that is better off going direct.
TORCH_INDEX=${TORCH_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu128/}
pip install -q torch==2.7.1 torchvision==0.22.1 -f "$TORCH_INDEX" \
  || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('    torch', torch.__version__, 'cuda', torch.cuda.is_available())"

say "stage 2: retargeting + measurement + rendering"
pip install -q \
  "mujoco==3.11.0" "numpy==2.3.5" "scipy==1.17.1" \
  "cvxpy==1.9.2" "clarabel==0.11.1" \
  "imageio==2.37.4" "imageio-ffmpeg==0.6.0" \
  "trimesh==4.12.2" "tyro==1.0.15" "joblib==1.5.3"
# imageio-ffmpeg ships its own ffmpeg binary, which is why the missing system ffmpeg on
# this box does not block video writing.
python -c "import mujoco, cvxpy, imageio_ffmpeg; print('    mujoco', mujoco.__version__,
       '| ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())" 2>/dev/null || true

say "stage 3: holosoma_retargeting (editable, from the vendored source)"
pip install -q -e "$ROOT/holosoma/src/holosoma_retargeting"
python -c "import holosoma_retargeting; print('    holosoma_retargeting ok')"

say "stage 3 check: can this box actually retarget?"
cd "$ROOT"
MUJOCO_GL=egl python -c "
import mujoco, glob, numpy as np
f = sorted(glob.glob('data/hu_d04_retargeted/largebox/*_original.npz'))[0]
d = np.load(f); print('    clip', f.split('/')[-1], 'qpos', d['qpos'].shape)
m = mujoco.MjModel.from_xml_path(
    'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04/hu_d04_31dof_w_largebox.xml')
print('    mjcf nq', m.nq, '-> matches' if m.nq == d['qpos'].shape[1] else '-> MISMATCH')
" || echo "    !! retargeting stack not usable yet"

say "stage 4: training extras"
pip install -q setuptools wheel ninja "pytorch-kinematics" "smplx==0.1.28" "torchgeometry==0.1.2"
python -c "import pytorch_kinematics; print('    pytorch_kinematics ok')"

say "stage 5: pytorch3d (compiled, CPU-only -- no nvcc on this box)"
# Only needed for training/sampling. Everything above already works without it.
#
# CUDA_VISIBLE_DEVICES= is the part that matters. FORCE_CUDA=0 does not disable anything:
# pytorch3d's setup.py builds CUDA extensions when torch.cuda.is_available() *or* the
# force flag is set, and with 8 cards visible the first half is true regardless. It then
# reaches torch's _check_cuda_version, finds no nvcc, and dies. Hiding the GPUs makes
# is_available() false, which is what actually selects the CPU build.
CUDA_VISIBLE_DEVICES= CUDA_HOME= FORCE_CUDA=0 MAX_JOBS=32 \
  pip install -q --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" \
  && python -c "import pytorch3d.transforms; print('    pytorch3d ok')" \
  || echo "    !! pytorch3d failed -- retargeting/rendering still fine, training is not"

say "stage 6: the two files the self-checks need from OmniRetarget_Dataset"
# Not the whole 773 MB clone. check_fk_vs_mujoco tests the published-layout reordering
# and check_repr needs the largebox rest mesh, so between them they want exactly two
# files. Everything else in that dataset is unused here -- our own retargeted clips are
# what preprocessing and training read.
D="$ROOT/data/OmniRetarget_Dataset"
if [ ! -f "$D/robot-object/sub3_largebox_003_original.npz" ]; then
  echo "    missing. copy them from the workstation:"
  echo "      scp data/OmniRetarget_Dataset/robot-object/sub3_largebox_003_original.npz \\"
  echo "          gpu5090:$D/robot-object/"
  echo "      scp data/OmniRetarget_Dataset/models/largebox/largebox.obj \\"
  echo "          gpu5090:$D/models/largebox/"
else
  ok "self-check inputs present"
fi

say "verify"
cd "$ROOT/hoifhli_release" && MUJOCO_GL=egl python -m manip.coarsenet.check_fk_vs_mujoco 2>&1 | tail -2

say "done"
pip list 2>/dev/null | grep -iE "^(torch|mujoco|cvxpy|clarabel|pytorch3d|holosoma) " || true
