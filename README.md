# HOI real2sim2real — porting CoarseNet from SMPL to the Unitree G1

Reproduces the data-generation half of **VLK** (*Learning Humanoid Loco-Manipulation
from Synthetic Interactions in Reconstructed Scenes*, 2026), appendix A.3:

> We retain the Transformer-based denoising architecture, but adapt the motion
> representation from SMPL-based human motion to the Unitree G1 humanoid. We also
> introduce a G1-specific forward-kinematics loss.

Two things run end to end here:

1. **Retargeting** — OMOMO human-object motion → G1 trajectories, via OmniRetarget.
2. **Generation** — a diffusion model (CoarseNet) trained on those G1 trajectories,
   sampling new robot + object motion.

Nothing in between is downloaded pre-baked: the dataset comes from HuggingFace, and the
model is trained from scratch.

## What is actually in this repository

Only the port. The two upstream projects are cloned by the setup script rather than
vendored — `hoifhli_release` ships no licence, and `holosoma` has its own.

```
g1_coarsenet/            the port (symlinked to hoifhli_release/manip/g1 by setup.sh)
  paths.py               where models and data live; all overridable by env var
  fk.py                  differentiable G1 forward kinematics (29 DoF)
  repr.py                the [p, R, sin q, cos q] representation, encode/decode
  dataset.py             windowing, canonicalisation, normalisation statistics
  preprocess_omomo.py    OmniRetarget npz -> training pickles, with contact labels
  train_coarsenet.py     the diffusion trainer
  sample_coarsenet.py    sampling + validity diagnostics
  check_fk_vs_mujoco.py  FK correctness against mj_forward
  check_repr.py          representation round-trip
patches/                 what had to change upstream to run on an RTX 5090
render_retarget.py       play a G1 trajectory back to mp4 with MuJoCo
scripts/setup.sh         clone upstream, link the port, fetch the dataset
```

## Setup

```bash
git clone git@github.com:AARON668PAN/HOI_real2sim2real.git
cd HOI_real2sim2real
bash scripts/setup.sh          # clones upstream, applies patches, downloads ~773 MB
```

Two conda environments, because their dependency sets conflict:

| env | for | key packages |
|---|---|---|
| `hsretarget` | retargeting, **and all rendering** | `holosoma_retargeting`, mujoco |
| `hoifhli` | CoarseNet training | torch 2.7.1+cu128, pytorch3d, pytorch_kinematics, mujoco |

`hoifhli` is the harder one — pytorch3d has to be built from source, and on Blackwell
GPUs the upstream pins do not work at all. [patches/SETUP_RTX5090.md](patches/SETUP_RTX5090.md)
records every change that was needed and why.

The training path additionally needs `human_body_prior`, `bps_torch` and `joblib`: it
imports the upstream denoising architecture, and that module chain reaches
`manip/data/cano_traj_dataset.py`, which pulls them in at import time. It does **not**
need TorchSDF, moviepy, psbody or the SMPL-X model files — those belong to the grasp and
finger stages, which this port does not touch.

Paths resolve from the repository root. Override with `R2SR_ROOT`, `R2SR_G1_MODELS`,
`R2SR_OMNIRETARGET`, `R2SR_RESULTS` if your layout differs.

## Path 1 — retargeting OMOMO to the G1

```bash
conda activate hsretarget
cd holosoma/src/holosoma_retargeting/holosoma_retargeting

# one sequence
python examples/robot_retarget.py --data_path demo_data/OMOMO_new \
    --task-type object_interaction --task-name sub3_largebox_003 --data_format smplh

# the whole set, with the rotation/translation augmentations
python examples/parallel_robot_retarget.py --data-dir demo_data/OMOMO_new \
    --task-type object_interaction --data_format smplh \
    --save_dir <out> --task-config.object-name largebox --augmentation

# scoring
python evaluation/eval_retargeting.py --res_dir <out> \
    --data_dir demo_data/OMOMO_new --data_type robot_object
```

Render any result:

```bash
python render_retarget.py --npz <file>.npz \
    --model holosoma/.../models/g1/g1_29dof_w_largebox.xml --out out.mp4
# files straight from the HuggingFace dataset need --published as well
```

### The field-order trap

The retargeter's own output uses MuJoCo's freejoint convention:

```
[x, y, z, qw, qx, qy, qz, ...29 joints..., object]
```

while the published dataset's README documents the reverse:

```
[qw, qx, qy, qz, x, y, z, ...29 joints..., object]
```

Reading one as the other silently puts the pelvis 0.7 m underground and looks exactly
like a diverged solve. `--published` in `render_retarget.py` does the reordering, and
`preprocess_omomo.py` applies it on the way in.

## Path 2 — training CoarseNet on G1 data

```bash
conda activate hoifhli
cd hoifhli_release

python -m manip.g1.check_fk_vs_mujoco       # FK vs mj_forward, should print ALL PASS
python -m manip.g1.check_repr               # representation round-trip, should PASS

python -m manip.g1.preprocess_omomo --out ./data/g1_omomo    # ~90 s on a GPU
python -m manip.g1.dataset --compute-stats                   # normalisation statistics

# sanity run: overfit a handful of lifting windows, loss should fall to ~0.02
python -m manip.g1.train_coarsenet --min-lift 0.4 --overfit 32 --steps 5000 \
    --log-every 500 --exp-name g1_cnet_lift

python -m manip.g1.sample_coarsenet --ckpt experiments/g1_cnet_lift/weights/model-5000.pt

# render the samples -- in hsretarget, not hoifhli (see below)
conda activate hsretarget
python render_retarget.py --npz results/g1_generated/sample_0.npz \
    --model holosoma/.../models/g1/g1_29dof_w_largebox.xml --out sample_0.mp4
```

Rendering has to happen in `hsretarget`. In `hoifhli`, pyopengl and mujoco's EGL backend
disagree (`module 'OpenGL.EGL' has no attribute 'EGLDeviceEXT'`); fixing it there risks
the CUDA extensions that env exists for, so the split is deliberate.

### The representation

339 dimensions per frame, ordered to mirror the SMPL layout CoarseNet already uses, so
the upstream slicing stays structurally recognisable:

```
[  0:  3]  object translation
[  3:  9]  object rotation, 6D          (VLK uses 6D where SMPL CoarseNet used a 3x3)
[  9: 99]  30 body positions
[ 99:279]  30 body rotations, 6D
[279:308]  sin(q), 29 joints
[308:337]  cos(q), 29 joints
[337:339]  wrist contact labels
```

`p` and `R` are redundant — FK of `q` determines them. That is deliberate: the geometric
losses want explicit global positions to act on, and the FK loss (`--loss-w-fk`) is what
keeps the two halves from drifting apart. Joint angles travel as `(sin, cos)` so the
network never sees the wrap-around at ±π.

The architecture is unchanged from CoarseNet: `d_model=512`, 4 decoder layers, 4 heads,
`d_k=d_v=256`. Layer-for-layer the 10.6M-parameter transformer backbone is identical to
the released `cnet_release` checkpoint; only the input/output projections differ, because
the representation is 339-D instead of 220-D and the condition channels are not wired up
yet.

### Data quality: 51 source sequences are dropped

`preprocess_omomo.py` discards sequences where the box travels across the floor while
neither hand ever comes within 2 cm of it. That is 51 of 312 source sequences (296 files
once augmentations are counted).

They are not a retargeting bug and not evenly spread: **every one is a floor-slide clip,
and no lifting sequence is affected.** A human pushing a box does it with an outstretched
palm — the SMPL wrist joint is already 5–6 cm from the surface — and the G1's shorter
rubber hand cannot close that gap. Sequences where the box leaves the floor are carried
by squeezing it between both hands, which is geometrically reachable; across the 262 kept
sequences the median hand-box gap is 0.1 cm.

Keeping them would teach a generative model that boxes follow hands from 5 cm away.
`--keep-uncontacted` keeps them if you want to see for yourself.

Note that OmniRetarget's own `contact_preservation` metric scores these sequences
perfectly: it tests whether a wrist is within a 0.28 m ball in the object's local frame,
which is far looser than actual contact.

## Status

Working and verified: FK (agrees with MuJoCo to the precision the URDF and MJCF agree
with each other), the representation (lossless round-trip), preprocessing, the dataset,
the trainer, sampling, rendering.

Not done yet:

- Full-scale training. Everything so far is overfitting a few dozen windows to prove the
  pipeline; the model reproduces the training distribution's average rather than
  generating varied motion.
- Conditioning. BPS object geometry, CLIP text, waypoints, and the initial-state mask are
  all switched off — `TransformerDiffusionModel` is fed a zero-width condition channel.
- The contact and penetration losses, and CHOIS's sampling-time guidance. Without them
  nothing stops the box intersecting the torso.
- Objects other than `largebox`. The published `robot-object` split only covers that one;
  the other 12 OMOMO objects would need retargeting first.

## Credits

- **CHOIS** — Li et al., *Controllable Human-Object Interaction Synthesis*, ECCV 2024
- **HLI** — *Human-Object Interaction from Human-Level Instructions*, 2025 —
  [zhenkirito123/hoifhli_release](https://github.com/zhenkirito123/hoifhli_release)
- **OmniRetarget / holosoma** — [amazon-far/holosoma](https://github.com/amazon-far/holosoma),
  [dataset](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset)
- **VLK** — *Learning Humanoid Loco-Manipulation from Synthetic Interactions in
  Reconstructed Scenes*, 2026

Upstream code is under its own licences; this repository only contains the G1 port.
