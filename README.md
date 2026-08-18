# HOI real2sim2real — CoarseNet on the LimX HU_D04

Reproduces the data-generation half of **VLK** (*Learning Humanoid Loco-Manipulation from
Synthetic Interactions in Reconstructed Scenes*, 2026), appendix A.3 — but on the LimX
HU_D04 rather than the Unitree G1 the paper uses:

> We retain the Transformer-based denoising architecture, but adapt the motion
> representation from SMPL-based human motion to the humanoid. We also introduce a
> robot-specific forward-kinematics loss.

Two halves run end to end:

1. **Retargeting** — OMOMO human-object motion → HU_D04 trajectories, via OmniRetarget.
   7379 clips over 13 objects and every subject.
2. **Generation** — a diffusion model (CoarseNet) trained on those trajectories, sampling
   new robot + object motion.

Nothing is downloaded pre-baked: the dataset comes from HuggingFace, the models are
generated from the robot description, and CoarseNet is trained from scratch.

## This repository is a hard fork — keep it private

`holosoma/` and `hoifhli_release/` are **vendored**: their source is committed here and
their upstream histories are gone. There is no ledger separating "our code" from
"theirs", by choice — the port's core changes live inside holosoma, and maintaining that
ledger cost more than it was worth.

| directory | upstream | forked at | licence |
| --- | --- | --- | --- |
| `holosoma/` | [amazon-far/holosoma](https://github.com/amazon-far/holosoma) | `5b61d5768bc8e44710e2983db6263e174193981c` | Apache 2.0 (`holosoma/LICENSE`) |
| `hoifhli_release/` | [zhenkirito123/hoifhli_release](https://github.com/zhenkirito123/hoifhli_release) | `2f16006d249acff0e79ec3429a993c086ccc54d4` | **none — all rights reserved** |

**hoifhli_release ships no LICENSE**, which by default means all rights reserved. This
repository must stay **private** until that changes. Making it public would need
`hoifhli_release/` split back out into a clone-and-patch step, or a licence from its
authors.

To see what we changed, clone pristine upstream and diff:

```bash
git clone https://github.com/amazon-far/holosoma /tmp/hs
git -C /tmp/hs checkout 5b61d5768bc8e44710e2983db6263e174193981c
diff -ru /tmp/hs/src holosoma/src | less
```

## Layout

```
coarsenet/               the CoarseNet port (symlinked to hoifhli_release/manip/coarsenet)
  robots.py              per-robot specs; R2SR_ROBOT selects, default hu_d04
  paths.py               where models and data live; all overridable by env var
  fk.py                  differentiable forward kinematics, robot-agnostic
  repr.py                the [p, R, sin q, cos q] representation, encode/decode
  dataset.py             windowing, canonicalisation, normalisation statistics
  preprocess_omomo.py    retargeted npz -> training pickles, with contact labels
  train_coarsenet.py     the diffusion trainer -- BOTH tasks; the mask is the task
  sample_coarsenet.py    sampling + validity diagnostics
  check_fk_vs_mujoco.py  FK correctness against mj_forward
  check_repr.py          representation round-trip
train/                   the two tasks' blessed training recipes
  manipulation.sh        object trajectory + start pose given -> grasp/carry motion
  navigation.sh          start + end keyframe + root waypoints given -> walking
pipeline/                the seam between the two models (see its README for the
                         handoff contract: nav's end keyframe == grasp's start pose)
  nav_walk.py            navigation sampling: route -> walk, chained past 120 frames
  nav_eval.py            acceptance: condition hits, glide ratio, seam ratio
  stitch_nav_grasp.py    rigid-align / inertialize toolbox (land_on_pose kept as a foil)
  nav_walk_to_pt.py      our npz -> upstream omomo .pt, when feeding their tools
scripts/                 retargeting, measurement, rendering, dataset management
                         (see scripts/setup.sh for the order; traj_metrics.py is the
                         single home of every trajectory metric)
data/                    datasets -- raw/ per source, contract in data/README.md
models/                  HU_D04 robot description (URDF/MJCF/meshes)
docs/rtx5090.md          why the upstream env pins cannot work on Blackwell
openResult -> …          symlink to the acceptance workspace (see below)
```

`openResult` and `openResults` are symlinks into `/home/limx/Weekly_report/openResult`,
where the acceptance standard and this project's verdicts live. Both are gitignored —
they point at machine-local paths.

## Setup

```bash
bash scripts/setup.sh     # generates models, links coarsenet, fetches the dataset (~773 MB)
```

One conda environment, `hoi`, does everything — retargeting, training and rendering:

```
mujoco 3.11.0 · torch 2.7.1+cu128 · pytorch_kinematics · holosoma_retargeting
```

The training path additionally needs `human_body_prior`, `bps_torch` and `joblib`: it
imports the upstream denoising architecture, whose module chain reaches
`manip/data/cano_traj_dataset.py`. It does **not** need TorchSDF, moviepy, psbody or the
SMPL-X model files — those belong to the grasp and finger stages, which this port does
not touch.

On Blackwell (RTX 5090, `sm_120`) the upstream pins do not work at all — PyTorch 2.7 via
CUDA 12.8 is the floor, which forces Python ≥ 3.9 and a pytorch3d rebuild.
[docs/rtx5090.md](docs/rtx5090.md) records every change and why.

Paths resolve from the repository root. Override with `R2SR_ROOT`, `R2SR_MODELS`,
`R2SR_OMNIRETARGET`, `R2SR_RETARGETED`, `R2SR_RESULTS`.

## Path 1 — retargeting OMOMO to HU_D04

```bash
conda activate hoi
python scripts/make_hu_d04_models.py     # robot + 13 object scenes, MJCF
python scripts/make_object_assets.py

bash scripts/retarget_all.sh             # the whole corpus, staged; ~4 h for originals
```

Or one object at a time:

```bash
python scripts/batch_retarget.py --objects largebox --max-workers 20
python scripts/batch_postprocess_ik.py --root data/hu_d04_retargeted \
    --objects floorlamp clothesstand tripod --workers 20
```

### What had to change in the solver

Three changes, each settled by measurement rather than argument. `scripts/traj_metrics.py`
is the single implementation of every quantity below.

**Floor contact.** Upstream's non-penetration constraint is incremental
(`J·dq ≥ −phi − tol`) — it only asks that each step improve, so linearisation residual
accumulates and the feet sink anyway. Replaced with a one-sided lower bound on absolute
floor height for the six sole contact frames.

| config | sole depth | peak lift | support slide | ankle jitter |
| --- | --- | --- | --- | --- |
| upstream default | −4.12 cm | 6.36 cm | 593 cm | 51.8 mrad |
| upstream two-sided pin | −0.50 cm | **0.51 cm** ❌ | **1313 cm** ❌ | 20.7 mrad |
| **one-sided bound** | **−0.50 cm** | **6.18 cm** | 624 cm | 29.4 mrad |

The one-sided part is the whole point: the two-sided pin also zeroes penetration, but it
pins the feet down — peak lift collapses and sliding doubles. That is not a fixed gait,
it is a forbidden one. −0.50 cm is exactly the solver tolerance (`5e-3`), so the
constraint is binding rather than coincidentally satisfied.

**Hand contact needs IK, not a cost.** The interaction-mesh objective matches Laplacian
coordinates — each vertex against its neighbours' weighted centroid — and has **no
absolute position term for any vertex**. End-effector placement is a by-product, which is
why hands sat 6–12 cm short with per-object differences that looked meaningful and were
not. With the body frozen and wrists clamped, pure IK reaches 0.0 cm on the same frames:
the target was always reachable, the solver was simply never asked. So the fix goes
*after* the QP (`scripts/postprocess_ik.py`, arm DOFs only, lexicographic priority).
Hand-to-target 11.66 → 0.0004 cm; foot metrics come out bit-identical.

Adding a hand-position cost to the objective instead was tried and made jitter 4× worse.

**Wrists stay clamped.** Freeing them looked right by the metric first used (fraction of
time against the limit) and was wrong by the one that matters — hand jitter measures
39.5 mrad clamped, 77.1 free, 150.5 free-with-hand-cost. The numbers are in the comment
in `holosoma/.../config_types/robot.py` so the experiment is not repeated.

### The field-order trap

The retargeter's own output uses MuJoCo's freejoint convention:

```
[x, y, z, qw, qx, qy, qz, ...31 joints..., object]
```

while the published dataset's README documents the reverse:

```
[qw, qx, qy, qz, x, y, z, ...joints..., object]
```

Reading one as the other silently puts the pelvis 0.7 m underground and looks exactly
like a diverged solve. `preprocess_omomo.py --base-layout auto` detects which is which by
testing where the unit-norm slice is — only the quaternion has norm 1.

### Rendering and measurement

```bash
python scripts/render_traj.py --npz a.npz --npz b.npz --label before --label after \
    --object largebox --view feet --foot-markers --out cmp.mp4
python scripts/traj_metrics.py --npz a.npz --object largebox
```

`--view feet|hands|body` matters: a 3.5 m whole-body shot cannot show a 1.5 cm
penetration. Stills lie about motion generally — foot contact, hand tracking and jitter
all look fine in a frame that plays wrong.

Read `hand_surface`, not `hand_gap`: this robot's description bakes an open hand into
`*_wrist_roll_link`, a 26.2 cm mesh, and the frame retargeting maps `L_Wrist` onto sits
5.8 cm along it — 17.5 cm short of the fingertips. Measured from there, a hand touching a
box reads as 5 cm away.

## Path 2 — training CoarseNet

```bash
conda activate hoi
cd hoifhli_release

python -m manip.coarsenet.check_fk_vs_mujoco   # FK vs mj_forward, should print ALL PASS
python -m manip.coarsenet.check_repr           # representation round-trip

python -m manip.coarsenet.preprocess_omomo --out ./data/hu_d04_omomo
python -m manip.coarsenet.dataset --compute-stats

python -m manip.coarsenet.train_coarsenet --exp-name hu_d04_uncond
python -m manip.coarsenet.sample_coarsenet \
    --ckpt experiments/hu_d04_uncond/weights/model-20000.pt \
    --data-folder ./data/hu_d04_omomo
```

`--data-folder` is not optional in practice: it defaults to the G1 set, which is 43 wide
against HU_D04's 45 and fails in a way that looks like a bad checkpoint.

### The representation

361 dimensions per frame, ordered to mirror the SMPL layout CoarseNet already uses so the
upstream slicing stays structurally recognisable:

```
[  0:  3]  object translation
[  3:  9]  object rotation, 6D        (VLK uses 6D where SMPL CoarseNet used a 3x3)
[  9:105]  32 body positions
[105:297]  32 body rotations, 6D
[297:328]  sin(q), 31 joints
[328:359]  cos(q), 31 joints
[359:361]  wrist contact labels
```

`p` and `R` are redundant — FK of `q` determines them. That is deliberate: the geometric
losses want explicit global positions to act on, and the FK loss (`--loss-w-fk`) keeps
the two halves from drifting apart. Joint angles travel as `(sin, cos)` so the network
never sees the wrap-around at ±π.

The architecture is unchanged from CoarseNet: `d_model=512`, 4 decoder layers, 4 heads,
`d_k=d_v=256`. Only the input/output projections differ, because the representation is
361-D and the condition channels are not wired up yet.

### Robot selection

`R2SR_ROBOT` picks the robot; everything downstream derives its dimensions from
`robots.py`, so `REPR_DIM` and the qpos layout follow automatically. The default is
`hu_d04`. `R2SR_ROBOT=g1` restores the original port — verified still working, 29 joints.

## Acceptance

Verdicts live in the openResult workspace, not in this README:

```bash
conda activate hoi
cd openResult/projects/HOI_real2sim2real/build && python dataset.py
cd ../../.. && python openresult.py check
```

The standard (declare thresholds before measuring, state coverage, keep unverified items
visible) is in `openResult/README.md`.

**Current verdict: fail, 4/5.** Foot penetration, ankle jitter and both hand-contact
criteria pass on all 13 objects. Peak foot lift fails on `largetable`: 6 of 6 sampled
clips lift ≤ 2.8 cm while sliding 3.5–4.9 m, where every other object lifts 2.7–8.1 cm.
Not yet characterised — it may come from the human data (carrying a large table alone
does mean shuffling) rather than from retargeting; the source sequences have not been
compared. Until that is settled, `largetable` is not suitable for learning gait.

## Status

Working and verified: model generation, retargeting across all 13 objects, the floor
constraint, arm post-IK, FK (agrees with MuJoCo to the precision the URDF and MJCF agree
with each other), the representation (lossless round-trip), preprocessing, the trainer,
sampling, rendering, measurement.

Not done:

- **The floor constraint is not learned.** Generated samples sit −1.5 to −3.0 cm through
  the ground where training data is at −0.50. Expected rather than a bug to chase in the
  loss: the constraint lives in the solver and never entered the data representation. An
  FK loss will not fix it — the constraint has to be expressed where the model can see it.
- **Memorising, not generalising.** 162 windows, loss flat after 16k steps. Needs the full
  corpus and cross-subject splits.
- **Conditioning.** BPS object geometry, CLIP text, waypoints and the initial-state mask
  are all off; `TransformerDiffusionModel` is fed a zero-width condition channel.
- **Contact and penetration losses**, and CHOIS's sampling-time guidance. Without them
  nothing stops the object intersecting the torso.
- **Self-collision in post-IK.** Nothing observed puts an arm through the torso, but
  nothing prevents it either.
- **Scene-initialised generation** — given a box pose and a robot pose, generate a plausible
  carry. This is the project's actual target form.
- **Augmentation is 2/13 objects.** largebox and tripod only; ~25 h to finish the rest.

## The three routes

Three ways to produce a trajectory live side by side. They share the representation,
the npz exchange format, the metrics and the renderer, so any comparison below is
apples-to-apples; the decision rule is one line: **hard constraints want IK, wide
distributions want diffusion.**

| | manipulation diffusion | navigation diffusion | arm-only IK |
| --- | --- | --- | --- |
| entry | `train/manipulation.sh` → `coarsenet/sample_coarsenet.py` | `train/navigation.sh` → `pipeline/nav_walk.py` | `pipeline/ik_pnp.py` (no training) |
| given | object trajectory, frame-0 pose, BPS, text | both endpoint poses, root waypoints every 30f | scripted object path incl. rotation |
| generates | full body + contacts | walking in between | 7 arm joints (rest frozen) |
| conditions hit | exact (hard replacement) | exact — 0.0000 on all five channels | tracking, 13 mm / 2.5° median |
| motion quality | best held-out 0.125 (v14b) | glide 0.30 vs GT 0.11 — **the open problem** | feet exactly static by construction |
| scope | anything the corpus shows | walking ≤ ~2 m per window, chains beyond | in-place, one arm, forward corridor |

Navigation series record (glide ratio on the same 24 held-out clips, sampling protocol
identical — held-out loss is NOT comparable across rows because `--min-disp` changes
the validation set):

| run | data | w_feet | held-out | glide | verdict |
| --- | --- | --- | --- | --- | --- |
| nav_v1 | all 25 485 windows | 3 | 0.078 | **0.304** | best so far |
| nav_v2a | disp ≥ 0.5 m (8 279) | 3 | 0.129 | 0.558 | filter hurt |
| nav_v2b | disp ≥ 0.5 m (8 279) | 10 | 0.137 | 0.448 | weight recovers some, still worse |
| ground truth | — | — | — | 0.107 | |

The displacement filter was the obvious lever and it made things worse: cutting the
corpus 3× cost more than the walking-density gain bought — the discarded low-motion
windows are apparently where stance contact is learned. The remaining lever is the
corpus itself: HumanML3D via AMASS (downloading; see `data/raw/humanml3d/SOURCE.json`),
retargeted through the same pipeline that cleaned the official walk to glide 0.07.

## Credits

- **CHOIS** — Li et al., *Controllable Human-Object Interaction Synthesis*, ECCV 2024
- **HLI** — *Human-Object Interaction from Human-Level Instructions*, 2025
- **OmniRetarget / holosoma** — [amazon-far/holosoma](https://github.com/amazon-far/holosoma),
  [dataset](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset)
- **VLK** — *Learning Humanoid Loco-Manipulation from Synthetic Interactions in
  Reconstructed Scenes*, 2026

Vendored upstream code remains under its own licences; see the table at the top.
