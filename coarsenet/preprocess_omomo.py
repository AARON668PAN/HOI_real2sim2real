"""Turn the OmniRetarget G1 trajectories into a CoarseNet training set.

Reads `OmniRetarget_Dataset/robot-object/*.npz`, reorders the published field layout
into MuJoCo's, derives wrist-object contact labels, and writes train/test pickles.

What is *not* done here, on purpose: the VLK representation itself. Windows get
canonicalised (rotated so the first frame faces a fixed direction) before they reach
the network, and canonicalising a `qpos` is exact and cheap --- rotate the root and the
object, leave the joint angles alone, then FK. Encoding to [p, R, sin q, cos q] up
front would mean rotating 30 body frames per sample instead, and would inflate the
stored data eightfold for no gain.

Split is by subject, which keeps every `_rot_N` / `_trans_N` augmentation of a sequence
on the same side of the split as its `_original`.

Reads either layout: the published set is flat, our own retargeting output is nested one
level by object (`data/hu_d04_retargeted/<object>/*.npz`).

Usage:
  # the published G1 set
  python -m manip.coarsenet.preprocess_omomo --out ./data/g1_omomo

  # our own HU_D04 corpus, balanced: 4399 originals, 175-454 per object over 13 objects
  python -m manip.coarsenet.preprocess_omomo --src ../data/hu_d04_retargeted \
      --variants original --out ./data/hu_d04_omomo
"""

import argparse
import glob
import json
import os
import pickle
import re
import time

import numpy as np
import torch

from manip.coarsenet import paths
from manip.coarsenet import repr as R
from manip.coarsenet.fk import HAND_NAMES, ForwardKinematics

DATASET = paths.OMNIRETARGET
MODELS = paths.MODELS

# Held out for evaluation. Split is by subject, matching how HLI holds out its top
# subject ids rather than splitting within a subject.
#
# This was hardcoded to {"sub16"} because sub16 is the highest id in the *published*
# `robot-object` set, which was the only source while this port was G1-only. Our own
# retargeting covers sub1..sub17, so that constant now holds out the second-highest
# subject and trains on the highest -- which is not wrong, but it is not what the comment
# claimed either. `--test-subjects auto` reads the top ids off whatever corpus is actually
# being read, so the split follows the data instead of a remembered fact about it.
N_AUTO_TEST_SUBJECTS = 2


def subject_key(s):
    """Sort key for a subject id of the form `<corpus>:<sN|subN>`.

    Subjects are corpus-qualified because GRAB and ParaHome BOTH number theirs `sN` and
    both start at s1 -- GRAB's s1 and ParaHome's s1 are different people. Unqualified, a
    held-out `s9` removes one subject from each corpus, and a per-corpus split cannot be
    computed at all because the name does not say which corpus it belongs to.

    Returns (corpus, number) so each corpus sorts apart and numerically inside itself:
    `s2` before `s10`, which a plain string sort gets backwards, and that matters because
    the held-out split is chosen off this order.
    """
    m = re.match(r"^([a-z]+):(?:sub|s)(\d+)$", s)
    if not m:
        return (s, 0)
    return (m.group(1), int(m.group(2)))

def load_text_annotations(folder, seq_keys):
    """CHOIS's per-sequence captions: `<folder>/<seq_key>.json`, keyed by the same name.

    `seq_key` is the OMOMO sequence -- `sub10_largebox_000` -- with our `_original` /
    `_rot_N` variant suffix stripped, so every augmentation of a clip inherits its
    source's caption.

    Returns {seq_key: caption}. Missing files are simply absent: CHOIS ships fewer
    annotations than there are sequences (its own `filter_out_short_sequences` keeps only
    those with a JSON), so a missing caption is expected rather than an error.
    """
    out = {}
    for k in seq_keys:
        p = os.path.join(folder, k + ".json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            data = json.load(f)
        text = data.get(k)
        if isinstance(text, str) and text.strip():
            out[k] = text.strip()
    return out


def object_geometry(verts, n_basis=1024, n_kpts=256, radius=1.0, seed=0):
    """A fixed-length shape descriptor for one object mesh, in its own centred frame.

    Returns (bps, kpts):
      bps   [n_basis*3]  CHOIS's `feature_type="deltas"`: for each of `n_basis` points on
                         a sphere, the vector to the nearest surface point. The basis is
                         the same for every object, so dimension k means the same thing
                         across objects -- which is what resampling the surface cannot
                         give you, since point k of a box and point k of a lamp describe
                         nothing in common.
      kpts  [n_kpts, 3]  the nearest surface points themselves, subsampled. These are the
                         object keypoints the geometric losses act on; they come free with
                         the BPS query and are spread over the visible hull rather than
                         clustered wherever the mesh happens to be densely tesselated.

    Computed with cdist rather than bps_torch's `encode`: that path imports a
    `chamfer_distance` CUDA extension which is not installed, and a nearest-neighbour
    query over 1024 x 35k is not worth building it for.
    """
    from bps_torch.tools import sample_sphere_uniform

    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)  # sample_sphere_uniform draws from the global RNG
    basis = sample_sphere_uniform(n_points=n_basis, radius=radius).reshape(-1, 3).float().cpu()
    v = verts.detach().float().cpu()
    v = v - v.mean(0, keepdim=True)
    near = v[torch.cdist(basis[None], v[None])[0].argmin(dim=1)]      # [n_basis, 3]
    pick = torch.randperm(n_basis, generator=g)[:n_kpts]
    return (near - basis).reshape(-1).numpy(), near[pick].numpy()


FOOT_FRAMES = [("left", "heel"), ("left", "tip"), ("right", "heel"), ("right", "tip")]


def resample_qpos(q, src_fps, dst_fps):
    """Resample a MuJoCo qpos track to `dst_fps`, quaternions included.

    The corpus arrives at two rates -- GRAB at 120 Hz, OMOMO and ParaHome at 30 -- and the
    network's window is a fixed FRAME count, so 120 frames is one second of GRAB and four
    of the others. Left alone the model sees the same window mean two different spans, and
    every velocity-shaped term (`feet`, the object-speed static flag, the contact labels'
    own speed threshold) is computed against a different clock per corpus.

    Positions and joint angles interpolate linearly; the two quaternion blocks -- the root's
    at qpos[3:7] and the object's at qpos[41:45] -- go through Slerp, because component-wise
    interpolation of a rotation leaves the unit sphere and shortens the arc.

    Returns the resampled array; `q` unchanged when the rates already match.
    """
    if abs(src_fps - dst_fps) < 1e-6 or len(q) < 2:
        return q
    from scipy.spatial.transform import Rotation, Slerp

    n_out = max(int(round(len(q) * dst_fps / src_fps)), 2)
    t_in = np.arange(len(q), dtype=np.float64) / src_fps
    t_out = np.arange(n_out, dtype=np.float64) / dst_fps
    t_out = np.clip(t_out, t_in[0], t_in[-1])

    out = np.empty((n_out, q.shape[1]), dtype=q.dtype)
    for c in range(q.shape[1]):
        out[:, c] = np.interp(t_out, t_in, q[:, c])
    for a in (3, R.QPOS_OBJ.start + 3):          # root quat, object quat -- both [w,x,y,z]
        wxyz = q[:, a:a + 4]
        rot = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]])
        sl = Slerp(t_in, rot)(t_out).as_quat()   # [x,y,z,w]
        out[:, a:a + 4] = sl[:, [3, 0, 1, 2]]
    return out


def feet_contact_labels(qpos, mjcf, fps, on_floor=0.01, max_speed=0.10):
    """[T, 4] -- is each of left heel/tip, right heel/tip bearing weight.

    Read off the same `*_foot_contact_*` frames scripts/traj_metrics.py measures, through
    mj_forward, so "on the floor" means the same thing in the representation as it does in
    the acceptance numbers. Deriving it from FK of the ankle bodies instead would need the
    6.50 cm sole offset and would then disagree with the metric by exactly the amount that
    offset is wrong.

    Low AND slow, not low alone. Height by itself mislabels the swing phase: this corpus's
    swing foot frequently skims along the floor rather than lifting -- one measured clip has
    the left sole at -0.49 cm while moving 1.754 m/s -- so a height-only label calls that
    "planted" and `loss_feet` then demands zero velocity from a frame that genuinely moves
    at 1.7 m/s. Facing that contradiction on two thirds of frames, the model stops swinging
    the feet at all, which is exactly what the first version produced.
    
    The data itself is clean: in a walking clip the stance foot runs 0.003-0.04 m/s while
    the other swings at 1.5-2.5 m/s and lifts 4-6 cm. It is the label that was wrong, not
    the retargeting. `max_speed` 0.10 m/s sits above the measured stance band (p90 0.043)
    and an order of magnitude below the swing, so the gap is wide and the exact value does
    not matter much.

    The height threshold is 1 cm. Measured on the slow frames of this corpus, widening it
    from 1 cm to 2 cm buys 4.8 percentage points of stance coverage (87.6% -> 92.4%) and
    pays for it by admitting more of the skimming swing, so the narrower one is the better
    trade. It also matches the 1 cm `ON_FLOOR` that scripts/traj_metrics.py uses to decide
    which frames count towards slide, which keeps the label and the metric talking about
    the same frames.

    Note the retargeted soles sit at -0.50 cm when planted, not 0: that is exactly the QP
    solver's tolerance (5e-3) and the one-sided floor bound is binding there, not
    coincidentally satisfied -- see the README table. Any threshold has to be above that
    floor, which is why "< 0 cm" would still capture 56% of stance rather than none.
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}")
           for s, p in FOOT_FRAMES]
    if any(i < 0 for i in ids):
        raise SystemExit(f"{mjcf} has no *_foot_contact_* bodies; cannot label feet contact")
    z = np.zeros((len(qpos), 4), dtype=np.float64)
    xy = np.zeros((len(qpos), 4, 2), dtype=np.float64)
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        z[t] = data.xpos[ids][:, 2]
        xy[t] = data.xpos[ids][:, :2]
    v = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * fps           # [T-1, 4] m/s
    v = np.concatenate([v, v[-1:]]) if len(v) else np.zeros_like(z)
    return ((z < on_floor) & (v < max_speed)).astype(np.uint8)


def static_flag(contact, obj_xyz, fps, speed=0.2):
    """Per-frame "the object is not under anyone's control", CHOIS's `calc_object_static_flag`:
    neither hand in contact AND the object moving slower than `speed` m/s.

    This is the condition CHOIS gives the model rather than asks it to generate
    (`--add_object_static`). Measured on this corpus it covers 19.9% of frames, in a U
    shape -- 40% of the first tenth and 79% of the last tenth -- but 14% of clips also
    have a static stretch in the middle, so it cannot be simplified to "the head and tail
    of the window".
    """
    v = np.linalg.norm(np.diff(obj_xyz, axis=0), axis=1) * fps
    v = np.append(v, v[-1] if len(v) else 0.0)
    return ((contact[:, 0] < 1) & (contact[:, 1] < 1) & (v < speed)).astype(np.uint8)


def encode_texts(texts, device, batch=256):
    """CLIP ViT-B/32 text embeddings, [N, 512], in CHOIS's exact tokenisation.

    CHOIS freezes CLIP (`trainer_navigation_motion_diffusion.load_and_freeze_clip`), so
    the embedding of a caption never changes during training and computing it once here
    is equivalent to computing it every step. It also keeps CLIP off the training box.

    The context length matters: CHOIS tokenises to 22 (`max_text_len` 20 + start + end)
    and then zero-pads out to CLIP's native 77 rather than tokenising to 77 directly.
    Those give different embeddings, so the padding dance is reproduced here.
    """
    import clip

    model, _ = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()
    ctx, native = 22, 77
    out = []
    for i in range(0, len(texts), batch):
        tok = clip.tokenize(texts[i:i + batch], context_length=ctx, truncate=True)
        pad = torch.zeros([tok.shape[0], native - ctx], dtype=tok.dtype)
        tok = torch.cat([tok, pad], dim=1).to(device)
        with torch.no_grad():
            out.append(model.encode_text(tok).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 512), dtype=np.float32)

NAME_RE = re.compile(r"^(sub\d+)_([a-z]+)_(\d+)_(.+)$")

# Whatever the generation pass appended. Shared with scripts/add_text.py.
VARIANT_RE = re.compile(r"(_base|_h\d0_s[+\-0-9]+|_s[+-]\d+)(IK)?$")

# stem (variant stripped) -> (corpus, object, subject), built from the manifests.
#
# Needed because the filename alone does not identify the object outside OMOMO. GRAB
# carries it -- `s1__airplane_pass_1` -- but ParaHome does not: `s36_300_420` is a subject
# and a frame window, and the object it moves is only in the manifest. Without this the
# whole ParaHome half of the corpus cannot be ingested at all.
_STEM_INFO = None


def stem_info(stem):
    global _STEM_INFO
    if _STEM_INFO is None:
        import sys as _sys
        # Walk up for the repo root instead of counting directory levels. This file is
        # reached two different ways: locally through the symlink
        # hoifhli_release/manip/coarsenet -> ../../coarsenet, and on the remote as a real
        # directory, because remote.sh syncs with `rsync -azL` and -L dereferences links.
        # Any fixed number of dirname() calls is therefore right on one machine and wrong
        # on the other -- abspath fails locally, realpath fails remotely.
        d = os.path.dirname(os.path.realpath(__file__))
        for _ in range(6):
            if os.path.exists(os.path.join(d, "scripts", "add_text.py")):
                break
            d = os.path.dirname(d)
        else:
            raise RuntimeError("cannot locate scripts/add_text.py from "
                               f"{os.path.realpath(__file__)}")
        _sys.path.insert(0, os.path.join(d, "scripts"))
        from add_text import build_index
        _STEM_INFO = {k: (v[2], v[3]) for k, v in build_index().items()}
    base = VARIANT_RE.sub("", stem)
    return _STEM_INFO.get(base), base


# AMASS walking clips, named by retarget_amass_walk.py: `<Subset>__<subjdir>__<stem>`,
# e.g. `CMU__61__61_03`, `KIT__183__walking_medium07`. The leading capital is what keeps
# this from ever matching GRAB's `s1__airplane_...`. Two things are deliberate here:
#   * subject = `<subset>:sN` -- each AMASS subset becomes its own split family, so the
#     auto held-out set gains walking subjects and the navigation model can be EVALUATED
#     on held-out walking, which is the entire point of ingesting this corpus.
#   * object = "largebox" -- not a fiction: the solver really did run with that mesh as
#     an 8 m-away placeholder, and the qpos carries its pose. Contact labels come out
#     all-zero (it is 8 m away), which is exactly what an empty-handed walk should say.
AMASS_RE = re.compile(r"^([A-Z][A-Za-z0-9_]*)__([^_]+)__(.+)$")


def parse_name(stem):
    """-> (subject, object, sequence id, variant), for any of the four corpora.

    `sub3_largebox_003_rot_1` -> ('sub3', 'largebox', '003', 'rot_1')
    `s1__airplane_pass_1_s+45` -> ('s1', 'airplane', 'pass_1', 's+45')
    `s36_300_420_s-45`         -> ('s36', <from manifest>, '300_420', 's-45')
    `CMU__61__61_03`           -> ('cmu:s61', 'largebox', '61_03', 'base')

    The subject matters beyond bookkeeping: it is what the train/test split holds out, and
    GRAB/ParaHome subjects are `sN` where OMOMO's are `subN`, so they never collide.
    """
    m = NAME_RE.match(stem)
    if m:
        subj, obj, sid, var = m.groups()
        return f"omomo:{subj}", obj, sid, var
    m = AMASS_RE.match(stem)
    if m:
        subset, subj, sid = m.groups()
        subj = f"s{subj}" if subj.isdigit() else subj
        return f"{subset.lower()}:{subj}", "largebox", sid, "base"
    info, base = stem_info(stem)
    if info is None:
        raise ValueError(f"unexpected sequence name: {stem}")
    corpus, obj = info
    var = stem[len(base):].lstrip("_") or "base"
    if corpus == "grab":                       # sN__obj_verb_N
        subj, rest = base.split("__", 1)
    else:                                      # ParaHome: sN_start_end
        subj, rest = base.split("_", 1)
    return f"{corpus}:{subj}", obj, rest, var


def reorder_published_to_mujoco(q):
    """[qw,qx,qy,qz,x,y,z|...] -> MuJoCo [x,y,z,qw,qx,qy,qz|...]; see preprocess_omomo.py --base-layout."""
    out = q.copy()
    out[:, 0:3], out[:, 3:7] = q[:, 4:7], q[:, 0:4]
    obj = R.QPOS_OBJ  # 36:43 for the G1's 29 joints, 38:45 for HU_D04's 31
    if q.shape[1] >= obj.stop:
        out[:, obj.start:obj.start + 3] = q[:, obj.start + 4:obj.stop]
        out[:, obj.start + 3:obj.stop] = q[:, obj.start:obj.start + 4]
    return out


def detect_base_layout(qpos, tol=1e-3):
    """"mujoco" ([x,y,z,quat]) or "published" ([quat,x,y,z]), read off the data itself.

    Getting this wrong does not raise -- it silently translates the base by however far
    the pelvis happens to be from the origin (~0.7 m in practice) and trains on that. So
    it should not depend on the caller remembering a flag.

    The quaternion block is the tell: a unit quaternion has norm 1 on every frame, and a
    position triplet essentially never does. Checking both candidate slots also catches
    the ambiguous case instead of guessing.
    """
    n_first = np.linalg.norm(qpos[:, 0:4], axis=1)   # published: quat leads
    n_after = np.linalg.norm(qpos[:, 3:7], axis=1)   # mujoco: quat follows xyz
    first_is_quat = bool(np.all(np.abs(n_first - 1.0) < tol))
    after_is_quat = bool(np.all(np.abs(n_after - 1.0) < tol))
    if after_is_quat and not first_is_quat:
        return "mujoco"
    if first_is_quat and not after_is_quat:
        return "published"
    raise ValueError(
        "cannot tell the base layout from the data: |q[0:4]| in "
        f"[{n_first.min():.4f}, {n_first.max():.4f}], |q[3:7]| in "
        f"[{n_after.min():.4f}, {n_after.max():.4f}]. Exactly one of those should be 1.0 "
        "on every frame. Pass --base-layout to state it explicitly."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{DATASET}/robot-object")
    ap.add_argument(
        "--base-layout",
        choices=("auto", "mujoco", "published"),
        default="auto",
        help="field order of the base pose in the input npz. 'auto' (default) reads it "
             "off the quaternion's unit norm per file, which is what you want: the "
             "published OmniRetarget_Dataset stores [qw,qx,qy,qz,x,y,z] while our own "
             "retargeting output is already MuJoCo's [x,y,z,qw,qx,qy,qz], and applying "
             "the wrong one does not fail loudly -- it just moves the pelvis ~0.7 m and "
             "trains on that. Override only to force a specific interpretation.",
    )
    ap.add_argument("--out", default="./data/g1_omomo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--contact-threshold", type=float, default=0.02)
    ap.add_argument("--hand-points", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument(
        "--keep-uncontacted",
        action="store_true",
        help="keep sequences where the object moves but no hand ever touches it",
    )
    ap.add_argument("--move-threshold", type=float, default=0.15,
                    help="horizontal object travel (m) above which contact is expected")
    ap.add_argument(
        "--variants", default="all",
        help="comma-separated variant suffixes to keep, or 'all'. Augmentation has only "
             "been run for largebox and tripod, so 'all' over our own corpus is 51%% two "
             "objects; '--variants original' gives 4399 clips spread 175-454 per object "
             "across all thirteen, which is the balanced set.",
    )
    ap.add_argument("--bps-points", type=int, default=1024,
                    help="basis points for the object shape descriptor; CHOIS uses 1024")
    ap.add_argument("--obj-kpts", type=int, default=256,
                    help="object keypoints kept for the geometric losses, subsampled from "
                         "the BPS nearest points. 1024 would work but the in-hand loss is "
                         "BS x T x 2 x K x 3 and gets expensive for no extra coverage.")
    ap.add_argument("--foot-on-floor", type=float, default=0.01,
                    help="sole height (m) below which a foot contact frame counts as "
                         "bearing weight, for the feet-contact labels")
    ap.add_argument("--foot-max-speed", type=float, default=0.10,
                    help="horizontal sole speed (m/s) below which a low foot counts as "
                         "planted. Measured stance runs 0.003-0.043 m/s and swing "
                         "1.5-2.5, so the gap is wide.")
    ap.add_argument("--static-speed", type=float, default=0.2,
                    help="object speed (m/s) below which, with neither hand in contact, "
                         "the object counts as static. CHOIS's threshold.")
    ap.add_argument(
        "--fps", type=float, default=50.0,
        help="resample every clip to this rate. The corpus arrives at 120 Hz (GRAB) and "
             "30 (OMOMO, ParaHome), and the network's window is a fixed frame count, so "
             "without this 120 frames means one second for one corpus and four for the "
             "others. 0 keeps each clip's own rate.")
    ap.add_argument(
        "--text-from-npz", action="store_true",
        help="take each clip's caption from its own npz `text` field, written by "
             "scripts/add_text.py. This is what covers GRAB and ParaHome: --text-anno "
             "reads CHOIS's per-sequence JSONs, which exist for OMOMO alone. Embeddings "
             "are deduplicated by string -- 34k clips share 231 captions.")
    ap.add_argument(
        "--keep-list", default=None,
        help="json from scripts/build_keep_list.py. Only its `keep` paths are ingested, "
             "which is how the balance filter reaches the training set: the generation "
             "pass writes every solve and the cut is applied here.")
    ap.add_argument(
        "--text-anno", default=None,
        help="CHOIS's omomo_text_anno_json_data folder. Given, every record gets the "
             "caption for its source sequence plus a precomputed CLIP ViT-B/32 embedding; "
             "omitted, no text is stored and training falls back to the unconditional "
             "baseline. Captions key on the OMOMO sequence name, so `_rot_N` and "
             "`_trans_N` augmentations inherit their `_original`'s caption.",
    )
    ap.add_argument(
        "--test-subjects", default="auto",
        help="comma-separated subject ids to hold out, or 'auto' for the "
             f"{N_AUTO_TEST_SUBJECTS} highest present in the corpus being read.",
    )
    args = ap.parse_args()

    # Our own corpus is nested one level by object (`hu_d04_retargeted/<object>/*.npz`);
    # the published set is flat. Look both ways rather than making the caller pass
    # thirteen paths -- and note the published layout wins if both somehow match, since
    # a flat hit means the caller pointed straight at a leaf.
    files = sorted(glob.glob(os.path.join(args.src, "*.npz"))
                   or glob.glob(os.path.join(args.src, "*", "*.npz")))
    if args.keep_list:
        import json as _json
        keep = {os.path.basename(p) for p in _json.load(open(args.keep_list))["keep"]}
        before = len(files)
        files = [f for f in files if os.path.basename(f) in keep]
        print(f"keep-list: {len(files)}/{before} clips kept "
              f"({os.path.basename(args.keep_list)})")
        if not files:
            raise SystemExit(f"--keep-list matched nothing under {args.src}")
    if not files:
        raise SystemExit(f"no npz in {args.src}/ or {args.src}/*/")
    if args.variants != "all":
        want = set(args.variants.split(","))
        files = [f for f in files
                 if parse_name(os.path.splitext(os.path.basename(f))[0])[3] in want]
        if not files:
            raise SystemExit(f"no sequences with variant in {sorted(want)} under {args.src}")

    present = sorted({parse_name(os.path.splitext(os.path.basename(f))[0])[0] for f in files},
                     key=subject_key)
    if args.test_subjects == "auto":
        # Per CORPUS, not per name prefix. Taking the last N overall holds out OMOMO only,
        # because `sub*` sorts after `s*` -- but splitting on the prefix is not enough
        # either: GRAB and ParaHome both write `sN`, GRAB reaches s10 and ParaHome s200+,
        # so the two highest are always ParaHome and the test split ends up with no GRAB in
        # it. Both versions of this bug produce a held-out number that says nothing about
        # part of what was trained on.
        fam = {}
        for p_ in present:
            fam.setdefault(p_.split(":", 1)[0], []).append(p_)
        test_subjects = set()
        for k, v in fam.items():
            test_subjects |= set(v[-N_AUTO_TEST_SUBJECTS:])
        print(f"  held-out per family: "
              + ", ".join(f"{k}*={sorted(set(v[-N_AUTO_TEST_SUBJECTS:]), key=subject_key)}"
                          for k, v in fam.items()))
    else:
        test_subjects = set(args.test_subjects.split(","))
        unknown = test_subjects - set(present)
        if unknown:
            raise SystemExit(f"held-out subjects not in the corpus: {sorted(unknown)}")
    if test_subjects == set(present):
        raise SystemExit("every subject is held out; nothing would be left to train on")

    print(f"{len(files)} sequences from {args.src}"
          + (f" (variants: {args.variants})" if args.variants != "all" else ""))
    print(f"subjects {len(present)}: {present[0]}..{present[-1]}   "
          f"held out {sorted(test_subjects, key=subject_key)}"
          + ("  (auto)" if args.test_subjects == "auto" else ""))

    # Captions. Keyed by CLIP FILE now, not by source sequence.
    #
    # `--text-anno` reads CHOIS's per-sequence JSONs and covers OMOMO alone; the corpus is
    # three corpora, and GRAB and ParaHome have no file there. `scripts/add_text.py` writes
    # the caption into every npz instead -- ParaHome's own subtitle, CHOIS's sentence for
    # OMOMO, and a synthesis from `intent` + object for GRAB, all normalised onto one verb
    # lexicon. Reading it from the file is what makes the other two corpora conditionable.
    #
    # Embeddings are deduplicated by string: 34,308 files share 231 distinct captions, so
    # encoding per file would be 148x the CLIP calls for the same vectors.
    texts, embeddings = {}, {}
    if args.text_from_npz:
        per_file = {}
        for f in files:
            with np.load(f, allow_pickle=True) as d:
                t = str(d["text"]) if "text" in d.files else ""
            if t.strip():
                per_file[os.path.basename(f)[:-4]] = t.strip()
        n_miss = len(files) - len(per_file)
        print(f"text: {len(per_file)}/{len(files)} clips captioned"
              + (f"  ({n_miss} without)" if n_miss else ""))
        if not per_file:
            raise SystemExit(
                f"--text-from-npz but no clip under {args.src} carries a `text` field. "
                f"Run scripts/add_text.py first.")
        uniq = sorted(set(per_file.values()))
        vecs = encode_texts(uniq, args.device)
        by_str = {t: v for t, v in zip(uniq, vecs)}
        texts = per_file
        embeddings = {k: by_str[t] for k, t in per_file.items()}
        print(f"      CLIP ViT-B/32 -> {vecs.shape[1]}-D, {len(uniq)} distinct captions")
        for t in uniq[:3]:
            print(f"      {t!r}")
    elif args.text_anno:
        if not os.path.isdir(args.text_anno):
            raise SystemExit(f"--text-anno is not a directory: {args.text_anno}")
        keys = sorted({"_".join(os.path.basename(f).split("_")[:3]).replace(".npz", "")
                       for f in files})
        texts = load_text_annotations(args.text_anno, keys)
        print(f"text: {len(texts)}/{len(keys)} source sequences annotated "
              f"({100 * len(texts) / max(len(keys), 1):.1f}%)")
        if not texts:
            raise SystemExit(
                f"no captions matched under {args.text_anno}. Expected files named "
                f"<sequence>.json, e.g. {keys[0]}.json"
            )
        ordered = sorted(texts)
        vecs = encode_texts([texts[k] for k in ordered], args.device)
        embeddings = {k: v for k, v in zip(ordered, vecs)}
        print(f"      CLIP ViT-B/32 -> {vecs.shape[1]}-D, {len(embeddings)} embeddings")
        for k in ordered[:3]:
            print(f"      {k}: {texts[k]!r}")

    fk_hands = ForwardKinematics(
        paths.URDF, body_names=HAND_NAMES, device=args.device
    )
    hand_points = R.load_hand_points(
        f"{MODELS}/assets", num_points=args.hand_points, device=args.device
    )

    # One mesh per object name, loaded lazily. These must be the meshes the retargeting
    # solved against -- see the note in repr.object_verts_world, and the
    # `_WRONG_OBJECT_SCALE` corpus on disk for what a same-topology different-scale copy
    # costs. scripts/make_object_assets.py builds all thirteen under holosoma's models
    # tree, which is where the retargeter reads them from; the published dataset ships
    # only largebox (byte-identical to holosoma's), so it is the G1-era fallback.
    OBJ_ROOTS = [os.path.dirname(MODELS), os.path.join(DATASET, "models")]
    meshes = {}

    def object_verts(name):
        if name not in meshes:
            path = next((p for p in (os.path.join(r, name, f"{name}.obj") for r in OBJ_ROOTS)
                         if os.path.exists(p)), None)
            if path is None:
                raise SystemExit(
                    f"no mesh for object '{name}': looked for {name}/{name}.obj under "
                    + " and ".join(OBJ_ROOTS)
                    + "\nRun scripts/make_object_assets.py to build the missing ones."
                )
            print(f"  mesh {name}: {path}")
            meshes[name] = R.load_rest_verts(path, device=args.device)
        return meshes[name]

    # Shape descriptors, one per object rather than one per clip: they do not vary with
    # the motion, and 3072 floats on each of 3956 records would be 47 MB of the same
    # thirteen vectors repeated. The dataset joins them back on `entry["object"]`.
    obj_geo = {}

    def geometry(name):
        if name not in obj_geo:
            bps, kpts = object_geometry(object_verts(name), n_basis=args.bps_points,
                                        n_kpts=args.obj_kpts)
            obj_geo[name] = {"bps": bps.astype(np.float32),
                             "kpts": kpts.astype(np.float32)}
        return obj_geo[name]

    train, test = {}, {}
    dropped = []
    n_frames = 0
    t0 = time.time()

    for i, path in enumerate(files):
        stem = os.path.splitext(os.path.basename(path))[0]
        subject, obj_name, seq_id, variant = parse_name(stem)

        d = np.load(path)
        qpos = d["qpos"].astype(np.float32)
        layout = detect_base_layout(qpos) if args.base_layout == "auto" else args.base_layout
        if layout == "published":
            qpos = reorder_published_to_mujoco(qpos)
        if i == 0:
            print(f"base layout: {layout}"
                  + ("  (detected)" if args.base_layout == "auto" else "  (forced)"))
        fps = float(d["fps"])
        if args.fps and abs(fps - args.fps) > 1e-6:
            qpos = resample_qpos(qpos, fps, args.fps)
            fps = float(args.fps)

        q = torch.from_numpy(qpos).to(args.device)
        dist = R.hand_surface_distance(
            q, fk_hands, hand_points, object_verts(obj_name), chunk=args.chunk
        )
        contact = (dist < args.contact_threshold).to(torch.uint8).cpu().numpy()

        # A box that travels across the floor while nothing touches it is not something
        # we want a generative model to reproduce -- it would learn that objects follow
        # the hands from 5 cm away. These are all floor-slide clips: the human pushes
        # with an outstretched palm, and the G1's shorter rubber hand ends up short.
        # Lifting clips are never affected; every sequence that gets the box off the
        # floor has proper contact.
        xy = slice(R.QPOS_OBJ.start, R.QPOS_OBJ.start + 2)
        travel = float(np.linalg.norm(qpos[:, xy] - qpos[0, xy], axis=1).max())
        if not args.keep_uncontacted and travel > args.move_threshold and not contact.any():
            dropped.append((stem, travel, float(dist.min())))
            continue

        entry = {
            "seq_name": stem,
            "subject": subject,
            "object": obj_name,
            "seq_id": seq_id,
            "variant": variant,
            "qpos": qpos,  # [T, 7+NUM_JOINTS+7] float32, MuJoCo layout
            "contact": contact,  # [T,2] uint8, left/right wrist
            "feet_contact": feet_contact_labels(
                qpos, paths.mjcf_with(obj_name), fps,
                args.foot_on_floor, args.foot_max_speed),  # [T,4] uint8
            "static": static_flag(contact, qpos[:, R.QPOS_OBJ.start:R.QPOS_OBJ.start + 3],
                                  fps, args.static_speed),  # [T] uint8
            "fps": fps,
        }
        geometry(obj_name)  # populate the side table; the record only carries the name
        if args.text_from_npz:
            # Keyed by clip, because the caption is written per clip. ParaHome cuts several
            # segments out of one session and each carries its own subtitle, so a
            # source-sequence key would give all of them the first one's caption.
            k = os.path.basename(path)[:-4]
            entry["text"] = texts.get(k)
            entry["text_emb"] = embeddings.get(k)        # [512] float32, or None
        elif args.text_anno:
            src_key = f"{subject}_{obj_name}_{seq_id}"
            entry["text"] = texts.get(src_key)
            entry["text_emb"] = embeddings.get(src_key)  # [512] float32, or None
        target = test if subject in test_subjects else train
        target[len(target)] = entry
        n_frames += len(qpos)

        if (i + 1) % 200 == 0 or i + 1 == len(files):
            el = time.time() - t0
            print(f"  {i + 1}/{len(files)}  {n_frames} frames  {el:.0f}s")

    if dropped:
        srcs = sorted({"_".join(s.split("_")[:3]) for s, _, _ in dropped})
        print(f"\ndropped {len(dropped)} files from {len(srcs)} source sequences: "
              f"object moved but no hand ever came within {args.contact_threshold * 100:.0f} cm")
        print(f"  (pass --keep-uncontacted to keep them)")
        for stem, travel, gap in dropped[:5]:
            print(f"    {stem:34s} travel {travel:.2f} m   closest {gap * 100:.1f} cm")
        if len(dropped) > 5:
            print(f"    ... and {len(dropped) - 5} more")

    os.makedirs(args.out, exist_ok=True)
    gp = os.path.join(args.out, "object_geo.p")
    with open(gp, "wb") as f:
        pickle.dump(obj_geo, f)
    k = next(iter(obj_geo.values()))
    print(f"object geometry: {len(obj_geo)} objects, bps {k['bps'].shape[0]}-D, "
          f"kpts {k['kpts'].shape} -> {gp}")

    every_static = np.concatenate([v["static"] for v in
                                   list(train.values()) + list(test.values())])
    print(f"static frames: {every_static.mean() * 100:.1f}% "
          f"(neither hand in contact and object slower than {args.static_speed} m/s)")
    fc = np.concatenate([v["feet_contact"] for v in
                         list(train.values()) + list(test.values())])
    print(f"feet contact: L-heel {fc[:, 0].mean()*100:.0f}%  L-tip {fc[:, 1].mean()*100:.0f}%  "
          f"R-heel {fc[:, 2].mean()*100:.0f}%  R-tip {fc[:, 3].mean()*100:.0f}%  "
          f"(sole below {args.foot_on_floor*100:.0f} cm and slower than "
          f"{args.foot_max_speed} m/s)")
    for name, split in [("train", train), ("test", test)]:
        p = os.path.join(args.out, f"{name}_g1_omomo_seq.p")
        with open(p, "wb") as f:
            pickle.dump(split, f)
        mb = os.path.getsize(p) / 1e6
        frames = sum(len(v["qpos"]) for v in split.values())
        subs = sorted({v["subject"] for v in split.values()})
        print(f"{name}: {len(split)} sequences, {frames} frames, {mb:.0f} MB -> {p}")
        print(f"       subjects {subs}")

    # Per-object counts, because the thing that decides whether this set is worth
    # training on is whether it is balanced -- 51% of the augmented corpus is largebox
    # and tripod, and that is invisible in a total.
    for name, split in [("train", train), ("test", test)]:
        by_obj = {}
        for v in split.values():
            by_obj[v["object"]] = by_obj.get(v["object"], 0) + 1
        if by_obj:
            print(f"{name} by object: "
                  + "  ".join(f"{k} {v}" for k, v in sorted(by_obj.items())))

    if args.text_anno:
        # Per-clip coverage, which is the number that matters for training -- the
        # per-source-sequence figure printed earlier does not account for how many clips
        # each annotated sequence expands into.
        for name, split in [("train", train), ("test", test)]:
            if not split:
                continue
            n = sum(1 for v in split.values() if v.get("text_emb") is not None)
            print(f"{name} text coverage: {n}/{len(split)} clips "
                  f"({100 * n / len(split):.1f}%); the rest train as text-unconditioned")

    # A contact label that is on for every frame, or never, means the threshold is wrong.
    # Note train and test are both keyed 0..n-1, so they have to be chained as values,
    # not merged as dicts.
    every = list(train.values()) + list(test.values())
    allc = np.concatenate([v["contact"] for v in every])
    print(f"\ncontact: left {allc[:, 0].mean() * 100:.1f}% of frames, "
          f"right {allc[:, 1].mean() * 100:.1f}%")
    per_seq = np.array([v["contact"].any(0).all() for v in every])
    print(f"sequences where both hands make contact at some point: "
          f"{per_seq.sum()}/{len(per_seq)}")


if __name__ == "__main__":
    main()
