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

Usage:
  python -m manip.coarsenet.preprocess_omomo --out ./data/g1_omomo
"""

import argparse
import glob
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

# Held out for evaluation. sub16 is the highest subject id present in robot-object,
# matching how HLI holds out its top subject ids rather than splitting within a subject.
TEST_SUBJECTS = {"sub16"}

NAME_RE = re.compile(r"^(sub\d+)_([a-z]+)_(\d+)_(.+)$")


def parse_name(stem):
    """`sub3_largebox_003_rot_1` -> ('sub3', 'largebox', '003', 'rot_1')."""
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(f"unexpected sequence name: {stem}")
    return m.groups()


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
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.npz")))
    if not files:
        raise SystemExit(f"no npz under {args.src}")
    print(f"{len(files)} sequences from {args.src}")

    fk_hands = ForwardKinematics(
        paths.URDF, body_names=HAND_NAMES, device=args.device
    )
    hand_points = R.load_hand_points(
        f"{MODELS}/assets", num_points=args.hand_points, device=args.device
    )

    # One mesh per object name, loaded lazily. These must be the meshes the retargeting
    # used -- see the note in repr.object_verts_world.
    meshes = {}

    def object_verts(name):
        if name not in meshes:
            path = f"{DATASET}/models/{name}/{name}.obj"
            if not os.path.exists(path):
                raise SystemExit(f"no mesh for object '{name}' at {path}")
            meshes[name] = R.load_rest_verts(path, device=args.device)
        return meshes[name]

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
            "contact": contact,  # [T,2] uint8, left/right
            "fps": fps,
        }
        target = test if subject in TEST_SUBJECTS else train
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
    for name, split in [("train", train), ("test", test)]:
        p = os.path.join(args.out, f"{name}_g1_omomo_seq.p")
        with open(p, "wb") as f:
            pickle.dump(split, f)
        mb = os.path.getsize(p) / 1e6
        frames = sum(len(v["qpos"]) for v in split.values())
        subs = sorted({v["subject"] for v in split.values()})
        print(f"{name}: {len(split)} sequences, {frames} frames, {mb:.0f} MB -> {p}")
        print(f"       subjects {subs}")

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
