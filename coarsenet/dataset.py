"""CoarseNet training set over G1 trajectories.

Mirrors `manip/data/cano_traj_dataset.py`: fixed-length windows, each canonicalised
by its own first frame, then min-max normalised to [-1, 1].

Canonicalisation is the same idea as the SMPL version's `rotate_at_frame_w_obj` ---
yaw the whole window so the root faces a fixed direction at frame 0, and put the root
over the origin --- but it runs on `qpos` instead of on joint rotations, which makes it
exact and nearly free: rotate the floating base and the object, leave the 29 joint
angles alone (a rotation about gravity does not change any of them), then FK.

Two differences from the SMPL version worth knowing:
  * the SMPL root's local x axis points left, so its forward vector needs a detour;
    the G1's pelvis x axis already points forward, so the yaw is read straight off it.
  * the floor is z = 0 here, not y = 0.

Build the normalisation statistics before first use:
    python -m manip.coarsenet.dataset --compute-stats
"""

import argparse
import os
import pickle

import numpy as np
import pytorch3d.transforms as transforms
import torch
from torch.utils.data import Dataset

from manip.coarsenet import paths
from manip.coarsenet import repr as R
from manip.coarsenet.fk import BODY_NAMES, NUM_JOINTS, ForwardKinematics

MODELS = paths.MODELS
DEFAULT_URDF = paths.URDF
# The representation dimension is part of the filename. Without it, computing statistics
# for the 86-D minimal representation silently overwrites the 365-D file in the same data
# folder, and every later 365-D checkpoint then denormalises with an 86-long vector -- a
# shape error if you are lucky and garbage if the broadcast happens to work. Older 365-D
# files without the suffix are still read, so existing folders keep working.
STATS_NAME = "g1_min_max_mean_std_window_{window}_d{dim}.p"

# Faces kept per object convex hull. 64 covers the boxes and cases outright;
# airplane's hull has 2082 and trashcan's 1418, and those get truncated.
HULL_FACES = 64

# Dimensions that are already bounded and meaningful on their own scale. Min-max
# normalising sin/cos would stretch a joint that barely moves across the full [-1, 1]
# range and make the network chase noise; contact labels must stay 0/1 so the
# threshold the downstream tracker applies still means something.
PASSTHROUGH = [R.JOINT_SIN, R.JOINT_COS, R.CONTACT, R.CONTACT_FEET]


def _passthrough_mask(dim):
    m = torch.zeros(dim, dtype=torch.bool)
    for s in PASSTHROUGH:
        m[s] = True
    return m


def canonicalize_qpos(qpos):
    """Yaw-align and centre a window on its first frame.

    Returns the transformed qpos plus the (yaw, translation) needed to undo it.
    """
    root_rot = transforms.quaternion_to_matrix(qpos[0:1, 3:7])  # [1,3,3]
    fwd = root_rot[0, :, 0]  # pelvis x axis in world
    yaw = torch.atan2(fwd[1], fwd[0])

    c, s = torch.cos(-yaw), torch.sin(-yaw)
    Rz = torch.stack([
        torch.stack([c, -s, torch.zeros_like(c)]),
        torch.stack([s, c, torch.zeros_like(c)]),
        torch.tensor([0.0, 0.0, 1.0], dtype=qpos.dtype, device=qpos.device),
    ])

    offset = qpos[0, 0:3].clone()
    offset[2] = 0.0  # keep heights: the floor is at z = 0 and must stay there

    out = qpos.clone()
    out[:, 0:3] = (qpos[:, 0:3] - offset) @ Rz.T
    out[:, 3:7] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, 3:7])
    )
    o = R.QPOS_OBJ  # 36:43 (g1) / 38:45 (hu_d04)
    out[:, o.start:o.start + 3] = (qpos[:, o.start:o.start + 3] - offset) @ Rz.T
    out[:, o.start + 3:o.stop] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, o.start + 3:o.stop])
    )
    # Joint angles (7:36) are untouched -- a rotation about gravity does not change them.
    return out, yaw, offset


def world_to_canonical(qpos, yaw, offset):
    """Apply a KNOWN (yaw, offset) forward, the exact inverse of `uncanonicalize_qpos`.

    `canonicalize_qpos` derives the transform from the window's own first frame, which is
    what training wants. Chained sampling wants the other thing: window N+1's frame is
    already fixed by where window N ended, and the route, the object and the end keyframe
    all have to be brought into THAT frame. Doing it by hand at three call sites is how
    the two directions drift apart, so it lives here beside its inverse.
    """
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    Rz = torch.stack([
        torch.stack([c, -s, torch.zeros_like(c)]),
        torch.stack([s, c, torch.zeros_like(c)]),
        torch.tensor([0.0, 0.0, 1.0], dtype=qpos.dtype, device=qpos.device),
    ])
    out = qpos.clone()
    out[:, 0:3] = (qpos[:, 0:3] - offset) @ Rz.T
    out[:, 3:7] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, 3:7])
    )
    o = R.QPOS_OBJ
    out[:, o.start:o.start + 3] = (qpos[:, o.start:o.start + 3] - offset) @ Rz.T
    out[:, o.start + 3:o.stop] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, o.start + 3:o.stop])
    )
    return out


def uncanonicalize_qpos(qpos, yaw, offset):
    """Inverse of `canonicalize_qpos`, for playing a generated window back in world."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    Rz = torch.stack([
        torch.stack([c, -s, torch.zeros_like(c)]),
        torch.stack([s, c, torch.zeros_like(c)]),
        torch.tensor([0.0, 0.0, 1.0], dtype=qpos.dtype, device=qpos.device),
    ])
    out = qpos.clone()
    out[:, 0:3] = qpos[:, 0:3] @ Rz.T + offset
    out[:, 3:7] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, 3:7])
    )
    o = R.QPOS_OBJ
    out[:, o.start:o.start + 3] = qpos[:, o.start:o.start + 3] @ Rz.T + offset
    out[:, o.start + 3:o.stop] = transforms.matrix_to_quaternion(
        Rz @ transforms.quaternion_to_matrix(qpos[:, o.start + 3:o.stop])
    )
    return out


class G1ObjectTrajDataset(Dataset):
    def __init__(
        self,
        train,
        data_folder,
        window=120,
        urdf=DEFAULT_URDF,
        min_len=30,
        stats=None,
        load_stats=True,
        device="cpu",
    ):
        self.train = train
        self.window = window
        self.data_folder = data_folder
        self.fk = ForwardKinematics(urdf, body_names=BODY_NAMES, device=device)
        self.device = device

        split = "train" if train else "test"
        with open(os.path.join(data_folder, f"{split}_g1_omomo_seq.p"), "rb") as f:
            self.data_dict = pickle.load(f)

        # Same enumeration as the SMPL dataset: stride window//4, drop stubs.
        self.windows = []
        for idx, entry in self.data_dict.items():
            n = len(entry["qpos"])
            for start in range(0, n, window // 4):
                end = min(start + window, n)
                if end - start < min_len:
                    continue
                self.windows.append((idx, start, end))

        if stats is None and load_stats:
            p = os.path.join(data_folder, STATS_NAME.format(window=window, dim=R.REPR_DIM))
            if not os.path.exists(p):
                # 这里曾回退到无维度后缀的 legacy 统计文件，闸门是 R.MINIMAL——那个
                # 旗标随 365 维表示一起删了，这个分支一走就是 AttributeError，而且
                # 旧统计对现在的表示本来就不成立。缺就缺，重算。
                raise FileNotFoundError(
                    f"{p}\nrun: python -m manip.coarsenet.dataset --compute-stats")
            with open(p, "rb") as f:
                stats = pickle.load(f)
        # Text is optional: it only exists if preprocessing was pointed at CHOIS's
        # `omomo_text_anno_json_data`. Probing the records rather than a flag keeps an
        # older pickle loadable.
        # Key presence, not the first record's value: preprocessing writes the key for
        # every record once text is enabled, but leaves it None where CHOIS has no
        # annotation for that sequence. Reading the first record's value would turn the
        # whole split's text off whenever record 0 happened to be one of those.
        self.has_text = any("text_emb" in e for e in self.data_dict.values())
        self.text_dim = next((len(e["text_emb"]) for e in self.data_dict.values()
                              if e.get("text_emb") is not None), 0)

        # Object geometry lives in one side table keyed by object name, not on every
        # record: it does not vary with the motion, and thirteen 3072-vectors repeated
        # 3956 times would be 47 MB of duplication.
        gp = os.path.join(data_folder, "object_geo.p")
        self.obj_geo = {}
        if os.path.exists(gp):
            with open(gp, "rb") as f:
                self.obj_geo = pickle.load(f)
        self.has_geo = bool(self.obj_geo)
        # Convex-hull face planes per object, in the object's own centred frame. Used by
        # the training-time penetration loss; built once here because ConvexHull is a CPU
        # scipy call and rebuilding it per batch would dominate the step.
        self.obj_hull = {}
        if self.obj_geo:
            from scipy.spatial import ConvexHull
            for name, g in self.obj_geo.items():
                try:
                    eq = ConvexHull(np.asarray(g["kpts"], dtype=np.float64)).equations
                except Exception:
                    continue
                if len(eq) > HULL_FACES:
                    # Keep the faces furthest from the centroid. Dropping faces can only
                    # enlarge the half-space intersection, so this errs towards reporting
                    # penetration where there is none -- the safe direction for a
                    # one-sided push-out term, which then does nothing extra.
                    eq = eq[np.argsort(eq[:, 3])[:HULL_FACES]]
                self.obj_hull[name] = eq.astype(np.float32)
        first = next(iter(self.obj_geo.values()), None)
        self.bps_dim = len(first["bps"]) if first is not None else 0
        self.n_kpts = len(first["kpts"]) if first is not None else 0
        self.has_static = any("static" in e for e in self.data_dict.values())

        self.stats = stats
        if stats is not None:
            self.min = torch.as_tensor(stats["min"], dtype=torch.float32)
            self.max = torch.as_tensor(stats["max"], dtype=torch.float32)
            self.span = (self.max - self.min).clamp_min(1e-6)
        self.passthrough = _passthrough_mask(R.REPR_DIM)

    def __len__(self):
        return len(self.windows)

    def encode_window(self, idx, start, end):
        """Canonicalised, unnormalised representation for one window."""
        entry = self.data_dict[idx]
        qpos = torch.from_numpy(entry["qpos"][start:end]).float().to(self.device)
        contact = torch.from_numpy(entry["contact"][start:end]).float().to(self.device)
        # Feet-floor contact is invariant to canonicalisation: yaw-aligning and centring in
        # xy cannot change whether a sole is on the floor, and canonicalize_qpos leaves z
        # alone for exactly that reason.
        feet = entry.get("feet_contact")
        feet = (torch.from_numpy(feet[start:end]).float().to(self.device)
                if feet is not None else None)
        cano, yaw, offset = canonicalize_qpos(qpos)
        # The object-rotation reference travels with the window: OBJ_ROT6D is relative to
        # it, so decode and every geometric loss need it back.
        ref = R.object_ref_rot(cano)
        return R.encode(cano, self.fk, contact=contact, feet=feet), yaw, offset, ref

    def normalize(self, x):
        """-> [-1, 1] on the min-max dimensions, untouched on the rest."""
        if self.stats is None:
            raise RuntimeError("no normalisation statistics; run --compute-stats first")
        lo, span = self.min.to(x.device), self.span.to(x.device)
        out = 2.0 * (x - lo) / span - 1.0
        return torch.where(self.passthrough.to(x.device), x, out)

    def denormalize(self, x):
        lo, span = self.min.to(x.device), self.span.to(x.device)
        out = (x + 1.0) / 2.0 * span + lo
        return torch.where(self.passthrough.to(x.device), x, out)

    def __getitem__(self, i):
        idx, start, end = self.windows[i]
        entry = self.data_dict[idx]
        x, yaw, offset, obj_ref = self.encode_window(idx, start, end)
        actual = x.shape[0]

        motion = self.normalize(x)
        if actual < self.window:
            pad = torch.zeros(self.window - actual, R.REPR_DIM, dtype=motion.dtype)
            motion = torch.cat([motion, pad], dim=0)
            x = torch.cat([x, pad.clone()], dim=0)

        mask = torch.zeros(self.window, dtype=torch.float32)
        mask[:actual] = 1.0

        out = {
            "motion": motion,  # [window, REPR_DIM] normalised
            "ori_motion": x,  # [window, REPR_DIM] canonicalised, unnormalised
            "mask": mask,  # [window]
            "seq_len": actual,
            "seq_name": entry["seq_name"],
            "obj_name": entry["object"],
            "cano_yaw": yaw,
            "cano_offset": offset,
            "obj_ref_rot": obj_ref,                       # [3,3]
            "obj_ref_rot6d": transforms.matrix_to_rotation_6d(obj_ref),   # [6], for the condition
            "window_s_idx": start,
            "window_e_idx": end,
        }
        # Only present when preprocessing found CHOIS's language annotations. A sequence
        # with no annotation gets a zero vector rather than being dropped, which is the
        # same thing text dropout produces during training -- so it degrades to
        # "unconditioned on text" instead of biasing towards some other sequence's caption.
        if self.has_text:
            emb = entry.get("text_emb")
            out["text_emb"] = (torch.zeros(self.text_dim, dtype=torch.float32)
                               if emb is None else torch.as_tensor(emb, dtype=torch.float32))
            out["text"] = entry.get("text") or ""
        # Which hands this clip uses, as a switch the sampler can override. Derived from
        # the window's own contact channels rather than the whole sequence: a 4 s window
        # of a 20 s clip may legitimately use fewer hands than the clip as a whole.
        #
        # The third channel says whether the first two mean anything. Without it "neither
        # hand" -- a real state, 44 clips in train -- and "unspecified" are the same input
        # [0, 0], and a model trained with switch dropout cannot tell them apart.
        # One-hot over {one-handed, two-handed}. No left/right: the task does not need
        # the distinction, and separating them halved the data per class and turned
        # "left hand on an object only ever grasped with the right" into an
        # out-of-distribution request -- which is most of why the left setting only
        # complied 16-31% of the time. Merged, "one-handed" is 1612 training clips
        # instead of 423 and 1189.
        #
        # No `specified` flag either: with a one-hot, all-zero already means unspecified
        # unambiguously, which is what the 20% dropout produces and what the CFG
        # unconditional branch needs. Clips with no holding period get [0, 0] too --
        # neither label applies to them, so "nothing to say" is the honest encoding.
        #
        # A hand counts as participating if it is on the object for >=70% of the frames
        # where either hand is. Not "touched at some point": the 5-frame rule that
        # preceded this called a clip two-handed when its left hand brushed the object
        # once and then sat 44.5 cm away for the rest of the carry.
        c = x[:actual, R.CONTACT] > 0.5
        hold = c.any(dim=1)
        two = one = 0.0
        if hold.sum() >= 5:
            f = c[hold].float().mean(dim=0)
            n = int(f[0] >= 0.7) + int(f[1] >= 0.7)
            two, one = float(n == 2), float(n == 1)
        out["hand_mode"] = torch.tensor([one, two])

        if self.has_geo:
            g = self.obj_geo[entry["object"]]
            out["bps"] = torch.as_tensor(g["bps"], dtype=torch.float32)
            out["obj_kpts"] = torch.as_tensor(g["kpts"], dtype=torch.float32)
            # Hull planes with the frame-0 reference rotation folded into the normals, so
            # the penetration term works from the predicted RELATIVE object rotation alone
            # and never needs `obj_ref_rot` threaded into the loss. A hand point maps to
            # the object frame as `ref^T rel^T (p - t)`, and
            # `n . (ref^T rel^T (p-t)) == (ref n) . (rel^T (p-t))`.
            #
            # Padding rows are `n = 0, d = -1e6`. The signed distance is a MAX over faces,
            # so a row that always evaluates to -1e6 can never win it; padding with a large
            # positive constant instead would read every point as outside and silently
            # disable the term.
            eq = self.obj_hull.get(entry["object"])
            h = torch.zeros(HULL_FACES, 4, dtype=torch.float32)
            h[:, 3] = -1e6
            if eq is not None:
                h[:len(eq), :3] = torch.as_tensor(eq[:, :3]) @ obj_ref.T.float()
                h[:len(eq), 3] = torch.as_tensor(eq[:, 3])
            out["obj_hull"] = h
        if self.has_static:
            # Padded frames are never static -- they are not frames. Marking them static
            # would condition the object onto the zero-padding, which is the same trap
            # build_cond_mask avoids for the final-pose waypoint.
            s = torch.zeros(self.window, dtype=torch.float32)
            s[:actual] = torch.as_tensor(entry["static"][start:end], dtype=torch.float32)
            out["static"] = s
        return out


def compute_stats(data_folder, window=120, urdf=DEFAULT_URDF, device="cuda"):
    """Per-dimension min/max/mean/std over every training window."""
    ds = G1ObjectTrajDataset(
        True, data_folder, window=window, urdf=urdf, load_stats=False, device=device
    )

    n = 0
    lo = torch.full((R.REPR_DIM,), float("inf"), device=device)
    hi = torch.full((R.REPR_DIM,), float("-inf"), device=device)
    s1 = torch.zeros(R.REPR_DIM, dtype=torch.float64, device=device)
    s2 = torch.zeros(R.REPR_DIM, dtype=torch.float64, device=device)

    for i, (idx, start, end) in enumerate(ds.windows):
        x, _, _, _ = ds.encode_window(idx, start, end)
        lo = torch.minimum(lo, x.min(0).values)
        hi = torch.maximum(hi, x.max(0).values)
        s1 += x.double().sum(0)
        s2 += (x.double() ** 2).sum(0)
        n += x.shape[0]
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(ds.windows)} windows, {n} frames")

    mean = (s1 / n).float()
    std = ((s2 / n - (s1 / n) ** 2).clamp_min(0).sqrt()).float()
    stats = {
        "min": lo.cpu().numpy(),
        "max": hi.cpu().numpy(),
        "mean": mean.cpu().numpy(),
        "std": std.cpu().numpy(),
        "num_frames": n,
        "num_windows": len(ds.windows),
        "window": window,
    }

    out = os.path.join(data_folder, STATS_NAME.format(window=window, dim=R.REPR_DIM))
    with open(out, "wb") as f:
        pickle.dump(stats, f)
    print(f"\n{len(ds.windows)} windows, {n} frames -> {out}")

    for name in ["OBJ_TRANS", "OBJ_ROT6D", "ROOT_POS", "ROOT_ROT6D", "JOINT_SIN",
                 "JOINT_COS", "CONTACT", "CONTACT_FEET"]:
        sl = getattr(R, name)
        print(f"  {name:11s} min {lo[sl].min():8.3f}  max {hi[sl].max():8.3f}  "
              f"std {std[sl].mean():7.4f}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default="./data/g1_omomo")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--compute-stats", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.compute_stats:
        compute_stats(args.data_folder, window=args.window, device=args.device)
    else:
        ds = G1ObjectTrajDataset(True, args.data_folder, window=args.window)
        print(f"{len(ds)} windows over {len(ds.data_dict)} sequences")
        b = ds[0]
        for k, v in b.items():
            print(f"  {k:14s} {tuple(v.shape) if torch.is_tensor(v) else v}")
