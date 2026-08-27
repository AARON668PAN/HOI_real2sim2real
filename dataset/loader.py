"""Processed pack -> training batches. The only online data entry.

Pack columns are [T, 51] = qpos 45 | wrist contact 2 | feet contact 4 (see build.py).
Per window this file: slices -> canonicalizes (yaw/offset to frame 0) -> encodes via
dataset.representation -> pads. Object rotation channels come out relative to the
window's first frame by construction of `encode`.

Sample contract (dict from __getitem__; train.py / sample.py accept only these keys):

    motion        [W, 363]  float32  encoded motion, PER-DIM NORMALIZED; channel
                                     map in representation.py, raw units via
                                     `denormalize` (the single conversion point)
    wrist_contact [W, 2]    float32  GT per-hand hold labels -- gate/anchor for
                                     L_in_hand and for eval; NOT a model channel
    mask          [W]       bool     valid frames; False on the zero-pad of a short clip
    bps           [3072]    float32  object BPS deltas (build-time, seed 0)
    obj_kpts      [256, 3]  float32  object surface keypoints (for geometric losses)
    obj_ref_rot   [3, 3]    float32  window frame-0 object heading (decode / losses)
    obj_ref_rot6d [6]       float32  same, 6D (condition channel)
    text_emb      [512]     float32  CLIP embedding; zeroed whole with text_drop
    name          str                sequence name, for debug and eval

Rules:
  1. No feature computation here -- BPS/labels are build.py products, read only;
  2. Randomness (window start, text drop) lives in __getitem__ and only when train=True;
     eval (train=False) is deterministic, windows tiled from 0 at a fixed stride;
  3. An empty index at construction fails immediately; never run as "0 windows";
  4. schema v2 normalizes per-dim with TRAIN-split stats, cached as
     stats_v2.npz beside the pack; delete that file to force a recompute. The
     global p/R channels are FK products computed here at encode time.

Self-test:  python -m dataset.loader   (tiny synthetic pack, full path incl. encode)
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import representation as REP

QPOS_COLS = 45
CONTACT_COLS = slice(45, 47)
FEET_COLS = slice(47, 51)


def canonicalize_window(qpos):
    """Yaw-align and centre a window on its first frame (root AND object).

    Math ported from the legacy dataset.canonicalize_qpos: rotate about gravity so the
    pelvis x-axis of frame 0 faces +x, translate so frame-0 root xy sits at the origin
    (z untouched -- the floor must stay at z=0). Joint angles are invariant.
    """
    root0 = REP._quat_wxyz_to_mat(qpos[0:1, 3:7])[0]
    fwd = root0[:, 0]
    yaw = torch.atan2(fwd[1], fwd[0])
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    Rz = torch.stack([
        torch.stack([c, -s, torch.zeros_like(c)]),
        torch.stack([s, c, torch.zeros_like(c)]),
        torch.tensor([0.0, 0.0, 1.0], dtype=qpos.dtype)])
    offset = qpos[0, 0:3].clone()
    offset[2] = 0.0
    out = qpos.clone()
    out[:, 0:3] = (qpos[:, 0:3] - offset) @ Rz.T
    out[:, 3:7] = REP._mat_to_quat_wxyz(Rz @ REP._quat_wxyz_to_mat(qpos[:, 3:7]))
    o = REP.QPOS_OBJ
    out[:, o.start:o.start + 3] = (qpos[:, o.start:o.start + 3] - offset) @ Rz.T
    out[:, o.start + 3:o.stop] = REP._mat_to_quat_wxyz(
        Rz @ REP._quat_wxyz_to_mat(qpos[:, o.start + 3:o.stop]))
    return out


class HOIDataset(Dataset):
    def __init__(self, pack_dir, split="train", window=120, train=True,
                 stride=30, text_drop=0.1):
        self.window, self.train, self.text_drop = window, train, text_drop
        z = np.load(os.path.join(pack_dir, f"{split}.npz"))
        self.seqs = {k: z[k].astype(np.float32) for k in z.files}
        # FK fills the global p/R channels. Imported lazily: dataset must stay
        # importable without the HOI package's model dependencies.
        from HOI.utils.fk import BODY_NAMES, ForwardKinematics
        from HOI.utils.paths import URDF
        self.fk = ForwardKinematics(URDF, body_names=BODY_NAMES)
        self.mean, self.std = self._stats(pack_dir, stride)
        self.geo = self._opt(pack_dir, "geometry.npz")
        self.text = self._opt(pack_dir, "text.npz")
        meta_p = os.path.join(pack_dir, "meta.json")
        self.meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        self.objects = {n: v.get("object", "largebox")
                        for n, v in self.meta.get("seqs", {}).items()}
        if self.meta:
            print(f"[loader] {split}: schema {self.meta.get('schema','?')}, "
                  f"{len(self.seqs)} seqs, sources {self.meta.get('n_source','?')}")
        self.index = []
        for name, arr in self.seqs.items():
            T = len(arr)
            if train:
                self.index.append((name, -1))            # -1 = roll the start at sample time
            else:
                for t0 in range(0, max(T - window, 0) + 1, stride):
                    self.index.append((name, t0))
        assert self.index, f"empty dataset: {pack_dir}/{split} -- fail here if the path is wrong"
        boost = float(os.environ.get("HOID_ONEHAND_BOOST", "0"))
        if train and boost > 1:
            # Oversample one-hand carries: a clip where exactly one wrist ever
            # holds enters the train index `boost` times. Env-gated experiment
            # knob (2026-08-26): one-hand small-object grip is the weakest
            # skill and GRAB is only ~18% of carry3 frames.
            one = [n for n, arr in self.seqs.items()
                   if (arr[:, 45:47].max(0) > 0.5).sum() == 1]
            self.index += [(n, -1) for n in one
                           for _ in range(int(round(boost)) - 1)]
            print(f"[loader] one-hand boost x{int(round(boost))}: "
                  f"{len(one)}/{len(self.seqs)} seqs oversampled")

    def _stats(self, pack_dir, stride):
        """Per-dim mean/std over eval-tiled windows of the TRAIN split, cached.
        Window-tiled (not per-sequence) because canonicalization is per-window.
        """
        cache = os.path.join(pack_dir, "stats_v2.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            if z["mean"].shape == (REP.DIM,):
                return torch.from_numpy(z["mean"]), torch.from_numpy(z["std"])
            print(f"[loader] cached stats are {z['mean'].shape[0]}-D, repr is "
                  f"{REP.DIM}-D -- recomputing")
        print(f"[loader] computing normalization stats -> {cache}")
        # Always TRAIN-split statistics, whichever split this dataset serves.
        z = np.load(os.path.join(pack_dir, "train.npz"))
        seqs = {k: z[k].astype(np.float32) for k in z.files}
        s1 = torch.zeros(REP.DIM, dtype=torch.float64)
        s2 = torch.zeros(REP.DIM, dtype=torch.float64)
        n = 0
        for arr in seqs.values():
            T = len(arr)
            for t0 in range(0, max(T - self.window, 0) + 1, stride):
                w = torch.from_numpy(arr[t0:t0 + self.window])
                qpos = canonicalize_window(w[:, :QPOS_COLS])
                x = REP.encode(qpos, feet=w[:, FEET_COLS], fk=self.fk).double()
                s1 += x.sum(0)
                s2 += (x * x).sum(0)
                n += len(x)
        mean = (s1 / n)
        std = (s2 / n - mean * mean).clamp_min(0).sqrt()
        std[std < 1e-6] = 1.0
        mean, std = mean.float(), std.float()
        np.savez(cache, mean=mean.numpy(), std=std.numpy())
        return mean, std

    @staticmethod
    def _opt(pack_dir, fn):
        p = os.path.join(pack_dir, fn)
        return dict(np.load(p)) if os.path.exists(p) else {}

    def denormalize(self, x):
        """Normalized model/repr units -> raw units (metres, sin/cos, labels).
        The single conversion point; every geometric loss goes through here."""
        return x * self.std.to(x.device, x.dtype) + self.mean.to(x.device, x.dtype)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        name, t0 = self.index[i]
        arr = self.seqs[name]
        T, W = len(arr), self.window
        if t0 < 0:                                       # train: random window start
            t0 = int(torch.randint(0, max(T - W, 0) + 1, ()))
        w = torch.from_numpy(arr[t0:t0 + W])
        qpos = canonicalize_window(w[:, :QPOS_COLS])
        x = (REP.encode(qpos, feet=w[:, FEET_COLS], fk=self.fk)
             - self.mean) / self.std
        wc = w[:, CONTACT_COLS].clone()
        ref = REP.object_ref_rot(qpos)
        mask = torch.ones(len(x), dtype=torch.bool)
        if len(x) < W:                                   # pad a short clip at the tail
            pad = W - len(x)
            x = torch.cat([x, torch.zeros(pad, x.shape[1])])
            wc = torch.cat([wc, torch.zeros(pad, 2)])
            mask = torch.cat([mask, torch.zeros(pad, dtype=torch.bool)])
        te = self._text_emb(name)
        if self.train and self.text_drop > 0 and torch.rand(()) < self.text_drop:
            te = torch.zeros_like(te)                    # unconditional branch for CFG
        obj = self.objects.get(name, "largebox")
        return {"motion": x, "mask": mask, "wrist_contact": wc,
                "bps": self._geo(obj, "bps", (1024 * 3,)),
                "obj_kpts": self._geo(obj, "kpts", (256, 3)),
                "obj_ref_rot": ref,
                "obj_ref_rot6d": REP._mat_to_6d(ref[None])[0],
                "text_emb": te, "name": name}

    def _geo(self, obj, kind, shape):
        k = f"{obj}:{kind}"
        if k in self.geo:
            return torch.from_numpy(self.geo[k].astype(np.float32))
        return torch.zeros(shape)

    def _text_emb(self, name):
        for k in (name, name.split("__")[0]):
            if k in self.text:
                return torch.from_numpy(self.text[k].astype(np.float32))
        return torch.zeros(512)


def make_loader(pack_dir, split="train", batch_size=128, window=120,
                train=True, num_workers=4):
    ds = HOIDataset(pack_dir, split, window=window, train=train)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, pin_memory=True,
                      drop_last=train)


if __name__ == "__main__":
    # Self-test: synthetic [T, 51] pack (valid quaternions!) through the full path.
    import tempfile
    from scipy.spatial.transform import Rotation
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(0)
        packs = {}
        for i, T in enumerate((50, 130, 300)):
            q = np.zeros((T, 51), np.float32)
            q[:, 0:3] = rng.normal(size=(T, 3)) * 0.1; q[:, 2] += 0.9
            q[:, 3:7] = Rotation.random(T, rng).as_quat()[:, [3, 0, 1, 2]]
            q[:, 7:38] = rng.normal(size=(T, 31)) * 0.3
            q[:, 38:41] = rng.normal(size=(T, 3)) * 0.2
            q[:, 41:45] = Rotation.random(T, rng).as_quat()[:, [3, 0, 1, 2]]
            q[:, 45:47] = (rng.random((T, 2)) < 0.5); q[:, 47:51] = 1.0
            packs[f"seq{i}"] = q
        np.savez(os.path.join(td, "train.npz"), **packs)
        np.savez(os.path.join(td, "geometry.npz"),
                 **{"largebox:bps": rng.standard_normal(3072).astype(np.float32),
                    "largebox:kpts": rng.standard_normal((256, 3)).astype(np.float32)})
        json.dump({"schema": "v1", "n_source": 3,
                   "seqs": {f"seq{i}": {"object": "largebox"} for i in range(3)}},
                  open(os.path.join(td, "meta.json"), "w"))
        dl = make_loader(td, batch_size=2, num_workers=0)
        b = next(iter(dl))
        for k, v in b.items():
            print(f"  {k:14s}", tuple(v.shape) if hasattr(v, "shape") else v)
        assert b["motion"].shape == (2, 120, REP.DIM) and b["mask"].dtype == torch.bool
        assert b["wrist_contact"].shape == (2, 120, 2)
        # Canonicalization: frame 0 root must sit at origin facing +x (raw units).
        m0 = dl.dataset.denormalize(b["motion"])[:, 0]
        assert m0[:, 9:11].abs().max() < 1e-4, "frame-0 root xy not at origin"
        ev = HOIDataset(td, "train", train=False)
        print(f"  eval windows: {len(ev)} (fixed starts)")
        print("SELFTEST OK")
