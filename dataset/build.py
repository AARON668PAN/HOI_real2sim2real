"""Offline pack builder: carved carry npz -> one immutable training pack.

    python -m dataset.build --src ../data/hu_d04_carry/largebox \
        --object largebox --out data/processed/carry_largebox

Input is what retargeting.utils.carve publishes -- {qpos [T,45], contact [T,2],
feet [T,4]} per clip. This file computes NO labels and cuts NOTHING: carving and
annotation live in the retargeting stage, where the solve information is. An npz
without the label fields is rejected loudly; there is no fallback labeller.

Pack layout (all keys documented in meta.json):
    train.npz / test.npz   {seq_name: [T, 51] float32}   qpos 45 | wrist contact 2 | feet 4
    geometry.npz           {"<obj>:bps": [3072], "<obj>:kpts": [256, 3]}
    meta.json              schema, sources, per-seq stats, split, bps params

Principles:
  * the pack is immutable -- to change it, re-run the build;
  * splits are made per CLIP STEM (name before "__"), so carve segments and
    retarget variants of the same take can never straddle train/test.

Numerical provenance (verbatim port, do not re-derive):
  * object_geometry <- coarsenet/preprocess_omomo.py:99 (BPS basis seed=0, r=1.0)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

_HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HOID)

from HOI.utils import paths  # noqa: E402

QPOS_DIM = 45
RETARGET_MODELS = os.path.join(_HOID, "retargeting", "models")
# Fallback for meshes that were never copied into HOID (legacy largebox-only packs).
OBJECT_MODELS = os.environ.get(
    "R2SR_OBJECT_MODELS",
    os.path.join(os.path.dirname(_HOID),
                 "holosoma/src/holosoma_retargeting/holosoma_retargeting/models"))


def _mesh_path(obj):
    for root in (RETARGET_MODELS, OBJECT_MODELS):
        p = os.path.join(root, obj, f"{obj}.obj")
        if os.path.isfile(p):
            return p
    raise SystemExit(f"no mesh for object {obj!r} under {RETARGET_MODELS} or {OBJECT_MODELS}")


def object_geometry(verts, n_basis=1024, n_kpts=256, radius=1.0, seed=0):
    """Fixed-length shape descriptor in the object's own centred frame.

    Verbatim from coarsenet/preprocess_omomo.py:99 -- same basis (seed 0, radius 1.0),
    same "deltas" feature, so descriptors stay comparable with every legacy dataset.
    Returns (bps [n_basis*3], kpts [n_kpts, 3]).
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


def build(srcs, out, object_name=None, pattern="*.npz",
          test_frac=0.2, seed=0, min_frames=30):
    files = sorted(f for s in srcs for f in glob.glob(os.path.join(s, pattern)))
    if not files:
        raise SystemExit(f"no input npz under {srcs} -- wrong path, fail here")
    os.makedirs(out, exist_ok=True)

    import trimesh
    seqs, meta_seqs, skipped, geo = {}, {}, [], {}
    for f in files:
        name = os.path.basename(f)[:-4]
        obj = object_name or os.path.basename(os.path.dirname(f))
        if name in seqs:
            raise SystemExit(f"duplicate seq name {name!r} from {f}")
        z = np.load(f, allow_pickle=True)
        missing = [k for k in ("qpos", "contact", "feet") if k not in z.files]
        if missing:
            raise SystemExit(
                f"{f}: missing {missing}. Packs build from carved npz "
                f"(retargeting.utils.carve output); raw solves are not accepted.")
        q = np.asarray(z["qpos"], np.float32)
        if q.ndim != 2 or q.shape[1] != QPOS_DIM or len(q) < min_frames:
            skipped.append((name, f"shape {q.shape}")); continue
        contact = np.asarray(z["contact"], np.float32)
        feet = np.asarray(z["feet"], np.float32)
        seqs[name] = np.concatenate([q, contact, feet], axis=1)        # [T, 51]
        meta_seqs[name] = {"frames": int(len(q)), "object": obj,
                           "contact_frac": round(float(contact.mean()), 3),
                           "stance_frac": round(float(feet.mean()), 3)}
        if obj not in geo:
            mesh = trimesh.load(_mesh_path(obj), force="mesh")
            bps, kpts = object_geometry(torch.as_tensor(mesh.vertices, dtype=torch.float32))
            geo[f"{obj}:bps"] = bps.astype(np.float32)
            geo[f"{obj}:kpts"] = kpts.astype(np.float32)

    # Split per clip stem so carve segments / variants of one take never straddle
    # train/test.
    stems = sorted({n.split("__")[0] for n in seqs})
    rng = np.random.default_rng(seed)
    rng.shuffle(stems)
    n_test = max(1, int(round(len(stems) * test_frac))) if len(stems) > 1 else 0
    test_stems = set(stems[:n_test])
    split = {"train": [n for n in sorted(seqs) if n.split("__")[0] not in test_stems],
             "test": [n for n in sorted(seqs) if n.split("__")[0] in test_stems]}
    for part in ("train", "test"):
        np.savez(os.path.join(out, f"{part}.npz"),
                 **{n: seqs[n] for n in split[part]})
    np.savez(os.path.join(out, "geometry.npz"), **geo)

    objs = sorted({v["object"] for v in meta_seqs.values()})
    meta = {
        "schema": "v2",
        "seq_layout": "qpos45 | wrist_contact2 | feet_contact4  (=51 columns)",
        "normalization": "per-dim, computed and cached by the loader (stats_v2.npz)",
        "labels": "carried in from retargeting.utils.carve; this builder computes none",
        "bps": {"n_basis": 1024, "n_kpts": 256, "radius": 1.0, "seed": 0,
                "objects": {o: _mesh_path(o) for o in objs}},
        "sources": srcs, "n_source": len(files), "skipped": skipped,
        "split_rule": f"per clip stem, test_frac={test_frac}, seed={seed}",
        "test_stems": sorted(test_stems),
        "seqs": meta_seqs,
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    print(f"[build] {len(split['train'])} train / {len(split['test'])} test seqs "
          f"({len(stems)} stems, {len(objs)} objects, test stems: {sorted(test_stems)}), "
          f"{len(skipped)} skipped -> {out}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--object", default=None,
                    help="force every clip to this object; default: parent folder name")
    ap.add_argument("--pattern", default="*.npz")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build(args.src, args.out, args.object, args.pattern, args.test_frac, args.seed)


if __name__ == "__main__":
    main()
