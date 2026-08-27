"""Objectize policy for BONES one-hand clips: solved qpos -> carve-schema clips.

The whole clip is one hold (accepted 2026-08-27: BONES carry takes are pure
holds, so the box is welded to the palm throughout -- no segmentation, no
carve cut needed). Scope is one-hand only; two-hand stays out.

  group     hold_object_walk by default. pick_place_shelf is EXCLUDED until
            the temporal-label segmenter exists (its clips interleave empty-
            hand transitions that must be cut before mounting).
  side      right, flipped to left on mirrored clips -- BONES base takes are
            right-handed and mirrors are exact reflections. Assumption, not
            annotation; spot-check renders when in doubt.
  variant   deterministic per clip stem (crc32, the boxify_v10 convention)
            over utils.fakebox.VARIANTS.
  output    data/processed/carry/bones/<variant>/<name>__c0.npz with the same
            fields carve publishes ({qpos, contact, feet, fps}), so
            dataset.build consumes it unchanged. contact: holding hand 1.0
            for the whole clip. feet: carve's own labeller rule (sole < 1 cm
            AND slow < 0.10 m/s) via utils.carve.robot_pass.

    python -m retargeting.scripts.objectize_bones [--group hold_object_walk]
                                                  [--limit N]
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from HOI.utils import paths                                   # noqa: E402
from retargeting.utils.carve import FOOT_FRAMES, robot_pass   # noqa: E402
from retargeting.utils.fakebox import (VARIANTS, ensure_fakebox_assets,  # noqa: E402
                                       mount_box)

MANIFEST = os.path.join(_HOID, "data/manifests/bones_onehand.json")
V1 = os.path.join(_HOID, "data/processed/v1/bones")
OUT = os.path.join(_HOID, "data/processed/carry/bones")


def main():
    import mujoco
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="hold_object_walk")
    ap.add_argument("--manifest", default=MANIFEST,
                    help="also accepts a windows manifest (entries carry "
                         "their own side; group filter only applies when "
                         "entries have a group field)")
    ap.add_argument("--v1", default=V1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    for v in VARIANTS:
        ensure_fakebox_assets(v)

    model = mujoco.MjModel.from_xml_path(paths.MJCF)
    data = mujoco.MjData(model)
    fids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                              f"{s}_foot_contact_{p}") for s, p in FOOT_FRAMES]
    wids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                              f"{s}_wrist_roll_link") for s in ("left", "right")]

    entries = [e for e in json.load(open(args.manifest))
               if e.get("group", args.group) == args.group]
    if args.limit:
        entries = entries[: args.limit]
    names = list(VARIANTS)
    done = missing = 0
    for e in entries:
        # run.py names solves after the BVH file; a few takes have a bvh
        # basename that differs from move_name, so fall back to it.
        cands = [e["name"], os.path.basename(e["seq"])[:-4]]
        src = next((os.path.join(args.v1, c + ".npz") for c in cands
                    if os.path.isfile(os.path.join(args.v1, c + ".npz"))), None)
        if src is None:
            missing += 1
            continue
        z = np.load(src, allow_pickle=True)
        qpos = np.asarray(z["qpos"], np.float64)
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        side = e.get("side") or ("left" if e["mirror"] else "right")
        variant = names[zlib.crc32(e["name"].encode()) % len(names)]
        q = mount_box(qpos, side=side, dims=VARIANTS[variant])

        fz, fxy, _, _ = robot_pass(q, model, data, fids, wids)
        v = np.linalg.norm(np.diff(fxy, axis=0), axis=-1) * fps
        v = np.concatenate([v, v[-1:]])
        feet = ((fz < 0.01) & (v < 0.10)).astype(np.float32)
        contact = np.zeros((len(q), 2), np.float32)
        contact[:, 1 if side == "right" else 0] = 1.0

        d = os.path.join(OUT, variant)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, f"{e['name']}__c0.npz"),
                 qpos=q.astype(np.float32), contact=contact, feet=feet, fps=fps)
        done += 1
    print(f"[objectize] {done} clips -> {OUT}  "
          f"({missing} manifest entries without a v1 solve)")


if __name__ == "__main__":
    main()
