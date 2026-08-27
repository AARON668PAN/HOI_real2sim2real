"""Solve BONES hold windows: BVH -> J22 slice -> HU_D04 qpos npz.

Same solver assembly as retargeting.run, but only the manifest window is
retargeted -- pick_place_shelf takes are 40-50 s and the holds are a
fraction of that, so windowed solving is the difference between hours and
an afternoon. Skip-if-exists; shard with --shard i/n for parallel workers.

    python -m retargeting.scripts.solve_bones_windows [--shard 0/16]
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from retargeting.configs import MotionDataConfig, RobotConfig          # noqa: E402
from retargeting.loaders.bones import load as load_bvh                 # noqa: E402
from retargeting.run import retarget_joints                            # noqa: E402
from retargeting.pipeline import create_task_constants                 # noqa: E402

MANIFEST = os.path.join(_HOID, "data/manifests/bones_shelf_windows.json")
OUT = os.path.join(_HOID, "data/processed/v1/bones_windows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    i, n = (int(v) for v in args.shard.split("/"))
    os.makedirs(args.out_dir, exist_ok=True)
    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")

    rc = RobotConfig(robot_type="hu_d04")
    mc = MotionDataConfig(data_format="smplx", robot_type="hu_d04")
    tc = SimpleNamespace(object_name="largebox", object_dir=None,
                         object_sample_count=300,
                         ground_range=(-3.0, 3.0), ground_size=8)
    c = create_task_constants(rc, mc, tc, "object_interaction")

    entries = json.load(open(args.manifest))[i::n]
    if args.limit:
        entries = entries[: args.limit]
    cache = {}
    done = 0
    for e in entries:
        out = os.path.join(args.out_dir, e["name"] + ".npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        if e["seq"] not in cache:
            cache.clear()                          # one take in memory at a time
            cache[e["seq"]] = load_bvh(os.path.join(_HOID, e["seq"]))
        J, scale = cache[e["seq"]]
        a, b = e["window"]
        retarget_joints(J[a:b], scale, out, mc, c, tc)
        done += 1
        print(f"  -> {os.path.basename(out)}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[solve-windows] shard {args.shard}: {done} solved")


if __name__ == "__main__":
    main()
