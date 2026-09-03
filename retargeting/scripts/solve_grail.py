"""Solve GRAIL table-pickup clips: recon pkl -> J22 -> HU_D04 qpos npz.

Robot-only solve, the same assembly as retargeting.run (dummy far-away object,
no rest-height warp): the object slot is filled afterwards by the objectize
stage, exactly like BONES -- with the difference that GRAIL's hold window and
side are measured (manifest `window` / `side`), not assumed.

Skip-if-exists; shard with --shard i/n for parallel workers. `--pelvis-min`
applies the feasibility cut on the manifest's floor-aligned `pelvis_frac`.

    MUJOCO_GL=disable python -m retargeting.scripts.solve_grail [--limit N] [--shard 0/8]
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
from retargeting.loaders import grail                                  # noqa: E402
from retargeting.pipeline import create_task_constants                 # noqa: E402
from retargeting.run import retarget_joints                            # noqa: E402

MANIFEST = os.path.join(_HOID, "data/manifests/grail_table_onehand.json")
OUT = os.path.join(_HOID, "data/processed/v1/grail")
HAND_FRAME_Z = {"wrist": None, "palm": -0.115}   # robot hand_contact body z; palm = fakebox PALM_OFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n")
    ap.add_argument("--pelvis-min", type=float, default=None,
                    help="drop entries with pelvis_frac below this (manifest field)")
    ap.add_argument("--seq", nargs="*", default=None, help="solve only these seq ids")
    ap.add_argument("--hand", choices=sorted(HAND_FRAME_Z), default="wrist",
                    help="what is mapped onto what: wrist = human wrist joint -> robot hand base "
                         "(-5.8 cm, repo default); palm = human palm centre -> robot palm centre (-11.5 cm)")
    args = ap.parse_args()
    if args.hand != "wrist" and args.out == OUT:
        args.out = OUT + "_" + args.hand

    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")
    entries = json.load(open(args.manifest))
    if args.seq:
        want = set(args.seq)
        entries = [e for e in entries if e["seq"] in want]
    if args.pelvis_min is not None:
        entries = [e for e in entries if e.get("pelvis_frac", 0.0) >= args.pelvis_min]
    i, n = (int(x) for x in args.shard.split("/"))
    entries = entries[i::n]
    if args.limit:
        entries = entries[: args.limit]
    os.makedirs(args.out, exist_ok=True)

    rc = RobotConfig(robot_type="hu_d04")
    mc = MotionDataConfig(data_format="smplx", robot_type="hu_d04")
    tc = SimpleNamespace(object_name="largebox", object_dir=None, object_sample_count=300,
                         ground_range=(-3.0, 3.0), ground_size=8)
    c = create_task_constants(rc, mc, tc, "object_interaction")

    done = skipped = failed = 0
    for e in entries:
        out = os.path.join(args.out, e["seq"] + ".npz")
        if os.path.exists(out):
            skipped += 1
            continue
        t0 = time.time()
        try:
            d = grail.load(e["seq"], rc.ROBOT_HEIGHT, hand_point=args.hand)
            retarget_joints(d["human_joints"], d["scale"], out, mc, c, tc,
                            hand_frame_z=HAND_FRAME_Z[args.hand])
        except Exception as ex:                 # noqa: BLE001 -- one bad clip must not kill a shard
            failed += 1
            print(f"  FAIL {e['seq']}: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            continue
        done += 1
        print(f"  -> {out}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"[solve_grail] shard {args.shard}: {done} solved, {skipped} existing, {failed} failed -> {args.out}")


if __name__ == "__main__":
    main()
