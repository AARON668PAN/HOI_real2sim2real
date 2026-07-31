"""Retarget the whole OMOMO corpus onto HU_D04, one object at a time.

holosoma's parallel driver takes a single `--task-config.object-name` per run and picks
up `*<object>*.pt` from `--data-dir`, so the corpus is walked object by object. Two
things this adds on top:

* **Resume.** The driver has no skip logic -- it reprocesses whatever it finds. Each
  object therefore gets a staging directory of symlinks holding only the sequences whose
  `<task>_original.npz` is not on disk yet, so an interrupted run picks up where it left
  off instead of starting over.
* **A smoke test per object.** Only largebox has ever been run against this robot. One
  sequence is retargeted on its own first; if it fails, the object is skipped and
  recorded rather than burning an hour of workers on it.

  python scripts/batch_retarget.py                     # every object with assets
  python scripts/batch_retarget.py --objects largebox
  python scripts/batch_retarget.py --smoke-only        # just prove each object runs
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
_DATA_ROOT = os.path.join(ROOT, "data/omomo_source")
# The fetch script flattens `processed/` away only once the whole download finishes, so
# resolve whichever directory currently holds the sequences.
DATA = (_DATA_ROOT if any(f.endswith(".pt") for f in os.listdir(_DATA_ROOT))
        else os.path.join(_DATA_ROOT, "processed"))
OUT = os.path.join(ROOT, "data/hu_d04_retargeted")
STAGE = os.path.join(ROOT, "data/.batch_stage")
LOGS = os.path.join(ROOT, "data/hu_d04_retargeted/logs")

ENV = {
    **os.environ,
    "PYTHONNOUSERSITE": "1",
    # Each worker is its own process; letting BLAS fan out too would oversubscribe.
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
ENV.pop("PYTHONPATH", None)


def sequences(obj):
    return sorted(f for f in os.listdir(DATA) if re.match(rf"sub\d+_{obj}_\d+\.pt$", f))


def done(obj, out_dir):
    if not os.path.isdir(out_dir):
        return set()
    return {f[: -len("_original.npz")] for f in os.listdir(out_dir)
            if f.endswith("_original.npz")}


def stage(obj, todo):
    d = os.path.join(STAGE, obj)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in todo:
        os.symlink(os.path.join(DATA, f), os.path.join(d, f))
    return d


def run(cmd, log_path):
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        return subprocess.run(cmd, cwd=PKG, env=ENV, stdout=log,
                              stderr=subprocess.STDOUT).returncode


# The pinned pipeline. One extra constraint, one-sided: on every frame the six foot
# contact frames may not go below z=0, and nothing else about them is constrained.
# Measured on sub3_largebox_003 (scripts/traj_metrics.py): deepest sole -4.12 -> -0.50 cm
# (= the solver's own tolerance), ankle jitter 51.8 -> 29.4 mrad, while stepping height
# (6.36 -> 6.18 cm) and stance slide (593 -> 624 cm) are essentially unchanged. The
# upstream two-sided pin -- which is what you get by passing `windows` -- fixes the same
# penetration but flattens stepping to 0.51 cm and doubles the sliding, so it is not used.
FOOT_FLOOR = ["--retargeter.foot-lock.enable", "--retargeter.foot-lock.z-floor", "0.0"]


def smoke(obj, seq, workers_log, pen_tol=None, foot_floor=True):
    out = os.path.join(STAGE, "smoke", obj)
    os.makedirs(out, exist_ok=True)
    code = run([sys.executable, "examples/robot_retarget.py",
                "--data-path", DATA, "--task-type", "object_interaction",
                "--task-name", seq[:-3], "--data-format", "smplh",
                "--robot", "hu_d04", "--task-config.object-name", obj,
                "--save-dir", out]
               + (FOOT_FLOOR if foot_floor else [])
               + (["--retargeter.penetration-tolerance", str(pen_tol)]
                  if pen_tol is not None else []), workers_log)
    return code == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap sequences per object (for a quick pass)")
    ap.add_argument("--augmentation", action="store_true",
                    help="generate the rot/trans variants; needs the originals on disk")
    ap.add_argument(
        "--pen-tol",
        type=float,
        default=None,
        help="override the non-penetration tolerance. The 1 mm default is right for "
             "carrying a box, but sitting motions start with the feet a few cm into the "
             "ground plane and the solver cannot lift them in one step while foot "
             "sticking pins their XY -- whitechair went from infeasible at frame 4 to a "
             "complete solve at 0.05. Do not apply it blanket: it also lets the robot "
             "sink that far into the object it is carrying -- and, because `ground` is in "
             "hu_d04's non-penetration list, that far into the floor as well (the foot "
             "mesh reaches -3.07 cm on largetable at 0.05, against -0.63 to -1.5 cm at "
             "the default).",
    )
    ap.add_argument("--no-foot-floor", dest="foot_floor", action="store_false",
                    help="drop the one-sided floor bound on the foot contact frames. "
                         "Only for reproducing the old output; the bound is what keeps "
                         "the soles from sinking 4-5 cm through the ground plane.")
    args = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    scenes = os.path.join(PKG, "models/hu_d04")
    have_scene = {re.match(r"hu_d04_31dof_w_(.+)\.xml$", f).group(1)
                  for f in os.listdir(scenes) if re.match(r"hu_d04_31dof_w_(.+)\.xml$", f)}

    objs = args.objects or sorted({m.group(1) for f in os.listdir(DATA)
                                   if (m := re.match(r"sub\d+_([a-z]+)_\d+\.pt$", f))})
    report = {}
    for obj in objs:
        log = os.path.join(LOGS, f"{obj}.log")
        seqs = sequences(obj)
        if obj not in have_scene:
            print(f"[{obj}] no hu_d04_31dof_w_{obj}.xml -- skipped", flush=True)
            report[obj] = {"status": "no_scene", "sequences": len(seqs)}
            continue
        if not seqs:
            report[obj] = {"status": "no_data", "sequences": 0}
            continue

        # Try a few sequences, not just the first. A single clip can diverge (the QP
        # cost climbs and the solve goes infeasible mid-sequence) without the object
        # being unusable, and discarding hundreds of sequences over one bad clip is a
        # far worse error than spending a couple of extra minutes here.
        t0 = time.time()
        tried = seqs[: min(3, len(seqs))]
        if not any(smoke(obj, s_, log, args.pen_tol, args.foot_floor) for s_ in tried):
            print(f"[{obj}] smoke failed on all of {[x[:-3] for x in tried]} "
                  f"-- skipped, see {log}", flush=True)
            report[obj] = {"status": "smoke_failed", "sequences": len(seqs),
                           "tried": [x[:-3] for x in tried]}
            continue
        print(f"[{obj}] smoke ok ({time.time()-t0:.0f}s), {len(seqs)} sequences", flush=True)
        if args.smoke_only:
            report[obj] = {"status": "smoke_ok", "sequences": len(seqs)}
            continue

        out_dir = os.path.join(OUT, obj)
        os.makedirs(out_dir, exist_ok=True)
        finished = done(obj, out_dir)
        if args.augmentation:
            # The augmentation run reads <task>_original.npz and writes the variants
            # beside it, so its input set is exactly what the first pass produced.
            todo = [f for f in seqs if f[:-3] in finished]
        else:
            todo = [f for f in seqs if f[:-3] not in finished]
        if args.limit:
            todo = todo[: args.limit]
        if not todo:
            report[obj] = {"status": "complete", "sequences": len(seqs), "done": len(seqs)}
            print(f"[{obj}] already complete", flush=True)
            continue

        print(f"[{obj}] retargeting {len(todo)} sequences with {args.max_workers} workers",
              flush=True)
        code = run([sys.executable, "examples/parallel_robot_retarget.py",
                    "--data-dir", stage(obj, todo), "--task-type", "object_interaction",
                    "--data-format", "smplh", "--robot", "hu_d04",
                    "--task-config.object-name", obj,
                    "--save-dir", out_dir,
                    "--max-workers", str(args.max_workers)]
                   + (FOOT_FLOOR if args.foot_floor else [])
                   + (["--augmentation"] if args.augmentation else [])
                   + (["--retargeter.penetration-tolerance", str(args.pen_tol)]
                      if args.pen_tol is not None else []), log)
        got = len([f for f in os.listdir(out_dir) if f.endswith(".npz")])
        report[obj] = {"status": "ok" if code == 0 else f"exit_{code}",
                       "sequences": len(seqs), "done": got,
                       "minutes": round((time.time() - t0) / 60, 1)}
        print(f"[{obj}] {got}/{len(seqs)} done in {report[obj]['minutes']} min "
              f"(exit {code})", flush=True)

        with open(os.path.join(OUT, "report.json"), "w") as f:
            json.dump(report, f, indent=2)

    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    total = sum(v.get("done", 0) for v in report.values())
    print(f"\n=== {total} trajectories across {len(report)} objects")
    for k, v in sorted(report.items()):
        print(f"   {k:14s} {v}")


if __name__ == "__main__":
    main()
