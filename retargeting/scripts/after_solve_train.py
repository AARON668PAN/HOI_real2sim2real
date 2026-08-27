"""After solve_corpus exits: carve OMOMO, build a mixed pack, start waypoint training.

    MUJOCO_GL=disable python -m retargeting.scripts.after_solve_train --wait-pid PID

GRAB / ParaHome are solved but not packed: they have no carve policy yet.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

SOLVE_OMOMO = os.path.join(_HOID, "data/processed/v1/omomo")
CARRY_OMOMO = os.path.join(_HOID, "data/processed/carry/omomo")
PACK = os.path.join(_HOID, "data/trainsets/omomo_carry")
CKPT = os.path.join(_HOID, "HOI/ckpts/waypoint_omomo_carry")
MANIFEST_N = 4421
MIN_SOLVES = int(0.8 * MANIFEST_N)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _run(argv, env=None):
    print(f"[after_solve] $ {' '.join(argv)}", flush=True)
    subprocess.check_call(argv, cwd=_HOID, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    py = sys.executable
    env = {**os.environ, "MUJOCO_GL": "disable"}

    if args.wait_pid:
        print(f"[after_solve] waiting for pid {args.wait_pid}", flush=True)
        while _alive(args.wait_pid):
            time.sleep(30)
        print(f"[after_solve] pid {args.wait_pid} exited", flush=True)

    n = len(glob.glob(os.path.join(SOLVE_OMOMO, "*.npz")))
    print(f"[after_solve] omomo solves: {n}/{MANIFEST_N}", flush=True)
    if n < MIN_SOLVES:
        raise SystemExit(f"not enough OMOMO solves ({n} < {MIN_SOLVES}); skip train")

    _run([py, "-m", "retargeting.scripts.carve_corpus", "--dataset", "omomo",
          "--src", SOLVE_OMOMO, "--out", CARRY_OMOMO], env)
    n_carry = len(glob.glob(os.path.join(CARRY_OMOMO, "*", "*.npz")))
    print(f"[after_solve] carved clips: {n_carry}", flush=True)
    if n_carry < 1:
        raise SystemExit("carve produced no clips")

    _run([py, "-m", "dataset.build",
          "--src", CARRY_OMOMO, "--pattern", "*/*.npz", "--out", PACK], env)
    if not os.path.isfile(os.path.join(PACK, "train.npz")):
        raise SystemExit(f"build did not write {PACK}/train.npz")

    _run([py, "-m", "HOI.train",
          "--pack", PACK, "--recipe", "waypoint",
          "--steps", str(args.steps), "--batch", str(args.batch),
          "--eval-every", "500", "--save-every", "5000",
          "--out", CKPT], env)


if __name__ == "__main__":
    main()
