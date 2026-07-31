"""Apply the arm-only post-IK across a whole directory of retargeted clips, in parallel.

`postprocess_ik.py` handles one clip and prints a report; this walks a tree, derives the
`--seq` / `--object` arguments from each filename, and runs them concurrently. The 8 cm
threshold inside postprocess_ik means clips whose hands already reach are copied through
untouched, so it is safe to point this at everything rather than curating a list.

    python scripts/batch_postprocess_ik.py --root data/hu_d04_retargeted \
        --objects floorlamp clothesstand tripod --workers 20

Writes in place by default (each file is replaced only after its corrected version is
produced), or to a parallel tree with --out-root.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sub10_largebox_000_original.npz / ..._rot_0.npz / ..._trans_2.npz
NAME_RE = re.compile(r"^(sub\d+)_([a-z]+)_(\d+)_(original|rot_[01]|trans_[012])\.npz$")


def one(task):
    src, obj, seq, out_path = task
    tmp = None
    try:
        if out_path is None:  # in place: write to a temp file, then swap
            fd, tmp = tempfile.mkstemp(suffix=".npz", dir=os.path.dirname(src))
            os.close(fd)
            target = tmp
        else:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            target = out_path

        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts/postprocess_ik.py"),
             "--npz", src, "--object", obj, "--seq", seq, "--out", target, "--quiet"],
            cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"},
        )
        if r.returncode != 0:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
            return src, False, (r.stderr or r.stdout or "").strip()[-300:]
        if tmp:
            shutil.move(tmp, src)
        return src, True, ""
    except Exception as e:  # noqa: BLE001 -- one bad clip must not kill the sweep
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
        return src, False, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--objects", nargs="*", default=None,
                    help="limit to these objects; default: every subdirectory")
    ap.add_argument("--out-root", default=None,
                    help="write to a parallel tree instead of replacing in place")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    tasks = []
    for sub in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, sub)
        if not os.path.isdir(d) or sub == "logs":
            continue
        if args.objects and sub not in args.objects:
            continue
        for f in sorted(os.listdir(d)):
            m = NAME_RE.match(f)
            if not m:
                continue
            subject, obj, seq_id, variant = m.groups()
            seq = f"{subject}_{obj}_{seq_id}"          # the source .pt name
            src = os.path.join(d, f)
            out = None if args.out_root is None else os.path.join(args.out_root, sub, f)
            tasks.append((src, obj, seq, out))

    if not tasks:
        print("nothing to do")
        return
    print(f"{len(tasks)} clips, {args.workers} workers", flush=True)

    t0 = time.time()
    ok = fail = 0
    fails = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            src, good, err = fut.result()
            if good:
                ok += 1
            else:
                fail += 1
                fails.append((os.path.basename(src), err))
            if i % 100 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)}  ok {ok}  fail {fail}  "
                      f"{el/60:.1f} min  eta {(len(tasks)-i)*el/i/60:.1f} min", flush=True)

    print(f"\ndone: {ok} ok, {fail} failed, {(time.time()-t0)/60:.1f} min")
    for name, err in fails[:10]:
        print(f"  FAIL {name}: {err}")


if __name__ == "__main__":
    main()
