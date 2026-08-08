"""Run postprocess_ik over every retargeted output that has an OMOMO source.

OMOMO only, and not by choice: `render_targets.build_targets` reads the human's wrists out
of `data/omomo_source/<seq>.pt`, and GRAB and ParaHome have no equivalent decoded file. They
therefore keep the retargeting's own hand placement -- measured at 1.61 and 1.40 cm to the
object surface against 0.07 for the corrected OMOMO clips, which is the largest quality gap
left in the corpus.

Outputs land beside their input with `IK` appended, and existing ones are skipped, so this
is safe to re-run after an interruption.

    python scripts/batch_ik.py --workers 180
"""

import argparse
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# subN_obj_NNN plus whatever suffix the generation pass appended.
OMOMO = re.compile(r"^(sub\d+_[a-z]+_\d+)(_[A-Za-z0-9+\-_]*)?\.npz$")


def jobs_for(root, pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(root, pattern))):
        base = os.path.basename(p)
        if base.endswith("IK.npz"):
            continue
        m = OMOMO.match(base)
        if not m:
            continue
        seq = m.group(1)
        if not os.path.exists(os.path.join(root, "..", "..", "omomo_source", seq + ".pt")) \
           and not os.path.exists(os.path.join(ROOT, "data/omomo_source", seq + ".pt")):
            continue
        dest = p[:-4] + "IK.npz"
        if os.path.exists(dest):
            continue
        out.append((seq, p, dest))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--pattern", default="t*/*.npz")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    jobs = jobs_for(args.dir, args.pattern)
    print(f"{len(jobs)} 条待做 post-IK", flush=True)
    if not jobs:
        return

    def run(j):
        seq, src, dest = j
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts/postprocess_ik.py"),
             "--npz", src, "--object", seq.split("_")[1], "--seq", seq,
             "--out", dest, "--quiet"],
            capture_output=True, text=True, cwd=ROOT)
        return os.path.basename(dest), r.returncode, (r.stderr or "")[-140:]

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (name, rc, err) in enumerate(ex.map(run, jobs), 1):
            ok += rc == 0
            if rc != 0:
                print(f"  FAIL {name}: {err}", flush=True)
            elif i % 200 == 0:
                print(f"  {i}/{len(jobs)}  ok={ok}", flush=True)
    print(f"== post-IK {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
