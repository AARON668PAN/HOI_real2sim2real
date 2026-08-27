"""Carve policy per dataset: the parameter choices live HERE, the mechanism in
retargeting/utils/carve.py. Runs the carve over a dataset's solved objects and
aggregates yields.

Reads `data/processed/v1/<corpus>/` (clip_id.npz from solve_corpus) and writes
carry clips to `data/processed/carry/<corpus>/<object>/`.

    python -m retargeting.scripts.carve_corpus --dataset omomo [--objects ...]
    python -m retargeting.scripts.carve_corpus --dataset omomo --summarize

Params are policy, measured per dataset:
  omomo     reach 0.12 / band 0.08: calibrated on largebox (interior grip dev
            p50 3.3 cm, run edges p50 11.6 cm; GT drift 22.9 -> 6.2 cm).
  parahome, grab: SHELVED (2026-08-27) -- see data/pending/README.md. Their
            calibrated params live in SHELVED below; the calibration notes
            (hold-dist, band derivation) are in git history of this file.
  tilt=35: any run where the object pitches/rolls more than 35 deg off its
  run-middle attitude is dropped whole (omomo: 33% of runs). Yaw is free.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from retargeting.scripts.solve_corpus import CORPUS_MANIFEST  # noqa: E402
from retargeting.utils.assets import MODELS, asset_name, clip_id, ensure_object  # noqa: E402
from retargeting.utils.carve import carve_object  # noqa: E402

SOLVE_ROOT = os.path.join(_HOID, "data/processed/v1")
CARRY_ROOT = os.path.join(_HOID, "data/processed/carry")

POLICY = {
    "omomo": dict(reach=0.12, band=0.08, tilt=35, merge_gap=3, min_run=30,
                  min_frames=30),
}

# Shelved 2026-08-27, artifacts in data/pending/ (see its README): hand
# placement inaccurate, clips too short, motion too fast. Params preserved so
# resuming is a dict move, not a re-calibration.
SHELVED = {
    "parahome": dict(reach=0.15, band=0.06, tilt=35, merge_gap=3, min_run=30,
                     min_frames=30),
    "grab": dict(reach=0.17, band=0.03, tilt=35, merge_gap=3, min_run=30,
                 min_frames=30),
}


def summarize(out_dir):
    tot_in = tot_kept = 0
    for rp in sorted(glob.glob(os.path.join(out_dir, "*", "carve_report.json"))):
        r = json.load(open(rp))
        obj = os.path.basename(os.path.dirname(rp))
        n_in = len(r["clips"]); kept = r["kept"]
        tot_in += n_in; tot_kept += kept
        print(f"  {obj:14s} {n_in:4d} solves -> {kept:4d} clips "
              f"({100 * kept / max(n_in, 1):.0f}% yield)")
    print(f"  {'TOTAL':14s} {tot_in:4d} solves -> {tot_kept:4d} clips")


def _files_by_object(corpus, src):
    entries = json.load(open(CORPUS_MANIFEST[corpus]))
    by_obj = defaultdict(list)
    missing = 0
    for e in entries:
        p = os.path.join(src, clip_id(corpus, e) + ".npz")
        if os.path.isfile(p):
            by_obj[e["obj"]].append(p)
        else:
            missing += 1
    return by_obj, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="omomo",
                    choices=sorted(POLICY) + ["grab", "parahome"])
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    src = args.src or os.path.join(SOLVE_ROOT, args.dataset)
    out = args.out or os.path.join(CARRY_ROOT, args.dataset)
    if args.summarize:
        summarize(out); return
    if args.dataset in SHELVED:
        raise SystemExit(f"{args.dataset}: shelved 2026-08-27 (hand placement / "
                         f"clip length / speed) -- artifacts in data/pending/, "
                         f"params kept in SHELVED; move both back to resume")
    if args.dataset not in POLICY:
        raise SystemExit(f"{args.dataset}: no carve policy yet -- see this file's "
                         f"docstring for what has to exist first")
    policy = POLICY[args.dataset]
    by_obj, missing = _files_by_object(args.dataset, src)
    if missing:
        print(f"[carve] {missing} manifest entries have no solve npz under {src}")
    if not by_obj:
        raise SystemExit(f"no solved npz under {src}")
    objs = args.objects or sorted(by_obj)
    for obj in objs:
        files = by_obj.get(obj, [])
        if not files:
            print(f"[carve] {obj}: 0 solves, skip")
            continue
        name = asset_name(args.dataset, obj)
        ensure_object(args.dataset, obj)
        mesh = os.path.join(MODELS, name, f"{name}.obj")
        carve_object(name, src, out, MODELS, files=files, mesh=mesh, **policy)
    summarize(out)


if __name__ == "__main__":
    main()
