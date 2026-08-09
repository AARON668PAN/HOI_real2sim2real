"""Cut the generated corpus down to what is worth training on, and say what was dropped.

The filter is balance, and it applies to the AUGMENTED families only. The un-augmented
`_base` solves are the source-quality baseline: whatever balance problems they carry are
inherited from the human motion, not introduced here, and measured against upstream's own
OMOMO solves they are no worse. Augmentation is ours, so it is ours to filter.

Which file represents a motion: for OMOMO the post-IK version, whose hand-to-object surface
is 0.07 cm against 0.5 for its parent; for GRAB and ParaHome the solve itself, because
post-IK cannot run there -- `render_targets.build_targets` reads the human's wrists out of
`data/omomo_source/*.pt` and those corpora have no equivalent file.

Clips with no double-support frame at all are KEPT by default. The criterion cannot evaluate
them -- GRAB has a lot of seated and single-foot motion -- and "unmeasurable" is not
"falling over". `--drop-unscored` treats them as failures instead.

    python scripts/build_keep_list.py --scores .remote-logs/balance_all.json \
        --worst-cm -15 --out-pct 35 --out data/keep_v1.json
"""

import argparse
import collections
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_omomo(base):
    return re.match(r"^sub\d+_[a-z]+_\d+", base) is not None


def family(base):
    """Which family a filename belongs to, and whether it is augmented."""
    if base.endswith("_base.npz"):
        return "未增广基准 GRAB/ParaHome", False
    m = re.search(r"_h(\d0)_s[+\-0-9]+IK\.npz$", base)
    if m:
        return f"OMOMO 抬{m.group(1)} +postIK", True
    if re.search(r"_s[+-]\d+\.npz$", base) and "_h" not in base.split("_s")[-1]:
        # GRAB/ParaHome rotation. `_h` guard is on the tail only: GRAB stems themselves
        # contain _h (s5__hand_pass_1), so testing the whole name would drop them.
        if not re.search(r"_h\d0_s", base):
            return "GRAB/ParaHome 旋转", True
    return None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="json from measure_balance.py --dump")
    ap.add_argument("--worst-cm", type=float, default=-15.0)
    ap.add_argument("--out-pct", type=float, default=35.0)
    ap.add_argument("--drop-unscored", action="store_true")
    # GRAB and ParaHome get their own, harsher pair. They are tabletop manipulation
    # retargeted onto a humanoid that has to stand for it, and they come out visibly worse
    # than OMOMO on every balance measure -- so the corpus, not the augmentation, is what
    # decides the threshold here.
    ap.add_argument("--gp-worst-cm", type=float, default=None)
    ap.add_argument("--gp-out-pct", type=float, default=None)
    ap.add_argument("--gp-drop-unscored", action="store_true")
    ap.add_argument("--all-files", default=None,
                    help="text file listing every candidate npz, one per line. Needed because "
                         "the score dump omits clips that had no scorable frame.")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/keep_v1.json"))
    args = ap.parse_args()

    scored = {os.path.basename(r["path"]): r for r in json.load(open(args.scores))}

    if args.all_files:
        names = [os.path.basename(l.strip()) for l in open(args.all_files) if l.strip()]
        paths = {os.path.basename(l.strip()): l.strip()
                 for l in open(args.all_files) if l.strip()}
    else:
        names = list(scored)
        paths = {n: scored[n]["path"] for n in names}

    stat = collections.defaultdict(lambda: dict(total=0, keep=0, fail=0, unscored=0))
    keep, drop = [], []
    for n in names:
        fam, aug = family(n)
        if fam is None:
            continue
        s = stat[fam]
        s["total"] += 1
        r = scored.get(n)
        unscored = r is None or r.get("worst") is None
        gp = not is_omomo(n) and args.gp_worst_cm is not None
        A = args.gp_worst_cm if gp else args.worst_cm
        B = args.gp_out_pct if gp else args.out_pct
        du = args.gp_drop_unscored if gp else args.drop_unscored
        if not aug and not gp:
            ok, why = True, "未增广，不筛"
        elif unscored:
            ok = not du
            why = "无双支撑帧，判据不适用"
        else:
            ok = r["worst"] >= A and r["out_pct"] <= B
            why = (f"最差 {r['worst']:.1f}cm, 出界 {r['out_pct']:.0f}%")
        if unscored:
            s["unscored"] += 1
        (keep if ok else drop).append(paths[n])
        s["keep" if ok else "fail"] += 1

    hdr = f"{'族':30s}{'总数':>8s}{'保留':>8s}{'剔除':>8s}{'无法评分':>10s}{'保留率':>8s}"
    print(hdr)
    print("-" * len(hdr))
    T = dict(total=0, keep=0, fail=0, unscored=0)
    for fam in sorted(stat):
        s = stat[fam]
        for k in T:
            T[k] += s[k]
        print(f"{fam:30s}{s['total']:8d}{s['keep']:8d}{s['fail']:8d}{s['unscored']:10d}"
              f"{100*s['keep']/max(s['total'],1):7.0f}%")
    print("-" * len(hdr))
    print(f"{'合计':30s}{T['total']:8d}{T['keep']:8d}{T['fail']:8d}{T['unscored']:10d}"
          f"{100*T['keep']/max(T['total'],1):7.0f}%")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"criterion": {"omomo": {"worst_cm": args.worst_cm,
                                           "out_pct": args.out_pct,
                                           "unscored_kept": not args.drop_unscored},
                                 "grab_parahome": {"worst_cm": args.gp_worst_cm,
                                                   "out_pct": args.gp_out_pct,
                                                   "unscored_kept": not args.gp_drop_unscored,
                                                   "applies_to_unaugmented_too": True}},
                   "counts": {k: dict(v) for k, v in stat.items()},
                   "keep": sorted(keep), "drop": sorted(drop)}, f, indent=1)
    print(f"\n-> {args.out}   保留 {len(keep)} 条，剔除 {len(drop)} 条")


if __name__ == "__main__":
    main()
