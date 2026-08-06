"""Classify every corpus into the four stage-1 task types and write subset manifests.

The taxonomy is `docs/Motion Generation第一阶段计划.md` section 1, reduced to the two axes
that actually separate its four rows:

    t1  in-place,  one-handed  small-object pick and place
    t2  in-place,  bimanual    large-object lift
    t3  approach,  one-handed  small-object pick and place
    t4  approach,  bimanual    large-object lift

Both axes are measured, not assumed:

  in-place vs approach   pelvis horizontal travel. The plan's wording for in-place is
                         "双脚保持，root 只允许自然平衡摆动", so the threshold is on the root's
                         own displacement rather than on a locomotion label.
  one- vs two-handed     observed contact where it can be measured -- the fraction of the
                         window with BOTH wrists on the object -- and the object's largest
                         extent otherwise, against the plan's "物体不小于手掌尺度" /
                         "体积大小不允许单手抓起".

Segments, not sequences
-----------------------
The single most important thing this script does is cut to the manipulation window before
measuring. Whole GRAB sequences look like locomotion -- only 12.4% travel under 30 cm --
because the subject walks to the table first. Restricted to frames where the contact
annotation fires, 95.8% are under 30 cm. Classifying whole sequences would have put the
entire corpus in the wrong row.

Each corpus supplies its window differently, and the difference is not cosmetic:
  GRAB      per-frame per-vertex contact annotation -> exact grasp window
  ParaHome  human-written frame-range action segments -> the labels themselves
  OMOMO     no window at all -- the whole sequence IS one manipulation (measured: the
            lifted span is a median 57% of it, and widening to the whole sequence moves
            in-place share 25% -> 23%). The object still has to leave the ground to qualify.

Where this is approximate
-------------------------
Hand count still comes from object SIZE for GRAB and OMOMO, and that is safe only because
neither corpus is ever asked a close question: nothing in GRAB exceeds 24 cm and nothing in
OMOMO falls below 36 cm, with the threshold at 30. ParaHome does straddle it, and there the
proxy was wrong in both directions -- a 41 cm pan is held by its handle (both wrists on it
0-4% of frames) while a 24 cm pot is carried by both of its (79%) -- so ParaHome's hand count
is read off contact instead. Every record says which it used in `hands_inferred_from`.

    python scripts/build_task_subsets.py            # write all four manifests
    python scripts/build_task_subsets.py --dry-run  # counts only
"""

import argparse
import glob
import json
import os
import pickle
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw")
SUBSETS = os.path.join(ROOT, "data/subsets")
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
OBJ_Q = 7 + 31  # object free joint in a hu_d04 qpos row

TASKS = {
    "t1_inplace_onehand_pnp": "单手原地 pick and place",
    "t2_inplace_bimanual_lift": "双手原地抱起",
    "t3_walk_onehand_pnp": "走到小物体前，站稳后单手 p&p",
    "t4_walk_bimanual_lift": "走到大物体前，站稳后双手抱起",
}


def mesh_extent(path):
    """(largest extent m, aspect ratio) -- aspect is longest over shortest side."""
    import trimesh
    try:
        e = np.sort(trimesh.load(path, process=False, force="mesh").extents)[::-1]
        return float(e[0]), float(e[0] / max(e[2], 1e-6))
    except Exception:
        return None, None


# Shapes the robot should not be asked to carry, that the size cap does not already catch.
# An explicit list rather than a measured threshold because the obvious measure does not
# work: solidity (mesh volume / convex hull volume) would separate a box from a chair in
# principle, but trimesh's `.volume` is only meaningful on a watertight mesh and most of
# these are not -- plasticbox, a perfectly regular crate, scores 0.00 while its convex hull
# fills 87% of its bounding box, the highest of the set. A wrong metric applied uniformly is
# worse than a short list applied deliberately, and the whole object vocabulary is 50-odd
# names across three corpora.
#
#   largetable / smalltable  a top on legs -- nothing to wrap two arms around
#   monitor                  a 56 cm flat panel gripped at its edges. Measured worst of the
#                            set even after the lift: torso still 70.5 deg where boxes reach
#                            25-40, so it is not the lift that is failing, it is the shape.
#   drawer / microwave       fixtures. They register as "moving" when opened, which is an
#                            interaction with furniture rather than a pick and place.
IRREGULAR = {"largetable", "smalltable", "monitor", "drawer", "microwave"}

# Handled, but never carried. GRAB's doorknob is a loose prop on the table, so it travels a
# median 19.7 cm over its grasp window and no displacement threshold separates it -- only
# 1% of GRAB windows move the object under 3 cm at all. Identity is the only handle.
NOT_TRANSPORT = {"doorknob"}


def drop_object(name, size_m, aspect, args):
    """Why this object is out, or None to keep it.

    The size cap replaced a two-condition rule (>= 80 cm AND aspect >= 2.5) that was
    written to catch poles -- floorlamp 172 cm at 3.2:1, clothesstand 150 at 2.8, tripod
    130 at 4.2 -- and did, but let a chair straight through: ParaHome's `chair` is 88.5 cm
    at only 1.3:1, and 73 chair segments sat in t2/t4. Size alone catches both families and
    needs no second condition, because at this scale nothing we want is that big: the
    largest keeper is 56.9 cm (drawer) and the largest we actually carry is 55.5 cm
    (plasticbox), while the smallest thing the cap removes is 87.9 cm (woodchair).

    Deliberately NO aspect rule below the cap. Thinness only makes an object unwieldy once
    it is also long, and measured on GRAB an aspect test would gut the set it is supposed to
    protect: banana 4.5:1 at 20.5 cm, stapler 4.1 at 12.3, mouse 3.0 at 11.7, eyeglasses
    3.1 at 13.7 -- every one a tabletop object we want. GRAB's largest object of any shape
    is 23.6 cm.
    """
    if size_m is None:
        return "无网格"
    if name in NOT_TRANSPORT:
        return "非搬运交互"
    if size_m * 100 >= args.max_size_cm:
        return f"过大 {size_m * 100:.0f}cm"
    if not args.keep_irregular and name in IRREGULAR:
        return "不可抱持"
    return None


def travel(xy):
    """Max horizontal displacement from the window's own first frame."""
    return float(np.linalg.norm(xy - xy[0], axis=1).max()) if len(xy) else 0.0


# ------------------------------------------------------------------ GRAB

def scan_grab(args):
    G = os.path.join(RAW, "grab", "GRAB")
    if not os.path.isdir(G):
        return []
    sizes = {os.path.basename(p)[:-4]: mesh_extent(p)
             for p in glob.glob(f"{G}/tools/object_meshes/contact_meshes/*.ply")}
    dropped = set()
    out = []
    for f in sorted(glob.glob(f"{G}/grab/s*/*.npz")):
        d = np.load(f, allow_pickle=True)
        # Contact is [T, n_object_vertices] of body-part ids; 0 is "no contact", so any
        # non-zero vertex means the hand is on the object this frame.
        on = (d["contact"].item()["object"] > 0).any(axis=1)
        if on.sum() < args.min_frames_grab:
            continue
        a, b = np.where(on)[0][[0, -1]]
        t = np.asarray(d["body"].item()["params"]["transl"])[a:b + 1, :2]
        obj = str(d["obj_name"])
        size, aspect = sizes.get(obj, (None, None))
        why = drop_object(obj, size, aspect, args)
        if why:
            dropped.add(f"{obj}({why})")
            continue
        fps = float(d["framerate"])
        out.append({
            "id": f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[:-4]}",
            "window": [int(a), int(b)],
            "fps": fps,
            "dur_s": round((b - a + 1) / fps, 2),
            "obj": obj,
            "obj_cm": round(size * 100, 1),
            "obj_aspect": round(aspect, 2),
            "travel_cm": round(travel(t) * 100, 1),
            "intent": str(d["motion_intent"]),
            "hands_inferred_from": "size",
        })
    if dropped:
        print(f"    grab 排除物体: {', '.join(sorted(dropped))}")
    return out


# ------------------------------------------------------------------ OMOMO

def scan_omomo(args):
    sizes = {os.path.basename(os.path.dirname(p)): mesh_extent(p)
             for p in glob.glob(f"{PKG}/models/*/*.obj")}
    out, dropped = [], set()
    for f in sorted(glob.glob(os.path.join(ROOT, "data/hu_d04_retargeted/*/*_original.npz"))):
        obj = os.path.basename(os.path.dirname(f))
        size, aspect = sizes.get(obj, (None, None))
        why = drop_object(obj, size, aspect, args)
        if why:
            dropped.add(f"{obj}({why})")
            continue
        q = np.load(f)["qpos"]
        z = q[:, OBJ_Q + 2]
        rest = np.percentile(z, 5)
        # The object must actually leave the ground -- 5 cm is well clear of solver noise and
        # well below any real lift -- but that test only QUALIFIES the clip. The window is the
        # whole sequence.
        #
        # GRAB and ParaHome need a window and OMOMO does not, and the difference is
        # measurable rather than stylistic. A GRAB sequence is a walk across the room to a
        # table, so windowing flips it from 12.4% in-place to 95.8%. An OMOMO sequence is one
        # manipulation with barely any approach: the lifted span is a median 57% of the
        # sequence, yet widening to the whole thing moves pelvis travel only 74.7 -> 91.5 cm
        # and the in-place share 25% -> 23%, i.e. 3 clips in 161 change row.
        #
        # What the inferred window did cost was the classification of short lifts. Its floor
        # was 13 frames -- `sub1_plasticbox_066` is 152 frames on disk but the box clears its
        # rest height for only 15 of them -- and 27.2 cm of pelvis travel measured over half a
        # second read as "in-place" for a clip where the subject plainly walks over. Eight
        # clips sat under a second. Measuring the sequence removes the fragment without
        # touching a single motion file: a subset is a manifest, never a copy.
        lifted = z > rest + 0.05
        if lifted.sum() < args.min_frames_omomo:
            continue
        a, b = 0, len(q) - 1
        out.append({
            "id": os.path.basename(f)[:-len("_original.npz")],
            "window": [int(a), int(b)],
            "fps": 30.0,
            "dur_s": round((b - a + 1) / 30.0, 2),
            "lifted_frames": int(lifted.sum()),
            "obj": obj,
            "obj_cm": round(size * 100, 1),
            "obj_aspect": round(aspect, 2),
            "travel_cm": round(travel(q[a:b + 1, :2]) * 100, 1),
            "intent": "carry",
            "hands_inferred_from": "size",
        })
    if dropped:
        print(f"    omomo 排除物体: {', '.join(sorted(dropped))}")
    return out


# ------------------------------------------------------------------ ParaHome

PNP_TERMS = ("put ", "take out", "pick", "place", "move ", "bring", "grab")


def scan_parahome(args):
    base = os.path.join(RAW, "parahome")
    if not os.path.isdir(os.path.join(base, "seq")):
        return []
    sizes = {}
    for d in glob.glob(os.path.join(base, "scan", "*")):
        p = os.path.join(d, "simplified", "base.obj")
        if os.path.exists(p):
            sizes[os.path.basename(d)] = mesh_extent(p)
    out, dropped, n_multi = [], set(), [0]
    for sd in sorted(glob.glob(os.path.join(base, "seq", "s*"))):
        seq = os.path.basename(sd)
        try:
            jp = pickle.load(open(f"{sd}/joint_positions.pkl", "rb"))
            ann = json.load(open(f"{sd}/text_annotation.json"))
            ot = pickle.load(open(f"{sd}/object_transformations.pkl", "rb"))
        except Exception:
            continue
        for span, text in ann.items():
            if not any(t in text.lower() for t in PNP_TERMS):
                continue
            a, b = map(int, span.split())
            b = min(b, len(jp) - 1)
            if b - a < args.min_frames_parahome:
                continue
            # Which object is being manipulated: the one whose own translation moves most
            # over the segment. Reading it off the motion beats parsing the caption -- the
            # captions name things loosely ("STH", "ingredients") and sometimes name two.
            best, best_d, n_moving = None, 0.0, 0
            for key in ot[a]:
                if not key.endswith("_base"):
                    continue
                name = key[:-5]
                if name not in sizes:
                    continue
                p0, p1 = ot[a][key][:3, 3], ot[b][key][:3, 3]
                dd = float(np.linalg.norm(p1 - p0))
                if dd >= args.min_obj_move:
                    n_moving += 1
                if dd > best_d:
                    best, best_d = name, dd
            if best is None or best_d < args.min_obj_move:
                continue
            # One object at a time. A caption's frame range routinely spans two handovers --
            # 40% of ParaHome's 1363 selected segments had two or more objects displaced by
            # 3 cm or more -- and picking the one that moved furthest silently relabels those
            # as single-object pick and place. Nothing downstream is told about the second
            # object, so its trajectory is a hand reaching for something that is not there.
            if args.max_objects and n_moving > args.max_objects:
                n_multi[0] += 1
                continue
            why = drop_object(best, *sizes[best], args)
            if why:
                dropped.add(f"{best}({why})")
                continue
            # Hand count from OBSERVED contact, not from object size. The size proxy is
            # wrong here in both directions and systematically so, measured over all 748
            # segments as the fraction of window frames with both wrists on the object:
            #
            #   labelled bimanual, actually one-handed   pan 41 cm -> 0-4%    (164 seg)
            #                                           book 31 cm -> 19-30%  (64 seg)
            #   labelled one-handed, actually bimanual   pot 24 cm -> 79%      (46 seg)
            #   agreed                                   laptop 34 cm -> 89%, cuttingboard 89%
            #
            # A pan is held by its handle whatever its bounding box says, and a pot is
            # carried by both of its. The per-object medians sort as
            # 0,0,0,4,6,19,21,23,28,30,40 | 79,80,89,89 -- a clean gap, so the 50% threshold
            # is in empty space rather than cutting through the distribution.
            #
            # GRAB and OMOMO keep the size proxy: nothing in GRAB exceeds 24 cm and nothing
            # in OMOMO falls below 36 cm, so the proxy is never asked a close question there,
            # and verify_task_subsets measured 100% label agreement on t1. Only ParaHome sits
            # in the middle, and only ParaHome's joints are already loaded here.
            T = list(range(a, min(b, len(jp) - 1) + 1, max(1, (b - a) // 60)))
            oc = np.array([ot[t][f"{best}_base"][:3, 3] for t in T])
            thr = sizes[best][0] / 2 + args.reach_margin
            lw = np.linalg.norm(jp[T][:, 14] - oc, axis=1) < thr
            rw = np.linalg.norm(jp[T][:, 10] - oc, axis=1) < thr
            out.append({
                "id": f"{seq}",
                "window": [a, b],
                "fps": 30.0,
                "dur_s": round((b - a) / 30.0, 2),
                "obj": best,
                "obj_cm": round(sizes[best][0] * 100, 1),
                "obj_aspect": round(sizes[best][1], 2),
                "obj_moved_cm": round(best_d * 100, 1),
                "travel_cm": round(travel(jp[a:b, 0, :2]) * 100, 1),
                "both_hands_pct": round(float((lw & rw).mean()) * 100, 1),
                "text": text,
                "hands_inferred_from": "contact",
            })
    if dropped:
        print(f"    parahome 排除物体: {', '.join(sorted(dropped))}")
    if n_multi[0]:
        print(f"    parahome 排除多物体段: {n_multi[0]}")
    return out


# ------------------------------------------------------------------

def classify(rec, args):
    inplace = rec["travel_cm"] < args.inplace_cm
    # Observed contact wins wherever it was measured; see the note in scan_parahome.
    onehand = (rec["both_hands_pct"] < args.bimanual_pct if "both_hands_pct" in rec
               else rec["obj_cm"] < args.onehand_cm)
    return ("t1_inplace_onehand_pnp" if (inplace and onehand) else
            "t2_inplace_bimanual_lift" if (inplace and not onehand) else
            "t3_walk_onehand_pnp" if (not inplace and onehand) else
            "t4_walk_bimanual_lift")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inplace-cm", type=float, default=30.0,
                    help="pelvis travel below this counts as in-place. 30 cm is the knee "
                         "of the GRAB contact-window distribution (p90 = 21 cm) and leaves "
                         "natural sway comfortably inside.")
    ap.add_argument("--onehand-cm", type=float, default=30.0,
                    help="object max extent below this counts as one-handed. Nothing in "
                         "GRAB exceeds 24 cm and nothing in OMOMO falls below 36 cm, so "
                         "only ParaHome is actually sensitive to this value.")
    ap.add_argument("--min-frames-grab", type=int, default=10)
    ap.add_argument("--min-frames-omomo", type=int, default=10)
    ap.add_argument("--min-frames-parahome", type=int, default=15)
    ap.add_argument("--keep-irregular", action="store_true",
                    help="keep chairs/tables/monitor. Off by default: see IRREGULAR.")
    ap.add_argument("--max-size-cm", type=float, default=80.0,
                    help="物体最大尺寸上限。家具、固定装置和长杆都被这一条抓住；见 "
                         "drop_object() 为何不再需要长宽比作为第二条件。")
    ap.add_argument("--bimanual-pct", type=float, default=50.0,
                    help="两只手腕同时在物体上的帧占比超过这个数才算双手（只对有实测接触的语料"
                         "生效，见 scan_parahome）。50 落在实测分布的空档里。")
    ap.add_argument("--reach-margin", type=float, default=0.15,
                    help="m. 手腕到物体中心的距离阈值 = 物体半尺寸 + 这个余量。与 "
                         "verify_task_subsets.REACH_MARGIN 相同，两边说的是同一件事。")
    ap.add_argument("--max-objects", type=int, default=1,
                    help="一段里允许同时移动的物体数（ParaHome）。0 关闭该检查。")
    ap.add_argument("--min-obj-move", type=float, default=0.03,
                    help="m. A ParaHome segment whose object never moves this far is a "
                         "caption about something else (opening a door, stirring).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("scanning ...", flush=True)
    corpora = {}
    for name, fn in (("grab", scan_grab), ("omomo", scan_omomo), ("parahome", scan_parahome)):
        corpora[name] = fn(args)
        print(f"  {name:9s} {len(corpora[name]):5d} segments", flush=True)

    buckets = {t: {c: [] for c in corpora} for t in TASKS}
    for cname, recs in corpora.items():
        for r in recs:
            buckets[classify(r, args)][cname].append(r)

    print(f"\n{'task':28s}" + "".join(f"{c:>10s}" for c in corpora) + f"{'total':>8s}")
    print("-" * 68)
    for t in TASKS:
        row = buckets[t]
        tot = sum(len(v) for v in row.values())
        print(f"{t:28s}" + "".join(f"{len(row[c]):10d}" for c in corpora) + f"{tot:8d}")

    if args.dry_run:
        print("\n(dry run, nothing written)")
        return

    os.makedirs(SUBSETS, exist_ok=True)
    for t, zh in TASKS.items():
        d = os.path.join(SUBSETS, t)
        os.makedirs(d, exist_ok=True)
        src = {c: v for c, v in buckets[t].items() if v}
        doc = {
            "name": t,
            "created": date.today().isoformat(),
            "purpose": zh,
            "criteria": [
                f"pelvis travel {'<' if t.startswith(('t1', 't2')) else '>='} "
                f"{args.inplace_cm:.0f} cm over the manipulation window",
                f"hand count: ParaHome from observed contact (both wrists on the object "
                f"{'<' if 'onehand' in t else '>='} {args.bimanual_pct:.0f}% of frames); "
                f"GRAB/OMOMO from object max extent "
                f"{'<' if 'onehand' in t else '>='} {args.onehand_cm:.0f} cm",
                "window is per-corpus: GRAB contact annotation / ParaHome text segment / "
                "OMOMO whole sequence (it is one manipulation; the object still has to "
                "leave its resting height by 5 cm to qualify)",
            ],
            "generated_by": "scripts/build_task_subsets.py",
            # The filters travel with the data. A manifest that records only its two
            # classification axes reads as though nothing was thrown away, and 18% was.
            "filters": {
                "window": {"grab": "contact annotation, first..last frame in contact",
                           "parahome": f"text segment matching {list(PNP_TERMS)}",
                           "omomo": "whole sequence; qualifies if the object clears its "
                                     "own 5th-percentile rest height by 5 cm"},
                "min_frames": {"grab": args.min_frames_grab, "omomo": args.min_frames_omomo,
                               "parahome": args.min_frames_parahome},
                "object_max_extent_cm": args.max_size_cm,
                "objects_excluded_by_name": {"irregular": sorted(IRREGULAR),
                                             "not_transport": sorted(NOT_TRANSPORT)},
                "max_objects_moving_per_segment": args.max_objects,
                "min_object_displacement_m": args.min_obj_move,
            },
            "caveats": [
                "GRAB/OMOMO hand count is inferred from object size, not observed contact. "
                "Safe only because their size ranges do not overlap the threshold (GRAB "
                "<= 24 cm, OMOMO >= 36 cm); ParaHome, which does overlap, uses contact.",
                "GRAB keeps tool-use intents (use / drink / brush / chop / pour ...), not "
                "only lift and pass: every one of them still picks the object up. Filter on "
                "`intent` if a run wants transport only.",
            ],
            "sources": src,
        }
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        print(f"  -> {os.path.join(d, 'manifest.json')}  ({sum(len(v) for v in src.values())})")


if __name__ == "__main__":
    main()
