"""ParaHome carry-selection policy: keep only pick-and-place segments.

A ParaHome sequence is a median-151 s household recording; the carries we want
are ~5 s slices. This policy mines the shipped `text_annotation.json`
(frame-range -> action text) for carry-like verbs acting on ONE portable
object, and emits the task manifest solve_corpus consumes:

    data/manifests/parahome_carry.json : [{seq, obj, window: [a, b], text}]

Chair / laptop / pot are fine -- they are single free bodies. Two items in
one span are not ("Take out cutting board and knife"): the retarget scene
has exactly one manipulated object. Fixtures (cabinet, stove, ...) stay out.

Each hand is allowed one grip location in a published window. Proximity of
*either* hand is not enough: a chair move often keeps the right hand planted
while the left lets go and regrasps 40 cm away. Per-hand contact runs plus a
12 cm object-frame band split that; only the longest stable piece is kept.

    python -m retargeting.scripts.select_parahome
"""
import glob
import json
import os
import pickle
import re
from collections import defaultdict

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(_HOID, "data/raw/parahome")
OUT = os.path.join(_HOID, "data/manifests/parahome_carry.json")

CARRY_VERBS = ("take out", "put ", "bring", "move", "carry", "place")
FIXTURES = {"bookshelf", "diningtable", "refrigerator", "gasstove", "washingmachine",
            "microwave", "sink", "desk", "drawer", "cabinet", "wall", "floor",
            "chairdesk"}
PAD = 15          # frames of context each side; carve trims the excess anyway

# Surface contact (not AABB: a chair AABB still contains hovering hands).
CONTACT_REACH = 0.08   # metres, finger cluster to scan surface
MERGE_GAP = 5          # frames; seal 1-2 frame dropouts, not a real release
MIN_RUN = 8            # a re-touch this long is a second hold (~0.27 s)
FPS = 30.0
MIN_HOLD = 31          # contact run must be a real hold (~1 s of touch)
MIN_KEEP_S = 1.8       # published clip must be at least 1.8 s (54 frames)
GRIP_BAND = 0.12       # metres, object-frame contact point vs per-hand anchor
MESH_SAMPLES = 400
# ParaHome Xsens 73: 23 body + 25 left fingers + 25 right fingers.
_LEFT, _RIGHT = slice(23, 48), slice(48, 73)


def _runs_of(mask, merge_gap):
    runs, a = [], None
    for t, v in enumerate(mask):
        if v and a is None:
            a = t
        if (not v or t == len(mask) - 1) and a is not None:
            runs.append([a, t + 1 if v else t])
            a = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


def _mesh_verts(obj, cache):
    if obj in cache:
        return cache[obj]
    import trimesh
    path = os.path.join(BASE, "scan", obj, "simplified", "base.obj")
    V = np.asarray(trimesh.load(path, force="mesh", process=False).vertices, dtype=np.float64)
    if len(V) > MESH_SAMPLES:
        V = V[np.random.default_rng(0).choice(len(V), MESH_SAMPLES, replace=False)]
    cache[obj] = V
    return V


def _longest_true_span(ok):
    best, cur_a = None, None
    n = len(ok)
    for t, v in enumerate(ok):
        if v and cur_a is None:
            cur_a = t
        if (not v or t == n - 1) and cur_a is not None:
            b = t + 1 if v else t
            if best is None or b - cur_a > best[1] - best[0]:
                best = (cur_a, b)
            cur_a = None
    return best


def _hand_tracks(jp, mats, verts):
    """Per-hand surface distance [T,2] and closest object-local point [T,2,3].

    Either-hand proximity is not enough: moving a chair often keeps one hand
    on the back while the other lets go and regrasps ~40 cm away.
    """
    from scipy.spatial.transform import Rotation as R
    Rm = R.from_matrix(mats[:, :3, :3]).as_matrix()
    t = mats[:, :3, 3]
    T = len(jp)
    dist = np.empty((T, 2))
    local = np.empty((T, 2, 3))
    clusters = (jp[:, _LEFT], jp[:, _RIGHT])
    for i in range(T):
        Wv = verts @ Rm[i].T + t[i]
        for h, hands in enumerate(clusters):
            dd = np.linalg.norm(hands[i][:, None, :] - Wv[None, :, :], axis=-1)
            k, v = np.unravel_index(dd.argmin(), dd.shape)
            dist[i, h] = dd[k, v]
            local[i, h] = verts[v]
    return dist, local


def _contact_window(jp, mats, verts, a, b):
    """Keep the longest span in which each hand has at most one grip.

    A grip is a contact run (reach) whose object-frame contact point stays
    inside GRIP_BAND of that run's median. Approach / release around a single
    grip stay; a left-hand A then left-hand B is split and only the longer
    piece is published.
    """
    sl = slice(a, b + 1)
    dist, local = _hand_tracks(jp[sl], mats, verts)
    T = len(dist)
    hand_runs = [
        [r for r in _runs_of(dist[:, h] < CONTACT_REACH, MERGE_GAP)
         if r[1] - r[0] >= MIN_RUN]
        for h in range(2)
    ]
    either = dist.min(axis=1) < CONTACT_REACH
    if int(either.sum()) < MIN_HOLD:
        return None
    cuts = sorted({0, T} | {x for rs in hand_runs for r in rs for x in r})
    best = None
    for i, s in enumerate(cuts):
        for e in cuts[i + 1:]:
            if e - s < MIN_HOLD:
                continue
            if any(sum(not (r[1] <= s or r[0] >= e) for r in rs) > 1
                   for rs in hand_runs):
                continue
            if int(either[s:e].sum()) < MIN_HOLD:
                continue
            ok = np.ones(e - s, dtype=bool)
            for h in range(2):
                on = dist[s:e, h] < CONTACT_REACH
                if int(on.sum()) < MIN_RUN:
                    continue
                anchor = np.median(local[s:e][on, h], axis=0)
                ok &= ~on | (np.linalg.norm(local[s:e, h] - anchor, axis=-1)
                             <= GRIP_BAND)
            span = _longest_true_span(ok)
            if span is None or span[1] - span[0] < MIN_HOLD:
                continue
            lo, hi = s + span[0], s + span[1]
            if best is None or (hi - lo) > (best[1] - best[0]):
                best = (lo, hi)
    if best is None:
        return None
    return [a + best[0], a + best[1] - 1]


def select():
    entries = []
    dropped = {"and": 0, "ingredient": 0, "no_hold": 0, "regrasp_trim": 0, "too_short": 0}
    mesh_cache = {}
    by_seq = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(BASE, "seq/*/text_annotation.json"))):
        seq = os.path.basename(os.path.dirname(f))
        ann = json.load(open(f))
        objs = {o for o, present in json.load(
            open(os.path.join(BASE, f"seq/{seq}/object_in_scene.json"))).items()
            if present and o not in FIXTURES}
        for span, text in ann.items():
            low = text.lower()
            if not any(v in low for v in CARRY_VERBS):
                continue
            if re.search(r"\band\b", low):
                dropped["and"] += 1
                continue
            if "ingredient" in low:
                dropped["ingredient"] += 1
                continue
            hit = [o for o in objs if re.search(rf"\b{o}\b", low)]
            if len(hit) != 1:
                continue
            a, b = (int(x) for x in span.split())
            by_seq[seq].append((max(0, a - PAD), b + PAD, hit[0], text))

    for seq, cands in by_seq.items():
        jp = pickle.load(open(os.path.join(BASE, "seq", seq, "joint_positions.pkl"), "rb"))
        ot = pickle.load(open(os.path.join(BASE, "seq", seq, "object_transformations.pkl"), "rb"))
        tmax = min(jp.shape[0] - 1, max(ot))
        for a, b, obj, text in cands:
            b = min(b, tmax)
            key = f"{obj}_base"
            T = list(range(a, b + 1))
            try:
                mats = np.stack([np.asarray(ot[t][key], dtype=np.float64) for t in T])
            except KeyError:
                dropped["no_hold"] += 1
                continue
            win = _contact_window(jp, mats, _mesh_verts(obj, mesh_cache), a, b)
            if win is None:
                dropped["no_hold"] += 1
                continue
            if (win[1] - win[0] + 1) / FPS < MIN_KEEP_S:
                dropped["too_short"] += 1
                continue
            if win != [a, b]:
                dropped["regrasp_trim"] += 1
            entries.append({"seq": seq, "obj": obj, "window": win, "text": text})
    return entries, dropped


def main():
    entries, dropped = select()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(entries, open(OUT, "w"), indent=1, ensure_ascii=False)
    from collections import Counter
    c = Counter(e["obj"] for e in entries)
    print(f"[select_parahome] {len(entries)} segments from "
          f"{len({e['seq'] for e in entries})} sequences -> {OUT}")
    print("  by object:", dict(c.most_common(12)))
    print("  dropped:", dict(dropped))


if __name__ == "__main__":
    main()
