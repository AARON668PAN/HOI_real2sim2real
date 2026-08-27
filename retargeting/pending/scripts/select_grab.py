"""GRAB carry-selection policy: keep carry-like intents, then cut repeated grasps.

GRAB encodes the action in the filename (airplane_pass_1, mug_lift). Carry-like
= the object travels held: pass / lift / offhand.

Thresholds are NOT ParaHome's. ParaHome uses finger-to-scan distance (8 cm /
12 cm band) because household meshes are large and have no contact labels.
GRAB ships a per-vertex contact map (publisher threshold 0.02 mm) and the
objects are 4-20 cm. A 12 cm band would span a whole apple and miss a
regrasp. Lift takes are also a different protocol: one file is often 5-10
pick-up / put-down cycles, not one hold.

Measured on the 755 carry files (30 fps, step 4):
  pass     414 files -> 1 contact run each (already a single hold)
  lift     274 files -> 267 have 2+ runs; splitting yields ~1543 holds
                       of median 1.6 s; published clips must be >= 1.8 s.
                       Within one run, grip-centroid
                       drift p90 is 6 cm -- the run IS the stable grip.
  offhand   67 files -> usually one right-hand hold; left-hand extra taps
                       are split off so a clip cannot contain two left grabs.

    data/manifests/grab_carry.json : [{seq, obj, window: [a, b]}]
    window is 30 fps (every 4th native frame), inclusive.

    python -m retargeting.scripts.select_grab
"""
import glob
import json
import os
from collections import Counter

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAB = os.path.join(_HOID, "data/raw/grab/GRAB/grab")
OUT = os.path.join(_HOID, "data/manifests/grab_carry.json")

CARRY_INTENTS = {"pass", "lift", "offhand"}
STEP = 4          # 120 fps -> 30, same as loaders/grab.py
FPS = 30.0
MERGE_GAP = 5     # frames at 30 fps (~0.17 s)
MIN_RUN = 8
MIN_HOLD = 31     # bounce shorter than ~1 s of contact is not a hold
MIN_KEEP_S = 1.8  # published clip must be at least 1.8 s (54 frames)
# SMPL-X joint ids stored on GRAB object-contact vertices (0-based).
# 55 is one past right_thumb3 and shows up on right-hand lifts.
_LEFT = frozenset(range(25, 40)) | {20}
_RIGHT = frozenset(range(40, 56)) | {21}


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


def _hand_on(cmap):
    """cmap [T, V] publisher object-contact part ids -> [T, 2] left/right on."""
    on = np.zeros((len(cmap), 2), dtype=bool)
    on[:, 0] = np.isin(cmap, tuple(_LEFT)).any(axis=1)
    on[:, 1] = np.isin(cmap, tuple(_RIGHT)).any(axis=1)
    return on


def _pieces(on):
    """Split a clip at every same-hand regrasp and every full put-down."""
    T = len(on)
    cuts = {0, T}
    for h in range(2):
        rs = [r for r in _runs_of(on[:, h], MERGE_GAP) if r[1] - r[0] >= MIN_RUN]
        for i in range(len(rs) - 1):
            cuts.add(rs[i][1])
            cuts.add(rs[i + 1][0])
    for r in _runs_of(on.any(axis=1), MERGE_GAP):
        cuts.add(r[0])
        cuts.add(r[1])
    cuts = sorted(cuts)
    out = []
    either = on.any(axis=1)
    for s, e in zip(cuts, cuts[1:]):
        if int(either[s:e].sum()) < MIN_HOLD:
            continue
        out.append([s, e - 1])
    return out


def select():
    entries = []
    dropped = {"no_hold": 0, "split_files": 0, "too_short": 0}
    for f in sorted(glob.glob(os.path.join(GRAB, "s*", "*.npz"))):
        name = os.path.basename(f)[:-4]
        parts = name.split("_")
        obj, intent = parts[0], parts[1]
        if intent not in CARRY_INTENTS:
            continue
        sbj = os.path.basename(os.path.dirname(f))
        raw = np.load(f, allow_pickle=True)
        cmap = np.asarray(raw["contact"].item()["object"])[::STEP]
        wins = _pieces(_hand_on(cmap))
        seq = f"{sbj}/{name}"
        kept = []
        n_short = 0
        for a, b in wins:
            if (b - a + 1) / FPS < MIN_KEEP_S:
                n_short += 1
                continue
            kept.append({"seq": seq, "obj": obj, "window": [int(a), int(b)]})
        dropped["too_short"] += n_short
        if not kept:
            if not n_short:
                dropped["no_hold"] += 1
            continue
        if len(kept) > 1:
            dropped["split_files"] += 1
        entries.extend(kept)
    return entries, dropped


def main():
    entries, dropped = select()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(entries, open(OUT, "w"), indent=1)
    by_obj = Counter(e["obj"] for e in entries)
    by_intent = Counter(e["seq"].split("/")[-1].split("_")[1] for e in entries)
    n_seq = len({e["seq"] for e in entries})
    print(f"[select_grab] {len(entries)} windows from {n_seq} files -> {OUT}")
    print("  by intent:", dict(by_intent))
    print("  top objects:", dict(by_obj.most_common(10)))
    print("  dropped:", dict(dropped))


if __name__ == "__main__":
    main()
