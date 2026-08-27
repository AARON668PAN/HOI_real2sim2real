"""Segment pick_place_shelf takes into hold windows via the temporal labels.

BONES has no object poses, so "when is the hand holding" cannot be measured
like omomo's wrist-object distance; the sentence-level temporal labels carry
it instead (98% clip coverage, timestamped events like "picks up an object
from the high shelf" / "stands idle").

Rules, calibrated on the 10,956 one-hand shelf events:

  hold event      description mentions "object" with a manipulation verb
                  (pick/take/grab/lift/hold/place/put/slide/move/carry/
                  lower/set/shift/sort/transfer/bring); reach/extend-only
                  events are approach, not hold.
  bridge          consecutive hold events merge across carrier motions
                  (turn/bend/step/walk/shift) up to BRIDGE_S, so
                  pick -> turn -> place is ONE window; idle or hand-lowering
                  events break the chain.
  side            taken from the sentence when it names a hand, else right
                  (mirrors flip to left, same assumption as objectize).

Windows shorter than MIN_S are dropped. Frames are 30 fps on the loader
timeline (labels are in seconds; the BVH resamples to 30).

    python -m retargeting.scripts.select_shelf_windows
"""
import json
import os
import re
import sys
from collections import Counter

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

BONES = os.path.join(_HOID, "data/raw/bones")
MANIFEST = os.path.join(_HOID, "data/manifests/bones_onehand.json")
OUT = os.path.join(_HOID, "data/manifests/bones_shelf_windows.json")

FPS = 30.0
MIN_S = 1.0
BRIDGE_S = 4.0
EDGE_S = 0.2      # label timestamps overshoot the hold by a beat at both ends

HOLD = re.compile(r"\b(pick|take|tak|grab|lift|hold|place|put|slide|slid|move|"
                  r"carr|lower|set|shift|sort|transfer|bring)")
APPROACH = re.compile(r"\b(reach|extend)")
BREAKER = re.compile(r"\b(idle|lowers (his|her|their) (hand|arm)|drops (his|her|their) (hand|arm))")
CARRIER = re.compile(r"\b(turn|bend|step|walk|shift|straighten|lean|rotate)")
SIDE = re.compile(r"\b(left|right) hand")


def classify(text):
    t = text.lower()
    if BREAKER.search(t):
        return "break"
    if "object" in t and HOLD.search(t) and not (
            APPROACH.search(t) and not HOLD.search(t.replace("reaches", ""))):
        return "hold"
    if CARRIER.search(t):
        return "carrier"
    return "break"


def windows_for(events):
    """[(a_s, b_s, side_or_None)] merged hold spans."""
    out = []
    cur = None
    for e in sorted(events, key=lambda e: e["start_time"]):
        kind = classify(e["description"])
        m = SIDE.search(e["description"].lower())
        side = m.group(1) if m else None
        if kind == "hold":
            if cur and e["start_time"] - cur[1] <= BRIDGE_S and cur[3]:
                cur = [cur[0], e["end_time"], cur[2] or side, True]
            elif cur and e["start_time"] - cur[1] <= 0.3:
                cur = [cur[0], e["end_time"], cur[2] or side, True]
            else:
                if cur:
                    out.append(cur)
                cur = [e["start_time"], e["end_time"], side, True]
        elif kind == "carrier":
            pass                                   # bridgeable gap, keep cur open
        else:                                      # break
            if cur:
                cur[3] = False                     # no bridging across a break
    if cur:
        out.append(cur)
    return [(a, b, s) for a, b, s, _ in out if b - a >= MIN_S]


def main():
    labels = {}
    for line in open(os.path.join(
            BONES, "metadata/seed_metadata_v002_temporal_labels.jsonl")):
        d = json.loads(line)
        labels[d["filename"]] = d["events"]

    man = [e for e in json.load(open(MANIFEST))
           if e["group"] == "pick_place_shelf"]
    entries, unlabeled = [], 0
    lens = []
    for e in man:
        evs = labels.get(e["name"])
        if not evs:
            unlabeled += 1
            continue
        T30 = e["frames"] // 4                     # manifest frames are 120 fps
        for k, (a_s, b_s, side) in enumerate(windows_for(evs)):
            a = max(0, int(round((a_s + EDGE_S) * FPS)))
            b = min(T30, int(round((b_s - EDGE_S) * FPS)))
            if b - a < int(MIN_S * FPS):
                continue
            entries.append({
                "seq": e["seq"], "name": f"{e['name']}__w{k}",
                "take": e["name"], "window": [a, b],
                "side": side or ("left" if e["mirror"] else "right"),
                "side_from_label": side is not None,
                "mirror": e["mirror"], "props": e["props"],
            })
            lens.append((b - a) / FPS)
    json.dump(entries, open(OUT, "w"), indent=1)
    c = Counter(x["side"] for x in entries)
    import numpy as np
    print(f"[shelf-windows] {len(man)} takes ({unlabeled} unlabeled skipped) -> "
          f"{len(entries)} hold windows -> {OUT}")
    print(f"  window length: median {np.median(lens):.1f}s  p90 {np.percentile(lens, 90):.1f}s")
    print(f"  side: {dict(c)}  (from label: {sum(x['side_from_label'] for x in entries)})")


if __name__ == "__main__":
    main()
