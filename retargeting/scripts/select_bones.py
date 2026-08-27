"""BONES one-hand selection policy: manifest rows -> data/manifests/bones_onehand.json.

BONES ships a per-clip `hands` label and group taxonomy in
object_clips_manifest.csv; selection is a straight filter, no motion analysis:

    hands == one_hand
    group in {hold_object_walk, pick_place_shelf, other_object}

Mirrors are kept (they have their own BVH files) and flagged. BONES has no
object poses -- the object slot is filled later by the objectize stage
(draft_scripts/bones_pilots/ until that formalises), so this manifest feeds
the robot-only solve (retargeting.run --bvh) first.

    python -m retargeting.scripts.select_bones
"""
import csv
import json
import os
from collections import Counter

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BONES = os.path.join(_HOID, "data/raw/bones")
OUT = os.path.join(_HOID, "data/manifests/bones_onehand.json")

GROUPS = ("hold_object_walk", "pick_place_shelf", "other_object")


def select():
    meta = {r["move_name"]: r for r in csv.DictReader(
        open(os.path.join(BONES, "metadata/seed_metadata_v004.csv")))}
    entries = []
    missing_bvh = 0
    for r in csv.DictReader(open(os.path.join(BONES, "object_clips_manifest.csv"))):
        if r["hands"] != "one_hand" or r["group"] not in GROUPS:
            continue
        m = meta.get(r["move_name"])
        if m is None or not m.get("move_soma_uniform_path"):
            missing_bvh += 1
            continue
        bvh = os.path.join(BONES, m["move_soma_uniform_path"])
        if not os.path.isfile(bvh):
            missing_bvh += 1
            continue
        entries.append({
            "seq": os.path.relpath(bvh, _HOID),
            "name": r["move_name"],
            "group": r["group"],
            "props": r["props"],
            "frames": int(r["frames"]),
            "mirror": r["is_mirror"] == "True",
            "desc": r["desc"],
        })
    return entries, missing_bvh


def main():
    entries, missing = select()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(entries, open(OUT, "w"), indent=1)
    by = Counter(e["group"] for e in entries)
    mir = sum(e["mirror"] for e in entries)
    print(f"[select_bones] {len(entries)} one-hand clips -> {OUT}")
    for g, n in by.most_common():
        print(f"  {g:20s} {n}")
    print(f"  mirrors kept: {mir}   rows without a BVH: {missing}")


if __name__ == "__main__":
    main()
