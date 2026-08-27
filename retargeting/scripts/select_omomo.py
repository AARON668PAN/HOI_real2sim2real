"""OMOMO selection policy: everything. Kept as a script so all three datasets
enter solve_corpus through the same manifest door.

OMOMO is carry by construction (large-object pick/move/place), so the policy is
the identity over the source .pt files; the real curation happens in carve.

    data/manifests/omomo_carry.json : [{seq: "sub10_largebox_000", obj}]

    python -m retargeting.scripts.select_omomo
"""
import glob
import json
import os
import re

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(_HOID, "data/raw/omomo")
OUT = os.path.join(_HOID, "data/manifests/omomo_carry.json")


def main():
    entries = []
    for f in sorted(glob.glob(os.path.join(SRC, "*.pt"))):
        name = os.path.basename(f)[:-3]
        m = re.match(r"sub\d+_([a-z]+)_\d+$", name)
        if not m:
            continue
        entries.append({"seq": name, "obj": m.group(1)})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(entries, open(OUT, "w"), indent=1)
    from collections import Counter
    print(f"[select_omomo] {len(entries)} clips -> {OUT}")
    print("  by object:", dict(Counter(e['obj'] for e in entries).most_common(15)))


if __name__ == "__main__":
    main()
