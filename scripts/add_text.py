"""Write a caption into every retargeted npz. Nothing did, so the corpus was unconditional.

`retarget_tasks.py` saves qpos/human_joints/fps/cost and never carried the text through, and
`coarsenet/dataset.py:162` probes for `text_emb` and silently zeroes what is missing -- so a
text-conditioned model trained on this would have degraded to unconditional without an error
anywhere. That is the failure mode this fixes.

The text was never missing, only unplumbed. Per corpus:

    ParaHome   748 segments   the manifest's own `text`, per segment, 100% coverage
    OMOMO      812            CHOIS's annotations under hoifhli_release/data/.chois_orig,
                              100% coverage of the segments we selected
    GRAB      1312            no sentence, but `intent` (29 kinds) and `obj`, which carries
                              more than OMOMO's template does

Two fields are written. `text_raw` is the source string verbatim. `text` is normalised, and
the normalisation is about the VERB LEXICON, not the grammar -- measured, unifying the
grammar while renaming verbs took cross-corpus verb agreement from 30.5% to 0.0%, because
the raw OMOMO sentences happen to contain "Lift", the one word they shared with GRAB.
Mapping equivalent actions onto one word instead takes ParaHome from 0.0% to 28.9%, and
drops the longest caption from 22 CLIP tokens to 12, which matters because the trainer
truncates at 20 and 18% of OMOMO captions were losing their tail.

Augmented variants inherit their source clip's caption unchanged: a lift or a spin is a
data-diversity device, not a different task.

    python scripts/add_text.py --dry-run
    python scripts/add_text.py --workers 64
"""

import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHOIS = os.path.join(ROOT, "hoifhli_release/data/.chois_orig/processed_data/"
                           "omomo_text_anno_json_data")

# GRAB intents that read oddly as a bare verb, or that duplicate another corpus's word.
GRAB_VERB = {"offhand": "pass", "switchon": "switch on", "takepicture": "take a picture with",
             "browse": "inspect", "see": "inspect", "toast": "raise", "set": "put down",
             "on": "switch on", "off": "switch off", "chop": "chop with", "stamp": "stamp with",
             "screw": "screw", "brush": "brush with", "clean": "clean with", "shake": "shake",
             "staple": "staple with", "squeeze": "squeeze", "fly": "fly", "call": "call with",
             "wear": "wear", "cook": "cook with", "peel": "peel", "eat": "eat", "drink": "drink from",
             "pour": "pour from", "use": "use", "play": "play with", "lift": "lift",
             "inspect": "inspect", "pass": "pass"}


def normalise(corpus, rec, raw):
    """One shared verb lexicon, so equivalent actions land on the same word."""
    obj = rec["obj"]
    if corpus == "omomo":
        s = (raw or "").lower()
        if "kick" in s:
            return f"kick and move the {obj}"
        if "pull" in s or "push" in s:
            return f"drag the {obj}"
        if "rotate" in s:
            return f"lift and turn the {obj}"
        return f"move the {obj}"          # Lift..move..put down IS transport
    if corpus == "grab":
        v = GRAB_VERB.get(rec["intent"].lower(), rec["intent"].lower())
        return f"{v} the {obj}"
    t = raw or ""
    m = re.match(r"(?i)\w+\s+\w+\s+from\s+(.+?)\s+to\s+(.+)$", t)
    if m:
        return f"move the {obj} from the {m.group(1).lower()} to the {m.group(2).lower()}"
    m = re.match(r"(?i)take\s+out\s+.+?\s+from\s+(.+)$", t)
    if m:
        return f"move the {obj} from the {m.group(1).lower()}"
    m = re.match(r"(?i)put\s+.+?\s+(?:on|in|into)\s+(.+)$", t)
    if m:
        return f"move the {obj} to the {m.group(1).lower()}"
    return f"move the {obj}"


def build_index():
    """stem -> (text, text_raw, corpus, obj). Stems match what `dest` in retarget_tasks makes."""
    otxt = {}
    for f in glob.glob(os.path.join(CHOIS, "*.json")):
        otxt[os.path.basename(f)[:-5]] = list(json.load(open(f)).values())[0]

    idx = {}
    for m in sorted(glob.glob(os.path.join(ROOT, "data/subsets/*/manifest.json"))):
        for corpus, rows in json.load(open(m))["sources"].items():
            for r in rows:
                stem = r["id"].replace("/", "__")
                if corpus == "parahome":
                    stem += "_%d_%d" % tuple(r["window"])
                raw = (r.get("text") if corpus == "parahome"
                       else otxt.get(r["id"]) if corpus == "omomo" else None)
                idx[stem] = (normalise(corpus, r, raw), raw, corpus, r["obj"])
    return idx


SUFFIX = re.compile(r"(_base|_h\d0_s[+\-0-9]+|_s[+-]\d+)(IK)?$")


def stem_of(name):
    """Strip whatever suffix the generation pass appended, leaving the manifest stem."""
    s = name[:-4] if name.endswith(".npz") else name
    m = SUFFIX.search(s)
    return s[:m.start()] if m else s


def one(args):
    path, text, raw = args
    try:
        d = dict(np.load(path, allow_pickle=True))
        if d.get("text") is not None and str(d.get("text")) == text:
            return "skip"
        d["text"] = np.array(text)
        d["text_raw"] = np.array(raw if raw is not None else "")
        tmp = path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, path)
        return "ok"
    except Exception as e:
        return f"fail {os.path.basename(path)}: {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/hu_d04_tasks"))
    ap.add_argument("--pattern", default="t*/*.npz")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    idx = build_index()
    print(f"manifest 索引 {len(idx)} 段")

    jobs, miss = [], []
    for p in sorted(glob.glob(os.path.join(args.dir, args.pattern))):
        st = stem_of(os.path.basename(p))
        e = idx.get(st)
        if e is None:
            miss.append(st)
            continue
        jobs.append((p, e[0], e[1]))

    import collections
    print(f"待写 {len(jobs)} 个文件, 匹配不上的 {len(miss)}")
    if miss:
        for s, n in collections.Counter(miss).most_common(5):
            print(f"    未匹配 {s}  x{n}")
    if args.dry_run:
        seen = {}
        for p, t, r in jobs:
            seen.setdefault(t, 0)
            seen[t] += 1
        print(f"\n去重后 {len(seen)} 种句子。样例:")
        for t, n in sorted(seen.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  {n:6d}x  {t}")
        return

    out = collections.Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            out[r.split()[0]] += 1
            if r.startswith("fail"):
                print("  " + r, flush=True)
            elif i % 5000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"== 写入 {out['ok']}, 跳过 {out['skip']}, 失败 {out['fail']}")


if __name__ == "__main__":
    main()
