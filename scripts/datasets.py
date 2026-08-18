"""Registry, inventory and subset manifests for the HOI motion-capture corpora.

Three layers, and the boundary between them is the whole point:

    data/raw/<dataset>/       exactly what the publisher shipped. Never edited, never
                              filtered, never renamed. Re-downloadable from SOURCE.json.
    data/records/v1/<ds>/     MotionRecordV1 -- every corpus rewritten into the one schema
                              in docs/Motion Generation第一阶段计划.md section 2.1.
    data/subsets/<name>/      a named selection. Holds a MANIFEST, not motion data.

`data/raw/omomo` is a symlink to the existing `data/omomo_source`. It is not moved:
`coarsenet/paths.py`, `scripts/fetch_omomo.py` and `scripts/batch_retarget.py` all resolve
that path, and relocating it to satisfy a naming scheme would break the retargeting
pipeline for no gain.

Why subsets are manifests and not copies
----------------------------------------
The plan document requires every training sample to be "可追溯、可排除、可重建". A subset
that copies clips satisfies none of those: two subsets sharing 80% of their clips cost
twice the disk, a clip fixed upstream stays stale in every copy that already took it, and
six months later nothing records WHY those clips and not others.

A manifest is a list of sequence ids plus the criteria that produced it. It is a few KB,
it diffs in review, it survives the raw data being re-downloaded, and re-running its
criteria against a grown corpus tells you exactly what is new. Materialising one into
actual files is a build step (`subset --materialise`), not the source of truth.

    python scripts/datasets.py status
    python scripts/datasets.py subset --new pick_and_place_static
    python scripts/datasets.py subset --show pick_and_place_static
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
RECORDS = os.path.join(DATA, "records", "v1")
SUBSETS = os.path.join(DATA, "subsets")


# Access is recorded per dataset because it is the thing that actually gates the work.
# Two of these cannot be fetched by a script at all: GRAB requires accepting a
# non-commercial licence under a named identity, and HIMO requires a Google Form naming an
# affiliation. Neither is a technical obstacle that a retry or a mirror would solve, so
# they are marked `manual` and the fetcher refuses rather than pretending.
REGISTRY = {
    "omomo": {
        "title": "OMOMO / FullBodyManipulation",
        "path": "omomo",
        "access": "auto",
        "fetch": "python scripts/fetch_omomo.py",
        "home": "https://github.com/lijiaman/omomo_release",
        "licence": "non-commercial research (see upstream)",
        "format": "InterMimic .pt; human joints in cols 162:318, object pose 318:325",
        "content": "~4400 seqs, 15 objects, full-body + object; the corpus already retargeted",
        "seq_glob": "*.pt",
        "relevance": "already in use -- every hu_d04 trajectory comes from here",
    },
    "parahome": {
        "title": "ParaHome",
        "path": "parahome",
        "access": "auto",
        "fetch": "python scripts/datasets.py fetch --dataset parahome",
        "home": "https://jlogkim.github.io/parahome/",
        "code": "https://github.com/snuvclab/ParaHome",
        "licence": "check repo; released via public Google Drive links",
        "format": "per-seq dirs of .pkl/.json; SMPL-X body+hands, object 6D, text",
        "content": "207 seqs, 38 subjects, 22 objects, 486 min; articulated home objects",
        "seq_glob": "seq/s*",
        # This is the one that speaks directly to the problem the lift augmentation exists
        # to work around: every largebox clip we have is an 18 cm floor pickup, so a
        # raised grasp has to be synthesised. ParaHome captures table-height manipulation
        # as recorded fact.
        "relevance": "tabletop + varied heights -- real high grasps instead of synthesised",
        "gdrive": {
            "seq": "10MYSSM2H7f6g2n9nnXta48qmAhZ7r4yd",
            "smplx_seq": "1Zzj-umCtpcU4QmI4vSjlPShOSHL5sZMX",
            "metadata": "1jPRCsotiep0nElHgyLQNjlkHsWgHbjhi",
            "joint_info": "15fGnZn8o4I2bzQtQF-9MliwxKc2IUdzI",
            "scan": "1-OuWvVFOFCEhut7J2t1kNbr5jv78QNFP",
        },
    },
    "humoto": {
        "title": "HUMOTO",
        "path": "humoto",
        "access": "partial",
        "fetch": "python scripts/datasets.py fetch --dataset humoto   # 10% public subset only",
        "home": "https://jiaxin-lu.github.io/humoto/",
        "code": "https://github.com/adobe-research/humoto",
        "licence": "Adobe Research; research vs commercial access differ",
        "format": "4D HOI, Mixamo-compatible rig + artist-made object meshes",
        "content": "735 seqs, 7875 s @30fps, 63 objects, 72 articulated parts",
        # Their own headline claim is that professional artists cleaned every sequence to
        # minimise foot sliding and object penetration -- the two defects this project
        # spent most of its retargeting effort measuring and constraining.
        "relevance": "artist-cleaned: minimal foot slide / penetration at the source",
        "manual_note": "full 735 seqs: email Adobe Research (see project page). "
                       "Public 10% subset clones from GitHub.",
    },
    "grab": {
        "title": "GRAB",
        "path": "grab",
        "access": "manual",
        "fetch": None,
        "home": "https://grab.is.tue.mpg.de",
        "code": "https://github.com/otaheri/GRAB",
        "licence": "MPI non-commercial scientific research -- accepted in person 2026-08-05",
        "format": ".npz per seq; SMPL-X params (NOT joints), object 6D, per-vertex contact",
        "content": "10 subjects, 51 objects, 1335 seqs @120fps, median 8.5 s",
        "seq_glob": "GRAB/grab/s*/*.npz",
        # Two properties no other corpus here has. The table is the interesting one: every
        # sequence starts and ends with the object supported on a table whose height varies
        # between sequences, so grasp height comes as recorded fact. That is exactly what
        # scripts/augment_grasp_height.py has to synthesise for OMOMO's largebox, where all
        # 329 clips are an 18 cm floor pickup.
        "relevance": "table-height grasps as recorded data; per-vertex contact by body part",
        # A standing obligation, not a one-time click -- worth carrying in the registry so
        # it survives the person who accepted it.
        "obligation": "if a subject withdraws consent, this data must be deleted or its "
                      "use changed. Recorded in raw/grab/SOURCE.json.",
        "manual_note": "Downloads: grab__s1..s10 (parameters), tools__subject_meshes__"
                       "{male,female}, tools__object_meshes__contact_meshes (behind the "
                       "ContactDB licence gate). NOT needed: raw VICON mocap, GrabNet. "
                       "Decoding the SMPL-X params into joints additionally needs the "
                       "SMPL-X model files from smpl-x.is.tue.mpg.de -- a separate "
                       "registration this project did not previously require.",
    },
    "humanml3d": {
        "title": "HumanML3D (AMASS motion + text)",
        "path": "humanml3d",
        "access": "manual",
        "fetch": None,
        "home": "https://github.com/EricGuo5513/HumanML3D",
        "code": "https://amass.is.tue.mpg.de",
        "licence": "AMASS: per-subset academic licences; HumanML3D annotations: MIT",
        "format": "index/ = the annotation repo (cloned); amass_smplx/ = AMASS SMPL-X "
                  "*_stageii.npz, unpacked per subset",
        "content": "14616 motions once assembled; 17 AMASS subsets + humanact12 (in index/)",
        "seq_glob": "amass_smplx/*/*/*_stageii.npz",
        # The corpus exists because the other four cannot teach walking: manipulation
        # capture starts next to the object. Measured 2026-08-12 over the retargeted
        # training set: 237 of 25485 windows (0.9%) are empty-handed walking with any
        # gait, median net displacement 0.29 m. The navigation model gilded (0.30 vs
        # ground truth 0.11) for exactly this reason.
        "relevance": "navigation training data -- the walking the HOI corpora do not have",
        "manual_note": "amass.is.tue.mpg.de: register, then per subset download the "
                       "SMPL-X N Body Data (NOT SMPL+H -- upstream reads *_stageii.npz). "
                       "Drop tar.bz2 into raw/humanml3d/amass_smplx/. Walking-heavy, in "
                       "priority order: CMU, KIT, BMLrub, HDM05, EyesJapanDataset, "
                       "TotalCapture, ACCAD, SFU, Transitions. Full list in SOURCE.json.",
    },
    "himo": {
        "title": "HIMO",
        "path": "himo",
        "access": "manual",
        "fetch": None,
        "home": "https://lvxintao.github.io/himo/",
        "code": "https://github.com/LvXinTao/HIMO_dataset",
        "licence": "unstated; access via application form",
        "format": "4D HOI + text descriptions + temporal segments",
        "content": "3.3K seqs, 4.08M frames; MULTI-object interaction",
        # Worth flagging rather than burying: the stage-1 plan explicitly excludes
        # multi-object work, so this corpus's distinguishing feature is out of scope.
        "relevance": "multi-object is HIMO's whole point, and stage 1 excludes it -- lowest priority",
        "manual_note": "Fill the Data Access Google Form linked from the project page "
                       "(needs your name and affiliation).",
    },
}


def dir_size(path):
    # -L follows symlinks: data/raw/omomo is one, and without this it reports the 15 bytes
    # of the link itself rather than the 3 GB corpus behind it.
    if not os.path.exists(path):
        return 0
    try:
        out = subprocess.run(["du", "-sbL", path], capture_output=True, text=True, timeout=180)
        return int(out.stdout.split()[0]) if out.returncode == 0 else 0
    except Exception:
        return 0


def incomplete(path):
    """Reasons this directory is not actually usable yet.

    Size alone lies in both directions here. A gdown transfer in flight leaves a multi-GB
    `.part` that looks like a finished corpus, and a git clone that lost its network -- as
    the HUMOTO one did -- leaves a fat `.git` with no working tree at all, which `du` is
    perfectly happy to report as 115 MB of data.
    """
    import glob

    if not os.path.isdir(path):
        return []
    why = []
    parts = glob.glob(os.path.join(path, "*.part")) + glob.glob(os.path.join(path, "**/*.part"))
    if parts:
        why.append(f"{len(parts)} download(s) in flight")
    zips = glob.glob(os.path.join(path, "*.zip"))
    if zips and not any(os.path.isdir(os.path.join(path, d))
                        for d in os.listdir(path) if not d.startswith(".")):
        why.append(f"{len(zips)} zip(s) not yet unpacked")
    for repo in glob.glob(os.path.join(path, "*/.git")):
        work = os.path.dirname(repo)
        if not [f for f in os.listdir(work) if f != ".git"]:
            why.append(f"{os.path.basename(work)}/ cloned but empty (checkout failed)")
    return why


def human(n):
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.0f}P"


def count_sequences(spec, path):
    """Best-effort sequence count. Deliberately shallow -- an exact count needs a parser
    per corpus, and the point here is 'is anything actually there', not a census."""
    import glob

    g = spec.get("seq_glob")
    if not g or not os.path.exists(path):
        return None
    return len(glob.glob(os.path.join(path, g))) or None


def cmd_status(args):
    rows = []
    for name, spec in REGISTRY.items():
        path = os.path.join(RAW, spec["path"])
        present = os.path.exists(path) and bool(os.listdir(path)) if os.path.isdir(path) \
            else os.path.islink(path)
        size = dir_size(path) if present else 0
        n = count_sequences(spec, path)
        rows.append((name, spec, present, size, n))

    print(f"\n{'dataset':11s} {'access':8s} {'on disk':>9s} {'seqs':>7s}  status")
    print("-" * 84)
    for name, spec, present, size, n in rows:
        why = incomplete(os.path.join(RAW, spec["path"]))
        if why:
            state = "INCOMPLETE: " + "; ".join(why)
        elif present and size > 0:
            state = "ready"
        elif spec["access"] == "manual":
            state = "NEEDS YOU -- see --why " + name
        else:
            state = "not fetched: " + (spec.get("fetch") or "")
        print(f"{name:11s} {spec['access']:8s} {human(size):>9s} "
              f"{(str(n) if n else '-'):>7s}  {state}")

    print(f"\nrecords/v1: {human(dir_size(RECORDS))}   subsets: "
          f"{len(os.listdir(SUBSETS)) if os.path.isdir(SUBSETS) else 0}")

    if args.why:
        spec = REGISTRY.get(args.why)
        if not spec:
            raise SystemExit(f"unknown dataset {args.why!r}; have {sorted(REGISTRY)}")
        print(f"\n=== {spec['title']} ===")
        for k in ("home", "code", "licence", "format", "content", "relevance", "manual_note"):
            if spec.get(k):
                print(f"  {k:12s} {spec[k]}")


def write_source_json(name, spec, extra=None):
    """Provenance beside the data. Without this a directory of .zip files six months old is
    unattributable -- you cannot tell which release it is, whether the licence permits what
    you are about to do, or how to get it again."""
    path = os.path.join(RAW, spec["path"])
    os.makedirs(path, exist_ok=True)
    doc = {
        "dataset": name,
        "title": spec["title"],
        "fetched": date.today().isoformat(),
        "home": spec.get("home"),
        "code": spec.get("code"),
        "licence": spec.get("licence"),
        "format": spec.get("format"),
        "access": spec["access"],
    }
    doc.update(extra or {})
    with open(os.path.join(path, "SOURCE.json"), "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    return os.path.join(path, "SOURCE.json")


def cmd_fetch(args):
    name = args.dataset
    spec = REGISTRY.get(name)
    if not spec:
        raise SystemExit(f"unknown dataset {name!r}; have {sorted(REGISTRY)}")
    if spec["access"] == "manual":
        print(f"{spec['title']} cannot be fetched by a script.\n")
        print(f"  {spec.get('manual_note', '')}\n")
        print(f"  home: {spec.get('home')}")
        print(f"\nPut the result in {os.path.join(RAW, spec['path'])}/ and re-run `status`.")
        return 1

    dest = os.path.join(RAW, spec["path"])
    os.makedirs(dest, exist_ok=True)

    if name == "parahome":
        import shutil
        gdown = shutil.which("gdown") or os.path.expanduser("~/miniforge3/envs/hoi/bin/gdown")
        for part, fid in spec["gdrive"].items():
            out = os.path.join(dest, f"{part}.zip")
            if os.path.exists(out):
                print(f"  {part}.zip present, skipping")
                continue
            print(f"  fetching {part} ...", flush=True)
            r = subprocess.run([gdown, fid, "-O", out])
            if r.returncode != 0:
                print(f"  FAILED on {part}; re-run to resume", file=sys.stderr)
                return r.returncode
        write_source_json(name, spec, {"gdrive_ids": spec["gdrive"]})
        print(f"\nunzip with:  cd {dest} && for z in *.zip; do unzip -q -o $z; done")
        return 0

    if name == "humoto":
        repo = os.path.join(dest, "repo")
        if os.path.exists(os.path.join(repo, ".git")):
            print("  repo present; pulling")
            subprocess.run(["git", "-C", repo, "pull", "--ff-only"])
        else:
            r = subprocess.run(["git", "clone", "--depth", "1", spec["code"] + ".git", repo])
            if r.returncode != 0:
                return r.returncode
        write_source_json(name, spec, {"note": "public 10% subset only; "
                                               "full corpus needs an email request"})
        return 0

    print(f"{name}: use `{spec['fetch']}`")
    return 0


SUBSET_TEMPLATE = {
    "name": None,
    "created": None,
    "purpose": "why this selection exists, in a sentence",
    # Free text on purpose. A machine-readable filter would be premature -- the point of
    # writing it down is that the next person can tell whether a clip belongs, and no
    # schema captures 'the box stays put and the robot does not walk' better than saying so.
    "criteria": [
        "task type: pick and place (grasp -> transport -> place), not carry-only",
        "relatively static: no long locomotion phase",
    ],
    # Sequence ids only, per source dataset. Never paths -- a path breaks when raw/ is
    # re-fetched, an id does not.
    "sources": {},
    "excluded": {},
    "notes": "",
}


def cmd_subset(args):
    os.makedirs(SUBSETS, exist_ok=True)
    if args.new:
        d = os.path.join(SUBSETS, args.new)
        p = os.path.join(d, "manifest.json")
        if os.path.exists(p) and not args.force:
            raise SystemExit(f"{p} exists; pass --force to overwrite")
        os.makedirs(d, exist_ok=True)
        doc = dict(SUBSET_TEMPLATE)
        doc["name"] = args.new
        doc["created"] = date.today().isoformat()
        doc["sources"] = {k: [] for k in REGISTRY}
        with open(p, "w") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        print(f"created {p}\n\nFill in `sources` with sequence ids, then commit the manifest.")
        return 0

    if args.show:
        p = os.path.join(SUBSETS, args.show, "manifest.json")
        if not os.path.exists(p):
            raise SystemExit(f"no such subset: {p}")
        with open(p) as f:
            doc = json.load(f)
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        total = sum(len(v) for v in doc.get("sources", {}).values())
        print(f"\n{total} sequences across "
              f"{sum(1 for v in doc.get('sources', {}).values() if v)} datasets")
        return 0

    subs = sorted(os.listdir(SUBSETS)) if os.path.isdir(SUBSETS) else []
    if not subs:
        print("no subsets yet.  create one:  "
              "python scripts/datasets.py subset --new pick_and_place_static")
        return 0
    print(f"{'subset':28s} {'seqs':>6s}  purpose")
    for s in subs:
        p = os.path.join(SUBSETS, s, "manifest.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            doc = json.load(f)
        n = sum(len(v) for v in doc.get("sources", {}).values())
        print(f"{s:28s} {n:6d}  {doc.get('purpose', '')[:44]}")
    return 0


# Verbs that mark a pick-and-place-shaped segment. Deliberately a word list and not a
# classifier: the corpora label their own segments in plain English, and the job here is to
# surface candidates for a human to select from, not to decide for them. `--grep` overrides.
PICK_PLACE_VERBS = ["take out", "put ", "pick", "place", "grab", "lift", "carry",
                    "bring", "move ", "set down", "hold"]


def cmd_browse(args):
    """Show what is selectable, in whatever form each corpus labels itself.

    Every corpus annotates differently -- ParaHome ships frame-range action segments,
    HUMOTO encodes the task in the directory name, OMOMO only has the object -- so this
    prints each in its own idiom rather than forcing one schema. That unification is what
    `records/v1` is for, and it should happen after you have decided what to keep, not
    before.
    """
    import glob
    import json as _json

    ds = args.dataset
    terms = [t.lower() for t in (args.grep.split(",") if args.grep else PICK_PLACE_VERBS)]

    if ds == "parahome":
        base = os.path.join(RAW, "parahome", "seq")
        hits, seqs = [], 0
        for f in sorted(glob.glob(os.path.join(base, "*/text_annotation.json"))):
            seq = os.path.basename(os.path.dirname(f))
            try:
                ann = _json.load(open(f))
            except Exception:
                continue
            seqs += 1
            for span, text in ann.items():
                if any(t in text.lower() for t in terms):
                    a, b = (span.split() + ["?", "?"])[:2]
                    hits.append((seq, int(a), int(b), text))
        print(f"{len(hits)} matching segments across {seqs} sequences "
              f"(terms: {', '.join(terms)})\n")
        for seq, a, b, text in hits[: args.limit]:
            # ParaHome is 30 fps; a segment's length is the first thing that says whether
            # it is a contained manipulation or a whole locomotion phase.
            print(f"  {seq:5s} {a:6d}-{b:<6d} {(b - a) / 30:5.1f}s  {text}")
        if len(hits) > args.limit:
            print(f"  ... {len(hits) - args.limit} more (raise --limit)")
        return 0

    if ds == "humoto":
        base = os.path.join(RAW, "humoto", "repo", "humoto")
        names = sorted(os.listdir(base)) if os.path.isdir(base) else []
        sel = [n for n in names if any(t.replace(" ", "_") in n.lower() for t in terms)]
        print(f"{len(sel)}/{len(names)} sequences match (name encodes the task)\n")
        for n in sel[: args.limit]:
            print(f"  {n}")
        return 0

    if ds == "grab":
        import numpy as np

        base = os.path.join(RAW, "grab", "GRAB", "grab")
        # motion_intent is a field in every npz, so no keyword guessing is needed here --
        # unlike ParaHome (free-text segments) or HUMOTO (task encoded in the filename).
        rows, counts = [], {}
        for f in sorted(glob.glob(os.path.join(base, "s*/*.npz"))):
            d = np.load(f, allow_pickle=True)
            it = str(d["motion_intent"])
            counts[it] = counts.get(it, 0) + 1
            if args.grep is None or any(t in it.lower() for t in terms):
                rows.append((os.path.basename(os.path.dirname(f)), str(d["obj_name"]), it,
                             int(d["n_frames"]) / float(d["framerate"])))
        print("motion_intent across the corpus:")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  {k:12s} {v:5d}")
        print(f"\n{len(rows)} sequences match\n")
        for sbj, obj, it, secs in rows[: args.limit]:
            print(f"  {sbj:4s} {obj:16s} {it:12s} {secs:5.1f}s")
        if len(rows) > args.limit:
            print(f"  ... {len(rows) - args.limit} more (raise --limit)")
        return 0

    if ds == "omomo":
        import re
        base = os.path.join(RAW, "omomo")
        objs = {}
        for f in os.listdir(base):
            m = re.match(r"sub\d+_([a-z]+)_\d+\.pt$", f)
            if m:
                objs[m.group(1)] = objs.get(m.group(1), 0) + 1
        print("OMOMO has no action labels -- only the object. Counts per object:\n")
        for o, c in sorted(objs.items(), key=lambda kv: -kv[1]):
            print(f"  {o:16s} {c:4d}")
        print("\n(CHOIS's omomo_text_anno_json_data adds captions; "
              "see coarsenet/preprocess_omomo.py --text-anno)")
        return 0

    raise SystemExit(f"browse not implemented for {ds!r} (nothing downloaded yet?)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="what is on disk, what is missing, and why")
    s.add_argument("--why", metavar="DATASET", help="print access details for one dataset")
    s.set_defaults(func=cmd_status)

    f = sub.add_parser("fetch", help="download a dataset that permits automated access")
    f.add_argument("--dataset", required=True, choices=sorted(REGISTRY))
    f.set_defaults(func=cmd_fetch)

    r = sub.add_parser("browse", help="what is selectable in a corpus, in its own labels")
    r.add_argument("--dataset", required=True, choices=sorted(REGISTRY))
    r.add_argument("--grep", help="comma-separated terms; default is a pick-and-place verb list")
    r.add_argument("--limit", type=int, default=40)
    r.set_defaults(func=cmd_browse)

    b = sub.add_parser("subset", help="create, show or list subset manifests")
    b.add_argument("--new", metavar="NAME")
    b.add_argument("--show", metavar="NAME")
    b.add_argument("--force", action="store_true")
    b.set_defaults(func=cmd_subset)

    args = ap.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
