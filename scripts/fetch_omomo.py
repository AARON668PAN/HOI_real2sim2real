"""Fetch the OMOMO source motions that holosoma retargets from.

The OmniRetarget data under data/ is the *output* of retargeting -- G1 joint
trajectories. Retargeting to a new robot needs the human side, which holosoma reads as
InterMimic `.pt` tensors (`load_intermimic_data` slices human joints out of columns
162:318 and the object pose out of 318:325).

`Kashu7100/eden_omomo_holosoma` carries all 4421 OMOMO sequences in exactly that layout,
plus the object meshes under `captured_objects/`.

  python scripts/fetch_omomo.py                 # everything
  python scripts/fetch_omomo.py --object largebox

Xet transfer is disabled: it fails partway through on this network with a middleware
error, while the classic CDN path resumes cleanly. Each attempt resumes what the last
one left behind, and hf-mirror.com is tried if huggingface.co keeps failing.
"""

import argparse
import os
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import list_repo_files, snapshot_download  # noqa: E402

REPO = "Kashu7100/eden_omomo_holosoma"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flatten(dest):
    """holosoma's --data-dir looks for <task_name>.pt directly inside it."""
    processed = os.path.join(dest, "processed")
    if not os.path.isdir(processed):
        return
    for f in os.listdir(processed):
        os.replace(os.path.join(processed, f), os.path.join(dest, f))
    os.rmdir(processed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default=None, help="restrict to one OMOMO object")
    ap.add_argument("--dest", default=os.path.join(ROOT, "data/omomo_source"))
    ap.add_argument("--attempts", type=int, default=12)
    args = ap.parse_args()

    pattern = f"*_{args.object}_*.pt" if args.object else "*.pt"
    os.makedirs(args.dest, exist_ok=True)

    expected = None
    for attempt in range(1, args.attempts + 1):
        endpoint = "https://hf-mirror.com" if attempt > 4 and attempt % 2 == 0 else None
        if endpoint:
            os.environ["HF_ENDPOINT"] = endpoint
        else:
            os.environ.pop("HF_ENDPOINT", None)
        try:
            if expected is None:
                names = list_repo_files(REPO, repo_type="dataset")
                expected = [f for f in names if f.endswith(".pt")
                            and (args.object is None or f"_{args.object}_" in f)]
                print(f"{len(expected)} sequences to fetch from {REPO}", flush=True)
            snapshot_download(REPO, repo_type="dataset", local_dir=args.dest,
                              allow_patterns=[pattern, "captured_objects/*"],
                              max_workers=4)
            break
        except Exception as e:  # noqa: BLE001 -- any transport failure is worth retrying
            print(f"attempt {attempt}/{args.attempts} failed "
                  f"({endpoint or 'huggingface.co'}): {type(e).__name__}: {str(e)[:160]}",
                  flush=True)
            time.sleep(min(30, 3 * attempt))
    flatten(args.dest)

    got = [f for f in os.listdir(args.dest) if f.endswith(".pt")]
    size = sum(os.path.getsize(os.path.join(args.dest, f)) for f in got) / 1e6
    print(f"\n{len(got)} .pt files, {size:.0f} MB -> {args.dest}", flush=True)
    if expected and len(got) < len(expected):
        print(f"INCOMPLETE: {len(expected) - len(got)} still missing", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
