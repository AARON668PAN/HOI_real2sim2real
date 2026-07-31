"""Fetch the OMOMO largebox source motions that holosoma retargets from.

The OmniRetarget dataset we already have under data/ is the *output* of retargeting --
G1 joint trajectories. Retargeting to a new robot needs the human side, which holosoma
reads as InterMimic `.pt` tensors (`load_intermimic_data` slices human joints out of
columns 162:318 and the object pose out of 318:325).

`Kashu7100/eden_omomo_holosoma` carries all 4421 OMOMO sequences in exactly that layout;
this pulls just the largebox subset, since largebox is the only object holosoma ships a
scene and urdf template for.
"""

import os
import sys

from huggingface_hub import list_repo_files, snapshot_download

REPO = "Kashu7100/eden_omomo_holosoma"
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data/omomo_largebox")


def main():
    files = [f for f in list_repo_files(REPO, repo_type="dataset")
             if f.endswith(".pt") and "_largebox_" in f]
    print(f"{len(files)} largebox sequences in {REPO}")

    snapshot_download(
        REPO, repo_type="dataset", local_dir=DEST,
        allow_patterns=["*_largebox_*.pt"],
        max_workers=8,
    )

    # holosoma's loader takes --data-dir and looks for <task_name>.pt directly inside it,
    # so flatten the repo's `processed/` prefix away.
    processed = os.path.join(DEST, "processed")
    if os.path.isdir(processed):
        for f in os.listdir(processed):
            os.replace(os.path.join(processed, f), os.path.join(DEST, f))
        os.rmdir(processed)

    got = [f for f in os.listdir(DEST) if f.endswith(".pt")]
    size = sum(os.path.getsize(os.path.join(DEST, f)) for f in got) / 1e6
    print(f"{len(got)} files, {size:.0f} MB -> {DEST}")
    if len(got) != len(files):
        print(f"WARNING: expected {len(files)}", file=sys.stderr)


if __name__ == "__main__":
    main()
