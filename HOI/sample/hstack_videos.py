"""Tile videos without ffmpeg: python HOI/sample/hstack_videos.py <out.mp4> <a.mp4> <b.mp4> [...] [--cols N]
Frames are cropped to the smallest common size; one row unless --cols is given."""
import sys

import imageio.v2 as imageio
import numpy as np

args = sys.argv[1:]
cols = int(args[args.index("--cols") + 1]) if "--cols" in args else None
args = [a for i, a in enumerate(args) if a != "--cols" and (i == 0 or args[i - 1] != "--cols")]
out, srcs = args[0], args[1:]
cols = cols or len(srcs)
readers = [imageio.get_reader(s) for s in srcs]
fps = readers[0].get_meta_data().get("fps", 30)
w = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=1)
for frames in zip(*readers):
    h = min(f.shape[0] for f in frames); ww = min(f.shape[1] for f in frames)
    fr = [f[:h, :ww] for f in frames]
    while len(fr) % cols:
        fr.append(np.zeros_like(fr[0]))
    rows = [np.concatenate(fr[i:i + cols], axis=1) for i in range(0, len(fr), cols)]
    w.append_data(np.concatenate(rows, axis=0))
w.close()
print(f"wrote {out}")
