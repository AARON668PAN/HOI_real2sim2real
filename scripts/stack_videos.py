"""Put rendered clips side by side with a label burnt into each panel.

`render_traj.py` can already stack several trajectories because it owns the MuJoCo scene
for all of them. Two clips from *different* renderers -- the OMOMO human skeleton and the
retargeted robot -- cannot be produced in one pass, so they get stacked afterwards.

ffmpeg's `hstack` would do it, except the ffmpeg that ships inside imageio-ffmpeg is
built without freetype, so `drawtext` does not exist and the panels would be unlabelled.
Doing it in Python costs one decode pass and keeps the labels.

    python scripts/stack_videos.py --in human.mp4 --label "OMOMO human" \
        --in robot.mp4 --label "HU_D04 retargeted" --out pair.mp4

Panels of different heights are top-aligned and padded; a short clip holds its last frame
so a length mismatch does not silently truncate the longer one.
"""

import argparse
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT = {}


def font(size):
    if size not in _FONT:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            if os.path.exists(p):
                _FONT[size] = ImageFont.truetype(p, size)
                break
        else:
            _FONT[size] = ImageFont.load_default()
    return _FONT[size]


def label_frame(img, text):
    if not text:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    f = font(max(13, im.width // 40))
    box = dr.textbbox((0, 0), text, font=f)
    dr.rectangle((6, 6, 12 + box[2] - box[0], 14 + box[3] - box[1]), fill=(0, 0, 0, 150))
    dr.text((9, 8), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", action="append", required=True)
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()

    labels = list(args.label) + [""] * (len(args.inputs) - len(args.label))
    frames = []
    for p in args.inputs:
        rd = imageio.get_reader(p)
        fps = args.fps or rd.get_meta_data().get("fps", 30)
        frames.append([np.asarray(f) for f in rd])
        rd.close()

    n = max(len(f) for f in frames)
    h = max(f[0].shape[0] for f in frames)

    def panel(seq, t, text):
        img = seq[min(t, len(seq) - 1)]
        if img.shape[0] < h:  # top-align and pad, so panels of unequal height still stack
            pad = np.zeros((h - img.shape[0], img.shape[1], img.shape[2]), img.dtype)
            img = np.vstack([img, pad])
        return label_frame(img, text)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with imageio.get_writer(args.out, fps=fps, macro_block_size=1, quality=6) as w:
        for t in range(n):
            w.append_data(np.hstack([panel(s, t, lb) for s, lb in zip(frames, labels)]))
    print(f"{n} frames @ {fps:g}fps -> {args.out} "
          f"({os.path.getsize(args.out)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
