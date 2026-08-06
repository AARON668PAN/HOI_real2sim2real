"""Quick-look renderer for a ParaHome segment: skeleton + the object it manipulates.

Not a training-pipeline script -- for eyeballing what a candidate pick-and-place segment
in `python scripts/datasets.py browse --dataset parahome` actually looks like before it
goes into a subset manifest.

Joint layout, worked out empirically (ParaHome ships no schema for it): `joint_positions.pkl`
is [T, 73, 3]; rows 0:23 match `bone_vectors.pkl`'s 23 named body joints exactly (frame-0 z
height checked against each name: hips 0.89 m, head 1.38 m, feet 0.01-0.02 m -- a coherent
standing pose in that order), row 23 lands within 1 mm of `jLeftWrist`'s own z, confirming
rows 23:43 are the 20 left-hand joints and 43:63 the 20 right-hand ones. Rows 63:73 are
unidentified (files "coming soon" per HUMOTO's own docs pattern) and unused here -- the
23-joint body chain is enough to see the motion.

    python scripts/render_parahome.py --seq s1 --start 660 --end 960 \
        --objects pot --context diningtable,gasstove,drawer --out results/parahome_demo.mp4
"""

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQ_DIR = os.path.join(ROOT, "data/raw/parahome/seq")
SCAN_DIR = os.path.join(ROOT, "data/raw/parahome/scan")

BODY_NAMES = [
    "pHipOrigin", "jL5S1", "jL4L3", "jL1T12", "jT9T8", "jT1C7", "jC1Head",
    "jRightT4Shoulder", "jRightShoulder", "jRightElbow", "jRightWrist",
    "jLeftT4Shoulder", "jLeftShoulder", "jLeftElbow", "jLeftWrist",
    "jRightHip", "jRightKnee", "jRightAnkle", "jRightBallFoot",
    "jLeftHip", "jLeftKnee", "jLeftAnkle", "jLeftBallFoot",
]
_i = {n: k for k, n in enumerate(BODY_NAMES)}
# (parent, child, colour) -- a standard Xsens-style chain, spine + two arms + two legs.
SKELETON = [
    ("pHipOrigin", "jL5S1", "0.3"), ("jL5S1", "jL4L3", "0.3"), ("jL4L3", "jL1T12", "0.3"),
    ("jL1T12", "jT9T8", "0.3"), ("jT9T8", "jT1C7", "0.3"), ("jT1C7", "jC1Head", "0.3"),
    ("jT1C7", "jRightT4Shoulder", "tab:red"), ("jRightT4Shoulder", "jRightShoulder", "tab:red"),
    ("jRightShoulder", "jRightElbow", "tab:red"), ("jRightElbow", "jRightWrist", "tab:red"),
    ("jT1C7", "jLeftT4Shoulder", "tab:blue"), ("jLeftT4Shoulder", "jLeftShoulder", "tab:blue"),
    ("jLeftShoulder", "jLeftElbow", "tab:blue"), ("jLeftElbow", "jLeftWrist", "tab:blue"),
    ("pHipOrigin", "jRightHip", "tab:orange"), ("jRightHip", "jRightKnee", "tab:orange"),
    ("jRightKnee", "jRightAnkle", "tab:orange"), ("jRightAnkle", "jRightBallFoot", "tab:orange"),
    ("pHipOrigin", "jLeftHip", "tab:cyan"), ("jLeftHip", "jLeftKnee", "tab:cyan"),
    ("jLeftKnee", "jLeftAnkle", "tab:cyan"), ("jLeftAnkle", "jLeftBallFoot", "tab:cyan"),
]


def load(seq):
    d = os.path.join(SEQ_DIR, seq)
    jp = pickle.load(open(os.path.join(d, "joint_positions.pkl"), "rb"))
    ot = pickle.load(open(os.path.join(d, "object_transformations.pkl"), "rb"))
    ann = None
    ap = os.path.join(d, "text_annotation.json")
    if os.path.exists(ap):
        import json
        ann = json.load(open(ap))
    return jp, ot, ann


def object_points(name, n=900, seed=0):
    """A fixed point sample in the object's own frame -- decimation needs
    `fast_simplification`, not installed, so this is the cheap substitute: enough points to
    read as the object's shape, transformed fresh every frame by its own 4x4."""
    mesh = trimesh.load(os.path.join(SCAN_DIR, name, "simplified", "base.obj"),
                        process=False, force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=np.random.default_rng(seed))
    return np.asarray(pts)


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="s1")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--objects", default="", help="comma-separated object_base names to animate")
    ap.add_argument("--context", default="", help="comma-separated STATIC objects for scene reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2, help="frame stride (source is 30 fps)")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    jp, ot, ann = load(args.seq)
    frames = list(range(args.start, min(args.end, len(jp)), args.stride))
    if not frames:
        raise SystemExit(f"no frames in [{args.start}, {args.end})")

    label = ""
    if ann:
        for span, text in ann.items():
            a, b = map(int, span.split())
            if a <= args.start < b or a < args.end <= b or (args.start <= a and b <= args.end):
                label += f"{text}  "

    obj_names = [o for o in args.objects.split(",") if o]
    ctx_names = [o for o in args.context.split(",") if o]
    obj_pts0 = {o: object_points(o) for o in obj_names}
    ctx_pts0 = {o: object_points(o, n=500) for o in ctx_names}
    ctx_world = {o: apply(ot[frames[0]][f"{o}_base"], pts) for o, pts in ctx_pts0.items()}

    all_body = jp[frames][:, :23]
    all_obj = np.concatenate([apply(ot[t][f"{o}_base"], obj_pts0[o])
                              for t in frames for o in obj_names]) if obj_names else all_body
    lo = np.minimum(all_body.reshape(-1, 3).min(0), all_obj.reshape(-1, 3).min(0))
    hi = np.maximum(all_body.reshape(-1, 3).max(0), all_obj.reshape(-1, 3).max(0))
    for pts in ctx_world.values():
        lo = np.minimum(lo, pts.min(0))
        hi = np.maximum(hi, pts.max(0))
    center, span = (lo + hi) / 2, max((hi - lo).max(), 0.5) * 0.65

    fig = plt.figure(figsize=(9, 7.5))
    axp = fig.add_subplot(111, projection="3d")
    axp.set_box_aspect((1, 1, 1))

    writer = FFMpegWriter(fps=args.fps)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with writer.saving(fig, args.out, dpi=130):
        for k, t in enumerate(frames):
            axp.cla()
            axp.set_xlim(center[0] - span, center[0] + span)
            axp.set_ylim(center[1] - span, center[1] + span)
            axp.set_zlim(max(0, center[2] - span), center[2] + span)
            axp.view_init(elev=18, azim=-60)
            axp.set_xticks([]); axp.set_yticks([]); axp.set_zticks([])

            for name, pts in ctx_world.items():
                axp.scatter(*pts.T, s=1, c="0.75", alpha=0.35, depthshade=False)

            body = jp[t]
            segs = [[body[_i[a]], body[_i[b]]] for a, b, _ in SKELETON]
            cols = [c for _, _, c in SKELETON]
            axp.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=3))
            axp.scatter(*body[:23].T, s=8, c="k", depthshade=False)

            for o in obj_names:
                pts = apply(ot[t][f"{o}_base"], obj_pts0[o])
                axp.scatter(*pts.T, s=2, c="tab:green", alpha=0.8, depthshade=False)

            secs = (t - args.start) / 30.0
            axp.set_title(f"ParaHome {args.seq}  t={t} ({secs:4.1f}s)\n{label}", fontsize=10)
            writer.grab_frame()
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(frames)}", flush=True)

    print(f"{len(frames)} frames @ {args.fps}fps -> {args.out}")


if __name__ == "__main__":
    main()
