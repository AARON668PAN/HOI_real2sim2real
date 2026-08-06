"""Draw what a BPS encoding actually is, on our own object meshes.

BPS turns a mesh of arbitrary vertex count into a fixed-length vector. Our thirteen
objects have 13.5k-35k vertices each, which no fixed-width network input can take, and
resampling the surface does not fix it: point 7 on a box and point 7 on a lamp describe
nothing in common, so a network cannot learn what dimension 7 means.

BPS fixes the *query* instead of the surface. One set of basis points, shared by every
object, and for each of them the vector to the nearest surface point. Dimension 7 is then
"how far is the surface in this direction", which means the same thing for every object,
and that is what makes the encoding comparable.

Drawn as a planar slice. The real encoding is 1024 basis points in 3D; a 3D scatter of
them reads as a featureless blob on the page, and the property being explained --
different shape, same query set, different distance field -- is exactly as true in 2D.

    python scripts/viz_bps.py --out /tmp/bps.png
"""

import argparse
import os

import numpy as np
import torch
import trimesh

MODELS = "holosoma/src/holosoma_retargeting/holosoma_retargeting/models"

RAMP = "Blues"           # sequential: the quantity is a magnitude, so one hue light->dark
INK = "#1f2933"
MUTED = "#7b8794"
SURFACE = "#cbd2d9"
N_BASIS_2D = 96          # legible on a page; the real encoder uses 1024 in 3D


def load_centred(name, root):
    m = trimesh.load(os.path.join(root, name, f"{name}.obj"), force="mesh")
    v = np.asarray(m.vertices, dtype=np.float32)
    return v - v.mean(0)


def slice_xy(verts, frac=0.06):
    """Vertices in a thin slab about the centre, projected to xy."""
    h = np.ptp(verts[:, 2]) * frac
    return verts[np.abs(verts[:, 2]) < h][:, :2]


def ring(n, r):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 1) * r


def deltas(pts, basis):
    """Nearest-surface vector for each basis point -- CHOIS's feature_type 'deltas',
    by cdist rather than bps_torch's chamfer CUDA extension, which is not installed
    and is not needed for a nearest-neighbour query of this size."""
    i = torch.cdist(torch.as_tensor(basis)[None].float(),
                    torch.as_tensor(pts)[None].float())[0].argmin(1)
    return pts[i] - basis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=MODELS)
    ap.add_argument("--out", default="/tmp/bps.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    demo = "largebox"
    others = ["clothesstand", "floorlamp", "whitechair", "smallbox"]
    names = [demo] + others

    slices = {n: slice_xy(load_centred(n, args.root)) for n in names}
    # One basis for all of them, sized to the largest object -- the whole point is that
    # the query set does not change per object.
    R = max(np.abs(s).max() for s in slices.values()) * 1.18
    basis = ring(N_BASIS_2D, R)
    D = {n: deltas(slices[n], basis) for n in names}
    dist = {n: np.linalg.norm(D[n], axis=1) for n in names}

    hi = max(d.max() for d in dist.values())
    norm = colors.Normalize(0, hi)
    smap = cm.ScalarMappable(norm=norm, cmap=RAMP)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2), facecolor="white")
    fig.suptitle("BPS — a fixed set of query points, not a resampling of the surface",
                 fontsize=16, color=INK, y=0.975)

    def frame(ax, title, sub=None):
        ax.set_aspect("equal")
        ax.set_xlim(-R * 1.12, R * 1.12); ax.set_ylim(-R * 1.12, R * 1.12)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)
        if sub:
            ax.text(0.5, -0.045, sub, transform=ax.transAxes, ha="center",
                    fontsize=9.5, color=MUTED)

    s = slices[demo]
    for ax, step in zip(axes[0], ("mesh", "basis", "delta")):
        if step in ("mesh", "delta"):
            ax.scatter(s[:, 0], s[:, 1], s=2.5, c=SURFACE, zorder=1)
        if step in ("basis", "delta"):
            c = smap.to_rgba(dist[demo]) if step == "delta" else MUTED
            ax.scatter(basis[:, 0], basis[:, 1], s=26, c=c, zorder=3,
                       edgecolors="white", linewidths=.8)
        if step == "delta":
            for p, d in zip(basis, D[demo]):
                ax.annotate("", xy=p + d, xytext=p, zorder=2,
                            arrowprops=dict(arrowstyle="-|>", lw=1.0, color=MUTED,
                                            alpha=.75, shrinkA=0, shrinkB=0))
    frame(axes[0][0], "1 · the mesh", f"{demo}, 13 551 vertices — variable per object")
    frame(axes[0][1], "2 · the basis", f"{N_BASIS_2D} points — identical for every object")
    frame(axes[0][2], "3 · the encoding", "each basis point → its nearest surface point")

    for ax, n in zip(axes[1], ["largebox", "clothesstand", "floorlamp"]):
        ax.scatter(slices[n][:, 0], slices[n][:, 1], s=2.5, c=SURFACE, zorder=1)
        ax.scatter(basis[:, 0], basis[:, 1], s=34, c=smap.to_rgba(dist[n]), zorder=3,
                   edgecolors="white", linewidths=.8)
        ext = np.ptp(load_centred(n, args.root), axis=0)
        frame(ax, n, f"{ext[0]:.2f} × {ext[1]:.2f} × {ext[2]:.2f} m")

    fig.text(0.5, 0.505,
             "Same query points every time — only the distance field changes. "
             "That is what makes dimension k mean the same thing across objects.",
             ha="center", fontsize=11, color=INK)

    cax = fig.add_axes([0.34, 0.045, 0.32, 0.017])
    cb = fig.colorbar(smap, cax=cax, orientation="horizontal")
    cb.set_label("distance to nearest surface (m)   ·   dark = far", fontsize=10, color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=0)

    fig.subplots_adjust(top=0.90, bottom=0.105, hspace=0.30, wspace=0.06)
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
