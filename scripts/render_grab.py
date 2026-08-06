"""Quick-look renderer for a GRAB sequence: SMPL-X body + hands + the lifted object + table.

Sibling of render_parahome.py, same purpose -- eyeball a
`python scripts/datasets.py browse --dataset grab` candidate before it goes into a subset
manifest. Needs data/raw/smplx_models/smplx/SMPLX_{GENDER}.npz (see data/README.md).

    python scripts/render_grab.py --subject s1 --seq spheresmall_lift \
        --out results/grab_demo.mp4
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAB = os.path.join(ROOT, "data/raw/grab/GRAB")
SMPLX_MODELS = os.path.join(ROOT, "data/raw/smplx_models")


def apply(transl, orient, pts):
    """pts in the mesh's own rest frame -> world, via GRAB's axis-angle + translation."""
    Rm = R.from_rotvec(orient).as_matrix()  # [T, 3, 3]
    return np.einsum("tij,pj->tpi", Rm, pts) + transl[:, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="s1")
    ap.add_argument("--seq", required=True, help="e.g. spheresmall_lift")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4, help="frame stride (source is 120 fps)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--n-obj-pts", type=int, default=1200)
    args = ap.parse_args()

    npz = os.path.join(GRAB, "grab", args.subject, f"{args.seq}.npz")
    d = np.load(npz, allow_pickle=True)
    body = d["body"].item()
    obj = d["object"].item()
    table = d["table"].item()
    gender, ncomp, fps = str(d["gender"]), int(d["n_comps"]), float(d["framerate"])
    n = int(d["n_frames"])
    frames = list(range(0, n, args.stride))

    vtemp = trimesh.load(os.path.join(GRAB, body["vtemp"]), process=False).vertices
    model = __import__("smplx").create(
        SMPLX_MODELS, model_type="smplx", gender=gender, use_pca=True, num_pca_comps=ncomp,
        flat_hand_mean=True, v_template=torch.tensor(vtemp, dtype=torch.float32),
        batch_size=len(frames))
    p = body["params"]
    kw = {k: torch.tensor(np.asarray(p[k])[frames], dtype=torch.float32)
          for k in ("transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose")}
    with torch.no_grad():
        joints = model(**kw).joints.numpy()  # [F, 127, 3]; 0:22 body, hands follow

    obj_mesh = trimesh.load(os.path.join(GRAB, obj["object_mesh"]), process=False, force="mesh")
    obj_local, _ = trimesh.sample.sample_surface(obj_mesh, args.n_obj_pts,
                                                  seed=np.random.default_rng(0))
    obj_world = apply(np.asarray(obj["params"]["transl"])[frames],
                      np.asarray(obj["params"]["global_orient"])[frames], np.asarray(obj_local))

    table_mesh = trimesh.load(os.path.join(GRAB, table["table_mesh"]), process=False, force="mesh")
    table_local, _ = trimesh.sample.sample_surface(table_mesh, 1500,
                                                    seed=np.random.default_rng(1))
    # The table does not move during a lift -- one static placement from frame 0 is the
    # scene's reference plane, not something worth animating per frame.
    table_world = apply(np.asarray(table["params"]["transl"])[:1],
                        np.asarray(table["params"]["global_orient"])[:1],
                        np.asarray(table_local))[0]

    # SMPL-X joint order: 0 pelvis .. 21 right wrist is the 22-joint body chain used by
    # every SMPL-family model; a fixed constant, not something GRAB defines per-file.
    SKEL = [(0, 1, "tab:orange"), (1, 4, "tab:orange"), (4, 7, "tab:orange"), (7, 10, "tab:orange"),
            (0, 2, "tab:cyan"), (2, 5, "tab:cyan"), (5, 8, "tab:cyan"), (8, 11, "tab:cyan"),
            (0, 3, "0.3"), (3, 6, "0.3"), (6, 9, "0.3"), (9, 12, "0.3"), (12, 15, "0.3"),
            (9, 13, "tab:red"), (13, 16, "tab:red"), (16, 18, "tab:red"), (18, 20, "tab:red"),
            (9, 14, "tab:blue"), (14, 17, "tab:blue"), (17, 19, "tab:blue"), (19, 21, "tab:blue")]

    lo = np.minimum(joints[:, :22].reshape(-1, 3).min(0), obj_world.reshape(-1, 3).min(0))
    hi = np.maximum(joints[:, :22].reshape(-1, 3).max(0), obj_world.reshape(-1, 3).max(0))
    lo, hi = np.minimum(lo, table_world.min(0)), np.maximum(hi, table_world.max(0))
    center, span = (lo + hi) / 2, max((hi - lo).max(), 0.5) * 0.65

    fig = plt.figure(figsize=(8, 7))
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
            axp.view_init(elev=15, azim=-70)
            axp.set_xticks([]); axp.set_yticks([]); axp.set_zticks([])

            axp.scatter(*table_world.T, s=1, c="0.75", alpha=0.35, depthshade=False)
            J = joints[k]
            for a, b, c in SKEL:
                axp.plot(*zip(J[a], J[b]), c=c, lw=3)
            axp.scatter(*J[:22].T, s=8, c="k", depthshade=False)
            axp.scatter(*obj_world[k].T, s=2, c="tab:green", alpha=0.85, depthshade=False)

            axp.set_title(f"GRAB {args.subject}/{args.seq}  t={t/fps:4.1f}s", fontsize=11)
            writer.grab_frame()
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(frames)}", flush=True)

    print(f"{len(frames)} frames @ {args.fps}fps -> {args.out}")


if __name__ == "__main__":
    main()
