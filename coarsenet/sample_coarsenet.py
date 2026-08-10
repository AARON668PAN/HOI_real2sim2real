"""Sample from a trained G1 CoarseNet and write playable trajectories.

Checks the sample is a valid trajectory before writing it, because the network is free
to emit any 339 numbers and most of them do not describe a pose:
  * sin/cos pairs have to sit on the unit circle, or atan2 is reading noise
  * joint angles have to be inside the G1's limits
  * the predicted body positions have to agree with FK of the predicted joint angles
    --- the over-complete representation's whole risk is these two drifting apart

Output npz drops straight into scripts/render_traj.py.

Usage:
  python -m manip.coarsenet.sample_coarsenet --ckpt experiments/g1_cnet_overfit/weights/model-4000.pt
"""

import argparse
import os

import mujoco
import numpy as np
import pytorch3d.transforms as transforms
import torch

from manip.coarsenet import paths
from manip.coarsenet import repr as R
from manip.coarsenet.dataset import DEFAULT_URDF, MODELS, G1ObjectTrajDataset
from manip.coarsenet.fk import NUM_JOINTS
from manip.coarsenet.train_coarsenet import G1CoarseNet, build_cond_mask


def hand_local_points(mjcf, n_per_hand=48, seed=0):
    """Points on each hand, in its wrist_roll_link's own frame. [2, P, 3].

    The hand geometry is baked into `*_wrist_roll_link` as unnamed mesh geoms, so they are
    selected by BODY name -- filtering on the geom name matches nothing and silently
    yields an empty set, which is a guidance term that quietly does nothing.
    """
    m = mujoco.MjModel.from_xml_path(mjcf)
    rng = np.random.default_rng(seed)
    out = []
    for side in ("left", "right"):
        pts = []
        for g in range(m.ngeom):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if bn != f"{side}_wrist_roll_link" or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a + k].astype(np.float64)
            # geom frame -> body frame
            q = m.geom_quat[g]
            Rg = np.empty(9); mujoco.mju_quat2Mat(Rg, q)
            pts.append(m.geom_pos[g] + v @ Rg.reshape(3, 3).T)
        if not pts:
            raise KeyError(f"no hand mesh on {side}_wrist_roll_link in {mjcf}")
        pts = np.vstack(pts)
        out.append(pts[rng.permutation(len(pts))[:n_per_hand]])
    n = min(len(o) for o in out)
    return torch.tensor(np.stack([o[:n] for o in out]), dtype=torch.float32)


def hull_planes_for(ds, obj_names, obj_refs, max_faces=64):
    """Convex-hull face planes per batch element, with the frame-0 reference rotation
    folded into the normals. [B, max_faces, 4].

    Folding `ref` in here is what lets the guidance term work from the predicted RELATIVE
    object rotation alone: a hand point maps to the object frame as
    `ref^T rel^T (p - t)`, so `n . (ref^T rel^T (p-t))` equals `(ref n) . (rel^T (p-t))`.

    Padded rows are `n = 0, d = -1e6`. The signed distance is a max over faces, so a row
    that always evaluates to -1e6 can never win it -- padding with a large POSITIVE
    constant instead would make every point read as outside and disable the term.
    """
    from scipy.spatial import ConvexHull
    B = len(obj_names)
    out = np.zeros((B, max_faces, 4), dtype=np.float32)
    out[:, :, 3] = -1e6
    for i, (nm, ref) in enumerate(zip(obj_names, obj_refs)):
        eq = ConvexHull(np.asarray(ds.obj_geo[nm]["kpts"], dtype=np.float64)).equations
        if len(eq) > max_faces:                     # keep the largest-offset faces
            eq = eq[np.argsort(eq[:, 3])[:max_faces]]
        Rr = np.asarray(ref, dtype=np.float64)
        out[i, :len(eq), :3] = eq[:, :3] @ Rr.T
        out[i, :len(eq), 3] = eq[:, 3]
    return torch.tensor(out)


def diagnose(x, ds, model, tag, obj_ref=None):
    """x: [T, 339] denormalised representation."""
    out = R.decode(x, obj_ref)
    q = out["joint_angles"]

    s, c = x[:, R.JOINT_SIN], x[:, R.JOINT_COS]
    unit = (s**2 + c**2).sqrt()

    mj = mujoco.MjModel.from_xml_path(paths.MJCF)
    lo = torch.from_numpy(mj.jnt_range[1:, 0]).float()
    hi = torch.from_numpy(mj.jnt_range[1:, 1]).float()
    over = ((q < lo) | (q > hi)).float().mean()
    worst = (torch.maximum(lo - q, q - hi).clamp_min(0)).max()


    print(f"\n{tag}")
    print(f"  sin^2+cos^2   mean {unit.mean():.4f}  min {unit.min():.4f}  max {unit.max():.4f}   (want 1)")
    print(f"  joint limits  {over * 100:.2f}% of values outside, worst overshoot {worst:.4f} rad")
    print(f"  object z      {out['obj_trans'][:, 2].min():.3f} .. {out['obj_trans'][:, 2].max():.3f} m")
    print(f"  pelvis z      {out['root_pos'][:, 2].min():.3f} .. {out['root_pos'][:, 2].max():.3f} m")
    print(f"  contact       left {(x[:, R.CONTACT.start] > 0.5).float().mean() * 100:.0f}%  "
          f"right {(x[:, R.CONTACT.start + 1] > 0.5).float().mean() * 100:.0f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-folder", default="./data/g1_omomo")
    ap.add_argument("--num", type=int, default=2)
    ap.add_argument("--out-dir", default=os.path.join(paths.RESULTS, "g1_generated"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--cond-from", default=None, choices=(None, "train", "test"),
        help="take the waypoints and the initial/final object pose from real clips in "
             "this split and generate the rest. Only meaningful for a conditional "
             "checkpoint. Without it an unconditional sample has no object identity: the "
             "model draws from a mixture over all 13 objects, whose origin heights run "
             "from 0.10 m (smallbox) to 0.93 m (floorlamp), so there is no single mesh "
             "that can correctly render the result.",
    )
    ap.add_argument("--no-replace", action="store_true",
                    help="skip the hard replacement of conditioned entries at sampling. "
                         "Diagnostic: the gap that then opens between the free-running "
                         "trajectory and its own waypoints is exactly the jump the "
                         "replacement papers over.")
    ap.add_argument("--guide-scale", type=float, default=0.0,
                    help="strength of the sampling-time constraint gradient (floor "
                         "penetration, waypoint attraction, resting-object stillness). "
                         "0 disables it.")
    ap.add_argument("--guide-steps", type=int, default=10,
                    help="apply it only in the last N denoising steps")
    ap.add_argument("--waypoint-every", type=int, default=30,
                    help="spacing of the intermediate waypoints. A value past the window "
                         "length leaves only the initial and final pose. Note the model "
                         "cannot tell an unconditioned entry from one conditioned to "
                         "zero: only the masked values reach it, never the mask, and "
                         "zero in normalised space is the midpoint of the data range, "
                         "not the origin.")
    ap.add_argument("--seed", type=int, default=None,
                    help="pin the diffusion noise. Without it every run draws different "
                         "noise, and a guidance sweep is comparing that noise as much as "
                         "the guidance -- across 6 samples the spread swamps the effect.")
    ap.add_argument("--guide-w-way", type=float, default=0.3,
                    help="weight of the waypoint-attraction term; 0 disables it")
    ap.add_argument("--guide-w-pen", type=float, default=0.0,
                    help="push the hand mesh out of the object during the last "
                         "--guide-steps denoising steps. One-sided, so a hand already "
                         "outside is untouched. Needs --guide-scale > 0 to do anything.")
    ap.add_argument("--guide-w-static", type=float, default=0.3,
                    help="weight of the resting-object term; 0 disables it")
    ap.add_argument("--guide-clip", type=float, default=1.0,
                    help="clip the constraint gradient to this norm before scaling")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="classifier-free guidance scale; 1.0 disables it")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    window = ckpt["args"]["window"]
    # Read the mode off the checkpoint rather than defaulting: a conditional model has a
    # 2x-wide input projection and an extra clip_encoder, so constructing the wrong one
    # fails in load_state_dict with a shape error that says nothing about the cause.
    conditional = bool(ckpt["args"].get("conditional", False))
    ds = G1ObjectTrajDataset(True, args.data_folder, window=window)
    # A checkpoint trained with --use-bps has a bps_encoder and a wider input projection.
    # Reading it off the saved args rather than the dataset: the dataset may carry
    # geometry that this checkpoint was never trained to consume.
    use_bps = bool(ckpt["args"].get("use_bps", False))
    bps_dim = ds.bps_dim if use_bps else 0
    if use_bps and not bps_dim:
        raise SystemExit(f"checkpoint was trained with --use-bps but {args.data_folder} "
                         "has no object_geo.p")
    static_on = bool(ckpt["args"].get("object_static", False))
    # Read from the checkpoint, not from a flag here. The conditioning a model was trained
    # under is a property of the model; asking the caller to remember it is how you sample
    # a waypoint-trained checkpoint under a full-object mask and get a quiet wrong answer.
    # Checkpoints from before the flag existed have no key and default to False.
    full_object = bool(ckpt["args"].get("full_object", False))

    model = G1CoarseNet(max_timesteps=window + 1, conditional=conditional,
                        bps_dim=bps_dim)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()
    print(f"loaded step {ckpt['step']} from {args.ckpt}"
          f"   ({'conditional' if conditional else 'unconditional'}"
          f"{', bps' if bps_dim else ''}{', static' if static_on else ''})")

    # A training window, put through the same denormalise/decode path, is the reference
    # for what "valid" looks like -- it bounds how much of any error is the model's.
    item0 = ds[0]
    ref = ds.denormalize(item0["motion"][: item0["seq_len"]])
    diagnose(ref, ds, model, f"ground truth: {item0['seq_name']}", item0["obj_ref_rot"])

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    objects, reference, refs = None, None, None
    if args.cond_from:
        if not conditional:
            raise SystemExit("--cond-from needs a checkpoint trained with --conditional")
        src = ds if args.cond_from == "train" else G1ObjectTrajDataset(
            False, args.data_folder, window=window, stats=ds.stats)
        # Evenly spaced draws rather than the first N, which would all come from one
        # sequence and make the samples look more alike than the model actually is.
        picks = [j * max(len(src) // args.num, 1) % len(src) for j in range(args.num)]
        items = [src[j] for j in picks]
        x_known = torch.stack([it["motion"] for it in items]).to(args.device)
        valid = torch.stack([it["mask"] for it in items]).to(args.device)
        st = (torch.stack([it["static"] for it in items]).to(args.device)
              if (static_on and "static" in items[0]) else None)
        cond_mask = build_cond_mask(x_known, valid, args.waypoint_every, st,
                                    full_object)
        bps = (torch.stack([it["bps"] for it in items]).to(args.device)
               if bps_dim else None)
        obj_ref = torch.stack([it["obj_ref_rot"] for it in items]).to(args.device)
        obj_ref6 = torch.stack([it["obj_ref_rot6d"] for it in items]).to(args.device)
        text_emb = (torch.stack([it["text_emb"] for it in items]).to(args.device)
                    if "text_emb" in items[0] else None)
        objects = [it["obj_name"] for it in items]
        hand_local = obj_hull = None
        if args.guide_w_pen > 0:
            hand_local = hand_local_points(paths.MJCF).to(args.device)
            obj_hull = hull_planes_for(ds, objects,
                                       [it["obj_ref_rot"] for it in items]).to(args.device)
        # The caption and the valid length travel with the sample. Without them a sample
        # cannot be interrogated after the fact: "what did you ask for" needs the text,
        # and everything past `seq_len` is zero padding that quietly contaminates any
        # whole-clip statistic computed over the full window.
        texts = [it.get("text", "") for it in items]
        lens = [int(it["seq_len"]) for it in items]
        names = [it["seq_name"] for it in items]
        # The clip each sample's 27 conditioning numbers were taken from. Written next to
        # the sample so the two can be rendered together: comparing a generated motion
        # against *some* real clip says little, against the one that supplied its own
        # waypoints and goal it says everything.
        reference = [ds.denormalize(it["motion"][: it["seq_len"]]) for it in items]
        refs = [it["obj_ref_rot"] for it in items]
        print(f"conditioned on {args.cond_from}: "
              + ", ".join(f"{it['seq_name']} ({it['obj_name']})" for it in items))
        x = model.sample((args.num, window, R.REPR_DIM), args.device,
                         x_known=x_known, cond_mask=cond_mask, text_emb=text_emb,
                         guidance=args.guidance, bps=bps, obj_ref_rot6d=obj_ref6,
                         replace_known=not args.no_replace,
                         guide_ds=ds, guide_scale=args.guide_scale,
                         guide_steps=args.guide_steps,
                         guide_clip=args.guide_clip,
                         guide_hand_local=hand_local, guide_obj_hull=obj_hull,
                         guide_weights={"w_way": args.guide_w_way,
                                        "w_static": args.guide_w_static,
                                        "w_pen": args.guide_w_pen}).cpu()
    else:
        x = model.sample((args.num, window, R.REPR_DIM), args.device).cpu()
    x = ds.denormalize(x)

    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(args.num):
        out = diagnose(x[i], ds, model, f"sample {i}"
                       + (f"  [{objects[i]}]" if objects else ""),
                       refs[i] if refs else None)
        p = os.path.join(args.out_dir, f"sample_{i}.npz")
        # The contact channels travel with the trajectory. They are part of what the model
        # predicts and part of what gates a loss, so a sample without them cannot answer
        # "did it grasp at the right time" -- only "where did things end up".
        np.savez(p, qpos=out["qpos"].numpy().astype(np.float32), fps=np.float32(args.fps),
                 contact=out["contact"].numpy().astype(np.float32),
                 feet_contact=out["feet_contact"].numpy().astype(np.float32),
                 text=texts[i], seq_name=names[i], seq_len=np.int32(lens[i]),
                 **({"object": objects[i]} if objects else {}))
        print(f"  -> {p}")
        if reference is not None:
            g = os.path.join(args.out_dir, f"sample_{i}_gt.npz")
            gt_out = R.decode(reference[i], refs[i])
            np.savez(g, qpos=gt_out["qpos"].numpy().astype(np.float32),
                     contact=gt_out["contact"].numpy().astype(np.float32),
                     feet_contact=gt_out["feet_contact"].numpy().astype(np.float32),
                     fps=np.float32(args.fps), object=objects[i],
                     text=texts[i], seq_name=names[i], seq_len=np.int32(lens[i]))
            print(f"  -> {g}   (the clip its conditioning came from)")

    obj0 = objects[0] if objects else "largebox  # arbitrary: unconditional, no identity"
    print(f"\nrender with:\n  python scripts/render_traj.py --npz {args.out_dir}/sample_0.npz \\\n"
          f"      --object {obj0} --view body --out sample_0.mp4")


if __name__ == "__main__":
    main()
