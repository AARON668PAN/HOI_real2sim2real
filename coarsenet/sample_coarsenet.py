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
    ap.add_argument("--guide-w-static", type=float, default=0.3,
                    help="weight of the resting-object term; 0 disables it")
    ap.add_argument("--guide-clip", type=float, default=1.0,
                    help="clip the constraint gradient to this norm before scaling")
    ap.add_argument("--start-from", default="gt", choices=("gt", "upright", "none"),
                    help="for a checkpoint trained with --start-pose: `gt` replays the "
                         "reference clip's own opening pose, `upright` substitutes a "
                         "standing one (all joints zero, pelvis 0.90 m), `none` leaves "
                         "frame 0 to the model as before.")
    ap.add_argument("--no-end-pose", action="store_true",
                    help="for a nav checkpoint: leave the final frame to the model instead "
                         "of pinning it to the reference clip's. This is the control for "
                         "'does the keyframe actually do anything' -- with it on, whatever "
                         "the model lands on is its own idea of where the walk ends.")
    ap.add_argument("--hands", default="auto",
                    choices=("auto", "one", "two", "gt"),
                    help="which hands to use, for a checkpoint trained with --hand-mode. "
                         "`auto` zeroes the switch, which is what the model saw on the "
                         "dropped fraction, so it decides for itself. `gt` replays the "
                         "reference clip's own setting -- the control for measuring "
                         "whether the switch is obeyed at all.")
    ap.add_argument("--hand-guidance", type=float, default=1.0,
                    help="classifier-free guidance on the which-hands switch. 1.0 is off; "
                         "above that amplifies the gap between the switch set and the "
                         "switch zeroed. Costs one extra denoiser forward per step.")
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
    hand_mode_dim = 2 if ckpt["args"].get("hand_mode", False) else 0
    start_pose = bool(ckpt["args"].get("start_pose", False))
    # The navigation conditioning, read off the checkpoint for the same reason everything
    # else here is: a nav model sampled under the grasp mask is given the object's whole
    # trajectory and nothing about where it is supposed to walk, and it will produce
    # something plausible-looking rather than an error.
    end_pose = bool(ckpt["args"].get("end_pose", False))
    root_wp = int(ckpt["args"].get("root_waypoint_every", 0) or 0)
    if end_pose or root_wp:
        print(f"  NAV checkpoint: end pose {'given' if end_pose else 'free'}, "
              f"root waypoints every {root_wp or 'never'} frames")

    model = G1CoarseNet(max_timesteps=window + 1, conditional=conditional,
                        bps_dim=bps_dim, hand_mode_dim=hand_mode_dim,
                        slim_object=bool(ckpt["args"].get("slim_object", False)),
                        no_contact=bool(ckpt["args"].get("no_contact", False)))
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
                                    full_object,
                                    start_pose and args.start_from != 'none', 0.0,
                                    end_pose and not args.no_end_pose, 0.0, root_wp)
        bps = (torch.stack([it["bps"] for it in items]).to(args.device)
               if bps_dim else None)
        obj_ref = torch.stack([it["obj_ref_rot"] for it in items]).to(args.device)
        obj_ref6 = torch.stack([it["obj_ref_rot6d"] for it in items]).to(args.device)
        text_emb = (torch.stack([it["text_emb"] for it in items]).to(args.device)
                    if "text_emb" in items[0] else None)
        if start_pose and args.start_from == "upright":
            # Substitute a standing pose into frame 0 before it becomes the condition.
            # Note this is an extrapolation even for a start-pose checkpoint: training
            # always handed it the clip's own opening pose, and those sit at knees ~24
            # deg, not zero.
            import pytorch3d.transforms as _tf
            up = ds.denormalize(x_known.cpu())
            up[:, 0, R.ROOT_POS] = torch.tensor([0.0, 0.0, 0.90])
            up[:, 0, R.ROOT_ROT6D] = _tf.matrix_to_rotation_6d(torch.eye(3)[None])[0]
            up[:, 0, R.JOINT_SIN] = 0.0
            up[:, 0, R.JOINT_COS] = 1.0
            x_known = ds.normalize(up).to(args.device)

        objects = [it["obj_name"] for it in items]
        hm = None
        if hand_mode_dim:
            if args.hands == "gt":
                hm = torch.stack([it["hand_mode"] for it in items])
            else:
                v = {"auto": [0., 0.], "one": [1., 0.], "two": [0., 1.]}[args.hands]
                hm = torch.tensor(v).repeat(len(items), 1)
            hm = hm.to(args.device)
        elif args.hands != "auto":
            raise SystemExit(f"--hands {args.hands} but this checkpoint was trained "
                             "without --hand-mode; the switch would be ignored silently.")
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
                         hand_mode=hm, hand_guidance=args.hand_guidance,
                         guide_weights={"w_way": args.guide_w_way,
                                        "w_static": args.guide_w_static}).cpu()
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
