"""Render the retargeter's own optimization targets next to the solved robot pose.

Every retargeting run matches 15 robot link positions against 15 human joint positions
(the JOINTS_MAPPING for this robot/data-format pair) via Laplacian shape-matching. Which
of those 15 correspondences is failing has so far only been a table of numbers -- this
draws both sides on top of the actual MuJoCo scene so the gap is visible frame by frame:

  green sphere   the TARGET -- human joint position, scaled and floor-aligned exactly the
                 way retarget_motion computes it (reuses calculate_scale_factor and
                 preprocess_motion_data from the real pipeline, not an approximation).
  red sphere     the ACTUAL robot link position, read from the solved qpos already on
                 disk via MuJoCo forward kinematics.
  white line     connects each pair. Length is the per-joint residual; a long line at,
                 say, R_Wrist and short ones everywhere else says the problem is local to
                 that joint. Long lines everywhere says the mismatch is torso-wide.

This is diagnostic, not a metric -- read scripts/traj_metrics.py / vertex_err-style
scripts for the numbers this makes visible.

    python scripts/render_targets.py --npz <retargeted>.npz --object floorlamp \
        --seq sub10_floorlamp_000 --out targets.mp4

    # zoom on the grip instead of the whole body
    python scripts/render_targets.py --npz ... --object floorlamp --seq ... \
        --view hands --out targets_hands.mp4
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src")]

VIEWS = {  # distance, elevation, azimuth
    "body": (3.4, -14.0, 135.0),
    "feet": (1.5, -12.0, 150.0),
    "hands": (1.6, -10.0, 120.0),
}

_FONT = None


def font(size):
    global _FONT
    if _FONT is None or _FONT.size != size:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            if os.path.exists(p):
                _FONT = ImageFont.truetype(p, size)
                return _FONT
        _FONT = ImageFont.load_default()
    return _FONT


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        np.asarray(pos, np.float64), np.eye(3).flatten(),
                        np.array(rgba, np.float32))
    scn.ngeom += 1


def add_line(scn, a, b, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.asarray(a, np.float64), np.asarray(b, np.float64))
    scn.ngeom += 1


def build_targets(task_name, object_name, retargeter, corpus="omomo", window=None):
    """Human joint targets in world frame, scaled and floor-aligned exactly like
    retarget_motion sees them -- reusing the real loading/preprocessing functions rather
    than re-deriving scale or floor height.

    `corpus` is here because this used to read `data/omomo_source/<task>.pt` unconditionally,
    which is the only reason post-IK never ran on GRAB or ParaHome: those corpora have no
    decoded .pt, they are loaded from SMPL-X and Xsens by `retarget_tasks.load_grab` /
    `load_parahome`. Those loaders already return exactly what is needed, so the fix is to
    call them rather than to invent a second pipeline -- and calling them is what keeps the
    scale and the floor alignment identical to the solve being corrected.
    """
    from config_types.robot import RobotConfig
    from config_types.data_type import MotionDataConfig
    from utils import calculate_scale_factor, load_intermimic_data, preprocess_motion_data

    robot_cfg = RobotConfig(robot_type="hu_d04")

    if corpus == "omomo":
        motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
        pt_path = os.path.join(ROOT, "data/omomo_source", f"{task_name}.pt")
        human_joints, object_poses = load_intermimic_data(pt_path)
        smpl_scale = calculate_scale_factor(task_name, robot_cfg.ROBOT_HEIGHT)
        result = preprocess_motion_data(
            human_joints, retargeter, motion_cfg.toe_names, scale=smpl_scale,
            object_poses=object_poses)
        human_joints = result[0]
        obj_out = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    else:
        import sys as _sys
        _sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import retarget_tasks as _rt
        fmt = "parahome" if corpus == "parahome" else "smplx"
        motion_cfg = MotionDataConfig(data_format=fmt, robot_type="hu_d04")
        assert "L_Foot" in retargeter.demo_joints, (
            "retargeter was built with the wrong data_format for this corpus -- "
            "preprocess_scene indexes toe names into demo_joints")
        if corpus == "grab":
            human_joints, object_poses, smpl_scale = _rt.load_grab(
                task_name, robot_cfg.ROBOT_HEIGHT)
        else:
            loader = _rt.load_parahome_smplx if os.path.exists(
                os.path.join(ROOT, "data/raw/parahome/smplx_seq", task_name,
                             "smplx_pose.pkl")) else _rt.load_parahome
            human_joints, object_poses, smpl_scale = loader(
                task_name, object_name, window, robot_cfg.ROBOT_HEIGHT)[:3]
        # preprocess_scene, not preprocess_motion_data: the solve these targets are compared
        # against used the former for these two corpora, and the two put the floor in
        # different places. Using the other one would offset every target by that gap.
        human_joints, obj_out = _rt.preprocess_scene(
            human_joints, object_poses, retargeter.demo_joints, motion_cfg.toe_names,
            smpl_scale)

    # `obj_out` is in the SAME frame as the targets. A caller correcting an AUGMENTED
    # trajectory needs it: the targets are world-frame, so they know nothing about an object
    # that has been lifted or spun on the robot's side, and re-expressing them through the
    # object is only possible against this pose.
    mapped_idx = retargeter.smplh_mapped_joint_indices  # rows -> laplacian_match_links keys
    keys = list(retargeter.laplacian_match_links.keys())
    return human_joints[:, mapped_idx], keys, smpl_scale, obj_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--seq", required=True, help="task name, e.g. sub10_floorlamp_000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="body", choices=sorted(VIEWS))
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=560)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--anchor-base", action="store_true",
                    help="shift all targets by (robot base - Pelvis target) at frame 0, "
                         "in case the two loading paths disagree on floor height by a "
                         "constant offset. Off by default -- an offset would show as *every* "
                         "line the same length, which is visually distinct from the "
                         "per-joint question this is for.")
    args = ap.parse_args()

    from types import SimpleNamespace
    from config_types.robot import RobotConfig
    from config_types.retargeter import RetargeterConfig
    from config_types.data_type import MotionDataConfig, DEMO_JOINTS_REGISTRY
    from examples.robot_retarget import build_retargeter_kwargs_from_config, create_task_constants
    from interaction_mesh_retargeter import InteractionMeshRetargeter

    # Resolve user-facing paths to absolute BEFORE chdir: model paths inside the
    # retargeter and demo_data/height_dict.pkl are resolved relative to cwd, so this
    # script runs from PKG like every other script here -- but --npz/--out should still
    # work as paths relative to wherever the user invoked it from.
    args.npz = os.path.abspath(args.npz)
    args.out = os.path.abspath(args.out)
    os.chdir(PKG)

    robot_cfg = RobotConfig(robot_type="hu_d04")
    motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=args.object, object_dir=None)
    constants = create_task_constants(
        robot_config=robot_cfg, motion_data_config=motion_cfg,
        task_config=task_cfg, task_type="object_interaction",
    )
    object_urdf = os.path.join(PKG, f"models/{args.object}/{args.object}.urdf")
    kwargs = build_retargeter_kwargs_from_config(
        RetargeterConfig(), constants, object_urdf, "object_interaction"
    )
    retargeter = InteractionMeshRetargeter(**kwargs)

    targets, keys, scale = build_targets(args.seq, args.object, retargeter)
    print(f"scale factor for {args.seq}: {scale:.4f} (from demo_data/height_dict.pkl)")

    model = retargeter.robot_model  # already the *_w_<object>.xml scene, built above
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=4000)

    # Which hand is gripping: whichever hand's TARGET sits closer to the object mesh.
    # Not the same as which hand has the smaller residual -- a non-gripping hand has an
    # easy target (nowhere near the object) and so tends to track it closely, which
    # reads as "doing well" if misread as "close to the object".
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{args.object}_link")
    obj_verts = []
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_bodyid[g] == obj_body:
            mi = model.geom_dataid[g]
            a, nvert = model.mesh_vertadr[mi], model.mesh_vertnum[mi]
            obj_verts.append((g, model.mesh_vert[a:a + nvert].astype(float)))

    body_ids = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
               for k, link in retargeter.laplacian_match_links.items()}

    qpos = np.load(args.npz)["qpos"]
    n = min(len(qpos), len(targets))

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = VIEWS[args.view]

    offset = np.zeros(3)
    if args.anchor_base:
        data.qpos[:] = qpos[0]
        mujoco.mj_forward(model, data)
        base_actual = data.xpos[body_ids["Pelvis"]]
        offset = base_actual - targets[0, keys.index("Pelvis")]
        print(f"anchor offset (base - Pelvis target @ frame 0): {offset}")

    hand_keys = {"L_Wrist", "R_Wrist"}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with imageio.get_writer(args.out, fps=30.0 / args.every, macro_block_size=1) as w:
        for t in range(0, n, args.every):
            data.qpos[:] = qpos[t]
            mujoco.mj_forward(model, data)

            if args.view == "hands":
                pts = [data.xpos[body_ids[k]] for k in hand_keys if k in body_ids]
                cam.lookat[:] = np.mean(pts, axis=0) if pts else data.qpos[:3]
            elif args.view == "feet":
                pts = [data.xpos[body_ids[k]] for k in ("L_Toe", "R_Toe") if k in body_ids]
                cam.lookat[:] = np.mean(pts, axis=0) if pts else data.qpos[:3]
            else:
                cam.lookat[:] = data.qpos[:3]

            renderer.update_scene(data, camera=cam)
            scn = renderer.scene

            ov = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                            for g, v in obj_verts]) if obj_verts else None
            grip_dist = {}
            if ov is not None:
                for hk in ("L_Wrist", "R_Wrist"):
                    if hk in keys:
                        tgt = targets[t, keys.index(hk)] + offset
                        grip_dist[hk] = float(np.linalg.norm(ov - tgt, axis=1).min())
            grip = min(grip_dist, key=grip_dist.get) if grip_dist else "?"

            resid = {}
            for i, key in enumerate(keys):
                if key not in body_ids:
                    continue
                actual = data.xpos[body_ids[key]]
                target = targets[t, i] + offset
                d = np.linalg.norm(actual - target)
                resid[key] = d
                big = key in hand_keys
                add_sphere(scn, target, 0.022 if big else 0.014, (0.25, 0.9, 0.35, 1.0))
                add_sphere(scn, actual, 0.022 if big else 0.014, (0.95, 0.2, 0.2, 1.0))
                heat = min(d / 0.15, 1.0)  # red-hot by 15 cm
                add_line(scn, target, actual, 0.006 if big else 0.004,
                         (1.0, 1.0 - 0.7 * heat, 1.0 - heat, 0.9))

            img = renderer.render()
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im, "RGBA")
            f = font(max(13, im.width // 48))
            lines = [f"frame {t}", f"grip hand (target near object) = {grip}"] + [
                f"{k}: resid {resid.get(k, float('nan'))*100:5.1f}cm  "
                f"target->obj {grip_dist.get(k, float('nan'))*100:5.1f}cm"
                for k in ("L_Wrist", "R_Wrist")] + [f"Pelvis: resid {resid.get('Pelvis', float('nan'))*100:5.1f}cm"]
            y = 6
            for text in lines:
                box = dr.textbbox((0, 0), text, font=f)
                dr.rectangle((6, y, 12 + box[2] - box[0], y + box[3] - box[1] + 8),
                            fill=(0, 0, 0, 150))
                dr.text((9, y + 2), text, font=f, fill=(255, 255, 255))
                y += box[3] - box[1] + 10
            w.append_data(np.asarray(im))

    print(f"{len(range(0, n, args.every))} frames -> {args.out}")
    print("green = target (human joint, scaled+floor-aligned)  red = actual robot link  "
          "line = residual, whiter/redder as it grows")


if __name__ == "__main__":
    main()
