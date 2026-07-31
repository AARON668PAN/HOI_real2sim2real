"""Still frames for the weekly report: robot + its optimisation targets + object samples.

One figure that shows all three things the retargeting objective actually sees, which is
otherwise spread across render_targets.py (targets vs actual) and render_samples.py
(object samples):

    green   target      -- human joint position, scaled and floor-aligned exactly as
                           retarget_motion computes it (real pipeline, not an estimate)
    red     actual      -- the robot's link position from the solved qpos
    white   residual    -- line between the pair; length is the per-joint error
    yellow  object      -- the object surface samples that form the interaction mesh

    python scripts/render_report_figure.py --object largebox --seq sub3_largebox_003 \
        --npz <retargeted>.npz --out fig.png --frames 0.25 0.5 0.75

Writes one PNG per requested frame plus a horizontal strip of all of them.
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
sys.path[:0] = [PKG, os.path.join(PKG, "src"), os.path.join(ROOT, "scripts")]

VIEWS = {"body": (3.2, -14.0, 135.0), "hands": (1.5, -8.0, 120.0),
         "wide": (4.0, -16.0, 140.0)}


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def add_sphere(scn, pos, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]),
                        np.asarray(pos, np.float64), np.eye(3).flatten(),
                        np.array(rgba, np.float32))
    scn.ngeom += 1


def add_line(scn, a, b, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r,
                         np.asarray(a, np.float64), np.asarray(b, np.float64))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True, help="PNG path; frame index is appended")
    ap.add_argument("--frames", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                    help="fractions through the sequence")
    ap.add_argument("--view", default="body", choices=sorted(VIEWS))
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=760)
    ap.add_argument("--sample-count", type=int, default=300,
                    help="object samples to draw; match task_config.object_sample_count")
    ap.add_argument("--no-legend", action="store_true")
    args = ap.parse_args()
    args.npz = os.path.abspath(args.npz)
    args.out = os.path.abspath(args.out)

    from types import SimpleNamespace
    from config_types.robot import RobotConfig
    from config_types.retargeter import RetargeterConfig
    from config_types.data_type import MotionDataConfig
    from examples.robot_retarget import build_retargeter_kwargs_from_config, create_task_constants
    from interaction_mesh_retargeter import InteractionMeshRetargeter
    from render_targets import build_targets

    os.chdir(PKG)
    robot_cfg = RobotConfig(robot_type="hu_d04")
    motion_cfg = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    task_cfg = SimpleNamespace(object_name=args.object, object_dir=None)
    constants = create_task_constants(robot_cfg, motion_cfg, task_cfg, "object_interaction")
    kwargs = build_retargeter_kwargs_from_config(
        RetargeterConfig(), constants, os.path.join(PKG, f"models/{args.object}/{args.object}.urdf"),
        "object_interaction")
    rt = InteractionMeshRetargeter(**kwargs)
    targets, keys, scale = build_targets(args.seq, args.object, rt)

    # The object samples the interaction mesh is actually built from: same function, same
    # seed, same count as load_object_data uses, in the object's raw local frame.
    obj_mesh = trimesh.load(os.path.join(PKG, f"models/{args.object}/{args.object}.obj"),
                            force="mesh")
    samples, _ = trimesh.sample.sample_surface_even(obj_mesh, args.sample_count, seed=42)
    samples = np.asarray(samples)

    model = rt.robot_model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=4000)

    body_ids = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
                for k, link in rt.laplacian_match_links.items()}
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{args.object}_link")

    qpos = np.load(args.npz)["qpos"]
    n = min(len(qpos), len(targets))
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.elevation, cam.azimuth = VIEWS[args.view]

    hand_keys = {"L_Wrist", "R_Wrist"}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    made = []
    for frac in args.frames:
        t = min(int(n * frac), n - 1)
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)

        if args.view == "hands":
            pts = [data.xpos[body_ids[k]] for k in hand_keys if k in body_ids]
            cam.lookat[:] = np.mean(pts, axis=0) if pts else data.qpos[:3]
        else:
            cam.lookat[:] = data.qpos[:3]

        renderer.update_scene(data, camera=cam)
        scn = renderer.scene

        # object samples, carried by the object's current world pose
        R_obj = data.xmat[obj_body].reshape(3, 3)
        p_obj = data.xpos[obj_body]
        for s in samples:
            add_sphere(scn, R_obj @ s + p_obj, 0.007, (0.98, 0.85, 0.10, 1.0))

        resid = {}
        for i, key in enumerate(keys):
            if key not in body_ids:
                continue
            actual, target = data.xpos[body_ids[key]], targets[t, i]
            resid[key] = np.linalg.norm(actual - target)
            big = key in hand_keys
            add_sphere(scn, target, 0.024 if big else 0.015, (0.20, 0.92, 0.35, 1.0))
            add_sphere(scn, actual, 0.024 if big else 0.015, (0.95, 0.18, 0.18, 1.0))
            add_line(scn, target, actual, 0.006 if big else 0.004, (1.0, 1.0, 1.0, 0.85))

        im = Image.fromarray(renderer.render())
        if not args.no_legend:
            dr = ImageDraw.Draw(im, "RGBA")
            f = font(max(14, im.width // 52))
            lines = [
                (f"{args.object} / {args.seq}   frame {t}/{n}", (255, 255, 255)),
                ("● target  (human joint, scaled)", (60, 235, 90)),
                ("● actual  (robot link, solved qpos)", (245, 60, 60)),
                (f"● object samples ({len(samples)})", (250, 217, 26)),
                (f"L_Wrist {resid.get('L_Wrist', float('nan'))*100:.1f} cm   "
                 f"R_Wrist {resid.get('R_Wrist', float('nan'))*100:.1f} cm", (255, 255, 255)),
            ]
            y = 8
            for text, col in lines:
                box = dr.textbbox((0, 0), text, font=f)
                dr.rectangle((8, y, 16 + box[2] - box[0], y + box[3] - box[1] + 10),
                             fill=(0, 0, 0, 165))
                dr.text((12, y + 3), text, font=f, fill=col)
                y += box[3] - box[1] + 13
        p = f"{os.path.splitext(args.out)[0]}_f{t}.png"
        im.save(p)
        made.append((p, np.asarray(im)))
        print(f"  frame {t}: L_Wrist {resid.get('L_Wrist', float('nan'))*100:.2f} cm  "
              f"R_Wrist {resid.get('R_Wrist', float('nan'))*100:.2f} cm  -> {p}")

    if len(made) > 1:
        strip = np.hstack([a for _, a in made])
        sp = f"{os.path.splitext(args.out)[0]}_strip.png"
        imageio.imwrite(sp, strip)
        print(f"  strip -> {sp}")


if __name__ == "__main__":
    main()
