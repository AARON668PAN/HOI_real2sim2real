"""Two contact markers only — no SMPL.

  red    hand: robot `hand_contact` (the body IK drives)
  green  box:  that same IK target, snapped onto the box surface

    cd HOID && DISPLAY=:1 MUJOCO_GL=glfw python draft_scripts/vis_contact.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOID = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOID))

from retargeting.configs import MotionDataConfig  # noqa: E402
from retargeting.configs.data_type import SMPLH_DEMO_JOINTS  # noqa: E402
from retargeting.configs.limits import gentle_robot_config  # noqa: E402
from retargeting.utils.hand_ik import aabb_outward, human_wrist_world  # noqa: E402
from retargeting.pipeline import (  # noqa: E402
    convert_object_poses_to_mujoco_order,
    create_task_constants,
    load_motion_data,
)

OUT = HOID / "experiments/drafts/omomo_retarget"
OMOMO = HOID / "data/raw/omomo"
XML = HOID / "retargeting/models/hu_d04/hu_d04_31dof_w_largebox.xml"
STILL = OUT / "_stills"
CLIPS = (
    ("sub10_largebox_100", "lift40hj", 200.0),
    ("sub3_largebox_017", "lift40hj", 140.0),
)

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 16)
except OSError:
    FONT = ImageFont.load_default()


def stamp(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    w = 10 + max(int(dr.textlength(t, font=FONT)) for t in lines) + 10
    dr.rectangle((4, 4, w, 10 + 18 * len(lines)), fill=(0, 0, 0))
    for i, t in enumerate(lines):
        dr.text((10, 8 + 18 * i), t, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def add_sphere(scn, pos, rgba, radius):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        np.asarray(pos, dtype=float),
        np.eye(3).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    g.emission = 1.0
    scn.ngeom += 1


def add_line(scn, a, b, rgba, radius=0.006):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_connector(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
        np.asarray(a, dtype=float), np.asarray(b, dtype=float),
    )
    g.rgba[:] = rgba
    g.emission = 1.0
    scn.ngeom += 1


def demo_object_mujoco(seq: str) -> np.ndarray:
    rc = gentle_robot_config(root_floor=0.75, object_name="largebox",
                             posture=True, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    tcg = SimpleNamespace(object_name="largebox", object_dir=None,
                          object_sample_count=300, ground_range=1.0, ground_size=10)
    c = create_task_constants(rc, mc, tcg, "object_interaction")
    human, obj, scale = load_motion_data(
        "object_interaction", "smplh", OMOMO, seq, c, mc)
    toes = [SMPLH_DEMO_JOINTS.index(n) for n in mc.toe_names]
    z_min = float(human[:, toes, 2].min())
    if z_min >= 0.1:
        z_min -= 0.1
    obj = np.asarray(obj, dtype=float).copy()
    obj[:, -3:-1] *= scale
    z0 = float(obj[0, -1])
    obj[:, -1] = z0 + (obj[:, -1] - z0) * scale
    return convert_object_poses_to_mujoco_order(obj)


def fade_for_markers(model):
    """Hands and box go translucent so the two balls sit on top."""
    for g in range(model.ngeom):
        bid = int(model.geom_bodyid[g])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "wrist_roll" in bname or "hand_contact" in bname or "hand_manip" in bname:
            model.geom_rgba[g, 3] = 0.12
        if gname == "largebox":
            model.geom_rgba[g] = (0.55, 0.70, 0.88, 0.22)


def mesh_verts(model, gid):
    mid = int(model.geom_dataid[gid])
    if mid < 0:
        return None
    v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    return np.asarray(model.mesh_vert[v0:v0 + nv], dtype=float)


def on_box_surface(data, gid, verts, lo, hi, world_pt):
    """Nearest box-mesh vertex to `world_pt`, nudged 2 cm outward."""
    R = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    t = np.asarray(data.geom_xpos[gid], dtype=float)
    local = R.T @ (np.asarray(world_pt, dtype=float) - t)
    d2 = np.einsum("ij,ij->i", verts - local, verts - local)
    p_local = verts[int(np.argmin(d2))]
    n_local = aabb_outward(lo, hi, p_local)
    p = t + R @ p_local
    n = R @ n_local
    return p + 0.012 * n


def render_clip(seq, tag, azim):
    packed = np.load(OUT / f"{seq}__{tag}.npz")
    qpos = packed["qpos"]
    human = packed["human_joints"]
    demo = demo_object_mujoco(seq)
    T = min(len(qpos), len(human), len(demo))
    m = mujoco.MjModel.from_xml_path(str(XML))
    fade_for_markers(m)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 640, max_geom=4000)
    hid = {
        "L_Wrist": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_hand_contact"),
        "R_Wrist": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_hand_contact"),
    }
    box_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "largebox")
    verts = mesh_verts(m, box_gid)
    lo, hi = verts.min(0), verts.max(0)
    cam = mujoco.MjvCamera()
    mp4 = OUT / f"render_{seq.split('_')[-1]}_{tag}_contact.mp4"
    w = imageio.get_writer(str(mp4), fps=30, codec="libx264",
                           output_params=["-crf", "22", "-pix_fmt", "yuv420p"])
    look = None
    stills = (0, 20, 40) if "100" in seq else (40, 80, 120)
    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        pts = []
        pairs = []
        for key in ("L_Wrist", "R_Wrist"):
            hand = np.asarray(d.xpos[hid[key]], dtype=float)
            tgt = human_wrist_world(human[t], SMPLH_DEMO_JOINTS, demo[t], qpos[t, -7:], key)
            box_pt = on_box_surface(d, box_gid, verts, lo, hi, tgt)
            pts.extend([hand, box_pt])
            pairs.append((key[0], hand, box_pt))
        mid = np.mean(pts, axis=0)
        look = mid if look is None else look + 0.15 * (mid - look)
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = 1.05, azim, -22.0
        r.update_scene(d, camera=cam)
        scn = r.scene
        line = [
            f"{seq}  {tag}  f{t:03d}",
            "RED  = hand contact     GREEN = box contact",
        ]
        for side, hand, box_pt in pairs:
            add_sphere(scn, hand, (1.0, 0.05, 0.05, 1.0), 0.030)
            add_sphere(scn, box_pt, (0.05, 1.0, 0.10, 1.0), 0.030)
            add_line(scn, hand, box_pt, (1.0, 1.0, 0.2, 1.0), 0.005)
            line.append(f"{side}  hand<->box  {np.linalg.norm(hand - box_pt)*100:4.1f} cm")
        frame = stamp(r.render(), line)
        w.append_data(frame)
        if t in stills:
            imageio.imwrite(STILL / f"contact_{seq.split('_')[-1]}_{tag}_f{t:03d}.png", frame)
    w.close()
    r.close()
    print(mp4.name, "ok", T, flush=True)


if __name__ == "__main__":
    STILL.mkdir(exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for seq, tag, azim in CLIPS:
        if only and only not in seq:
            continue
        render_clip(seq, tag, azim)
