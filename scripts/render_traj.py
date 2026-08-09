"""Render retargeted trajectories to mp4 -- one panel per input, side by side.

This replaced an earlier single-trajectory, single-angle renderer. Comparing
configurations is the whole point of most renders here, and the questions that keep
coming up are all local: does a foot go under the floor, does the hand reach the object,
does the ankle chatter. So:

* `--npz` repeats. Panels are stacked horizontally and share a frame index, which is
  what makes a before/after readable at all.
* `--view feet|hands|body` reframes the camera on the part being judged. A 3.5 m
  whole-body shot cannot show a 1.5 cm penetration.
* `--foot-markers` draws the six foot contact frames the retargeter constrains, red
  once one dips below the floor, and prints the deepest value per frame. The number and
  the picture then come from the same source, so a claim about penetration is checkable.

    # one object, whole body
    python scripts/render_traj.py --npz a.npz --object largebox --out a.mp4

    # before/after on the feet, labelled
    python scripts/render_traj.py --npz old.npz --npz new.npz --object largebox \
        --label "default" --label "floor bound" --view feet --foot-markers --out cmp.mp4

Playback is kinematic: `data.qpos[:] = qpos[t]` then `mj_forward`. No physics is
stepped, because the retargeter's output is a reference, not a simulated rollout.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import aim_head as ah   # CAM_LINK / CAM_OFFSET -- one definition of the camera mount

CAM_NAME = "d435_view"


def with_head_camera(mjcf):
    """Write a sibling XML with a real camera bolted to the head, and return its path.

    A body-fixed camera rather than MuJoCo's free camera, because the free camera cannot
    express roll and its azimuth degenerates as the optical axis nears vertical -- see
    `aim_head.mujoco_camera_quat`. The copy goes next to the original so every relative
    asset path in it still resolves.
    """
    with open(mjcf) as f:
        xml = f.read()
    anchor = f'<body name="{ah.CAM_LINK}"'
    i = xml.index(anchor)
    j = xml.index(">", i) + 1
    w, x, y, z = ah.mujoco_camera_quat()
    fovy = 2 * np.degrees(np.arctan(ah.CY / ah.FY))
    cam = (f'\n<camera name="{CAM_NAME}" pos="{ah.CAM_OFFSET[0]:.6f} '
           f'{ah.CAM_OFFSET[1]:.6f} {ah.CAM_OFFSET[2]:.6f}" '
           f'quat="{w:.8f} {x:.8f} {y:.8f} {z:.8f}" fovy="{fovy:.4f}" />')
    out = mjcf.replace(".xml", f"_{CAM_NAME}.xml")
    with open(out, "w") as f:
        f.write(xml[:j] + cam + xml[j:])
    return out

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOOT_CONTACTS = [f"{s}_foot_contact_{p}" for s in ("left", "right")
                 for p in ("heel", "center", "tip")]
HAND_CONTACTS = ["left_hand_contact", "right_hand_contact"]

VIEWS = {
    # view: (distance, elevation, azimuth)
    "body": (3.4, -14.0, 135.0),
    "feet": (1.5, -12.0, 150.0),
    "hands": (1.6, -10.0, 120.0),
    # First person, through the head camera. Its numbers are placeholders -- azimuth and
    # elevation are recomputed per frame from the head's own optical axis.
    "cam": (1.0, 0.0, 0.0),
    # Pinned to the clip's own first frame instead of following the pelvis. The tracking
    # views hide exactly what object augmentation changes: the robot follows the object by
    # about 80%, so a camera locked to the robot cancels most of the displacement out.
    "fixed": (3.2, -10.0, 135.0),
    # Near-overhead, pinned like `fixed`. Bearing -- where the object sits relative to the
    # way the robot faces -- is an angle in the ground plane, and no side view shows it.
    "top": (2.8, -72.0, 135.0),
    # The robot's OWN frame, from above: the camera rides its root position and heading, so
    # the robot sits still in the picture and the object moves around it. This is the frame
    # the network is trained in -- `dataset.canonicalize_qpos` centres and yaw-aligns every
    # window on its first frame -- so it is the only view in which "did the object's bearing
    # change" is a question you can answer by looking.
    "ego": (2.6, -68.0, 0.0),
}

# From the robot's real intrinsics (fx = fy = 625.23, 640x480), so `--view cam` renders the
# actual image the d435 would return: vertical 2*atan(240/625.23) = 42.00 deg, and 4:3 gives
# the horizontal 54.21 automatically. The mount -- including its 30 deg downward pre-tilt --
# comes from aim_head, one definition shared with the aiming solver.
CAM_FOVY = 2 * np.degrees(np.arctan(ah.CY / ah.FY))

# The floor constraint is `Jz·dq >= z_floor - tolerance`, so a sole frame is allowed to
# sit up to one tolerance low. Colouring anything below zero red would flag the
# constraint's own slack as a failure; only a violation past it is red.
FOOT_LOCK_TOL = 5e-3

_FONT = None


def marker_rgba(z):
    if z >= -1e-4:
        return (0.25, 0.90, 0.35, 1.0)                 # on or above the floor
    if z >= -(FOOT_LOCK_TOL + 1e-3):
        return (0.98, 0.75, 0.15, 1.0)                 # inside the solver's tolerance
    return (0.95, 0.15, 0.15, 1.0)                     # genuinely through the floor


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
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0]),
                        np.asarray(pos, np.float64), np.eye(3).flatten(),
                        np.array(rgba, np.float32))
    scn.ngeom += 1


class Panel:
    """One trajectory, its own model instance, its own renderer."""

    def __init__(self, npz, mjcf, label, width, height, view, markers, contact=None):
        d = np.load(npz)
        self.qpos = d["qpos"]
        # Optional [T, 4] feet-contact labels, in (L-heel, L-tip, R-heel, R-tip) order.
        # Given, the markers are coloured by the *label* rather than by measured height:
        # green where the label says the sole is planted, grey where it does not. That is
        # the only way to check a label by eye -- a marker coloured by height just restates
        # the height, and the whole failure mode being looked for is a label that says
        # "planted" while the foot is skimming the floor at 1 m/s.
        self.contact = contact
        self.fps = float(d["fps"])
        self.label = label
        self.view = view
        self.markers = markers

        if view == "cam":
            mjcf = with_head_camera(mjcf)
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        if self.model.nq != self.qpos.shape[1]:
            raise SystemExit(f"{os.path.basename(npz)}: model nq={self.model.nq} "
                             f"but qpos has {self.qpos.shape[1]} dims")
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width, max_geom=2000)

        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance, self.cam.elevation, self.cam.azimuth = VIEWS[view]
        # One definition of where the camera is bolted on, shared with aim_head.py, so the
        # view being rendered and the aim being solved for cannot drift apart.
        self.head = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ah.CAM_LINK)
        if view == "cam":
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA,
                                                    CAM_NAME)

        def ids(names):
            out = {}
            for n in names:
                i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                if i >= 0:
                    out[n] = i
            return out

        self.feet = ids(FOOT_CONTACTS)
        self.hands = ids(HAND_CONTACTS)
        self.anchor = self.qpos[0, :3].copy()

    def frame(self, t):
        self.data.qpos[:] = self.qpos[min(t, len(self.qpos) - 1)]
        mujoco.mj_forward(self.model, self.data)

        pts = lambda d: np.array([self.data.xpos[i] for i in d.values()]) if d else None
        feet, hands = pts(self.feet), pts(self.hands)
        if self.view == "cam":
            pass            # body-fixed camera: MuJoCo places it, nothing to update
        elif self.view == "ego":
            q = self.data.qpos
            w, x, y, z = q[3], q[4], q[5], q[6]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.cam.lookat[:] = q[:3]
            self.cam.azimuth = np.degrees(yaw)   # look along the robot's forward
        elif self.view in ("fixed", "top"):
            self.cam.lookat[:] = self.anchor
        elif self.view == "feet" and feet is not None:
            self.cam.lookat[:] = feet.mean(axis=0)
        elif self.view == "hands" and hands is not None:
            self.cam.lookat[:] = hands.mean(axis=0)
        else:
            self.cam.lookat[:] = self.data.qpos[:3]

        self.renderer.update_scene(self.data, camera=self.cam)
        deepest = float(feet[:, 2].min()) if feet is not None else float("nan")
        if self.markers and feet is not None:
            if self.contact is not None:
                lab = self.contact[min(t, len(self.contact) - 1)]
                # FOOT_CONTACTS is (L-heel, L-center, L-tip, R-heel, R-center, R-tip); the
                # labels are per foot end, so the centre marker takes its foot's OR.
                per = [lab[0], max(lab[0], lab[1]), lab[1],
                       lab[2], max(lab[2], lab[3]), lab[3]]
                for p, on in zip(feet, per):
                    add_sphere(self.renderer.scene, p, 0.028 if on else 0.020,
                               (0.1, 0.95, 0.2, 0.95) if on else (0.55, 0.55, 0.58, 0.55))
            else:
                for p in feet:
                    add_sphere(self.renderer.scene, p, 0.022, marker_rgba(p[2]))
        return self.renderer.render(), deepest


def annotate(img, lines, colors):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    f = font(max(13, im.width // 46))
    y = 6
    for text, col in zip(lines, colors):
        if not text:
            continue
        box = dr.textbbox((0, 0), text, font=f)
        dr.rectangle((6, y, 12 + box[2] - box[0], y + box[3] - box[1] + 8), fill=(0, 0, 0, 150))
        dr.text((9, y + 2), text, font=f, fill=col)
        y += box[3] - box[1] + 12
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", required=True)
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--object", required=True, help="object name, picks the scene MJCF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="body", choices=sorted(VIEWS))
    ap.add_argument("--foot-markers", action="store_true")
    ap.add_argument("--contact-npz", action="append", default=None,
                    help="npz holding [T,4] `feet_contact` labels for the matching --npz, "
                         "in the same order. Markers then turn green on the frames the "
                         "label calls planted, which is what makes a wrong label visible.")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=520)
    ap.add_argument("--every", type=int, default=1, help="render every Nth frame")
    ap.add_argument("--robot", default="hu_d04")
    args = ap.parse_args()
    # ASCII only. The bundled font has no CJK glyphs, so a Chinese label renders as a row
    # of tofu boxes and the video arrives unreadable -- which has happened often enough to
    # be worth failing on rather than discovering after the render.
    bad = sorted({c for lab in args.label for c in lab if ord(c) > 127})
    if bad:
        raise SystemExit(
            f"--label must be ASCII; MuJoCo's font cannot draw {''.join(bad)!r} "
            f"and they come out as boxes. Write the label in English.")

    mjcf = os.path.join(
        ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
        args.robot, f"{args.robot}_31dof_w_{args.object}.xml")
    if not os.path.exists(mjcf):
        raise SystemExit(f"no scene model at {mjcf}")

    labels = list(args.label) + [""] * (len(args.npz) - len(args.label))
    cnp = args.contact_npz or []
    if cnp and len(cnp) != len(args.npz):
        raise SystemExit(f"--contact-npz given {len(cnp)} times for {len(args.npz)} --npz")
    contacts = [np.load(c)["feet_contact"] if c and c != "-" else None for c in cnp]
    contacts += [None] * (len(args.npz) - len(contacts))
    panels = [Panel(p, mjcf, lb, args.width, args.height, args.view, args.foot_markers, c)
              for p, lb, c in zip(args.npz, labels, contacts)]
    n = min(len(p.qpos) for p in panels)
    fps = panels[0].fps / args.every

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    # +inf, not 0.0. Seeding at zero and taking a running min makes the reported figure
    # `min(0, actual)`, which is silently correct for penetration and silently blind to
    # its opposite: a clip whose feet never touch the ground reports +0.00 cm, exactly
    # like a clip that lands perfectly. ParaHome segments float 1-3 cm and this line
    # reported them all as 0.00.
    worst = [float("inf")] * len(panels)
    with imageio.get_writer(args.out, fps=fps, macro_block_size=1, quality=6) as w:
        for t in range(0, n, args.every):
            tiles = []
            for i, p in enumerate(panels):
                img, deep = p.frame(t)
                worst[i] = min(worst[i], deep)
                lines = [p.label]
                cols = [(255, 255, 255)]
                if args.foot_markers:
                    lines.append(f"foot z {deep*100:+.1f} cm  (min {worst[i]*100:+.1f})")
                    cols.append(tuple(int(c * 255) for c in marker_rgba(deep)[:3]))
                tiles.append(annotate(img, lines, cols))
            w.append_data(np.hstack(tiles) if len(tiles) > 1 else tiles[0])

    print(f"{len(range(0, n, args.every))} frames @ {fps:g}fps -> {args.out}")
    for p, z in zip(panels, worst):
        print(f"   {p.label or os.path.basename(args.out):24s} deepest foot z {z*100:+.2f} cm")


if __name__ == "__main__":
    main()
