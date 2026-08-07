"""Point the head camera at the object, as a post-process on two joints.

Why post-process and not a term in the retargeting objective: the head is invisible to that
objective. The interaction mesh maps 15 links (`JOINTS_MAPPINGS[("smplx","hu_d04")]`) and
none of them is the head or the neck, so `head_yaw`/`head_pitch` appear in no residual, no
constraint and no cost. Measured: they sit at exactly 0.000 rad on 99 of 100 sampled clips --
the solver never had a reason to move them.

That makes aiming free rather than a trade-off, and it makes the QP the wrong place to do it.
The head is a 2-DoF leaf chain with no contacts and no mapped links, so rewriting those two
numbers cannot move a foot, a hand or the object -- the same argument `postprocess_ik.py`
makes for the arm, but stronger, because here there is not even a shape-match residual to
disturb. It also means this runs on the 2872 already-solved clips without re-retargeting.

Aiming is a 2-equation, 2-unknown problem, so it is solved by Newton on the measured 2x2
Jacobian d(azimuth, elevation)/d(yaw, pitch) rather than by an optimiser -- three iterations
reach the joint-limit-clamped optimum.

What this canNOT do is the first-frame requirement. Head yaw is limited to +-45 deg, so an
object that starts behind the robot is unreachable by any head pose; that is a SELECTION
criterion, not a constraint, and `--gate` reports it per clip instead of pretending to fix it.

    python scripts/aim_head.py --npz a.npz --object cup --measure-only
    python scripts/aim_head.py --dir data/hu_d04_tasks/t1_inplace_onehand_pnp --write
"""

import argparse
import glob
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
OBJ_Q = 7 + 31

# The real d435 config, from the robot's IsaacLab env (`loco_mani_env_cfg.py`), not guessed.
# Intrinsics rather than a quoted FoV: the image bounds ARE cx/fx and cy/fy, so the test below
# is the projection itself with no half-angle approximation. These work out to 54.21 x 42.00
# deg, slightly narrower than the 54.7 x 42.4 usually quoted for this sensor.
FX = FY = 625.23
CX, CY = 320.0, 240.0
HFOV_HALF = np.degrees(np.arctan(CX / FX))     # 27.11 deg
VFOV_HALF = np.degrees(np.arctan(CY / FY))     # 21.00 deg
MAX_RANGE = 2.0        # m, the plan's "距离 <= 2 m"

# The real mount, `TiledCameraCfg` on prim `head_pitch_link/d435`, convention="ros".
#
# It is not what guessing from the head mesh produced, and the difference matters more than
# the position: the calibration carries a 30 deg DOWNWARD PRE-TILT. Decoded, the optical axis
# sits at (0.866, 0, -0.5) in link coordinates, i.e. 30.00 deg below the link's +x, with no
# lateral bias. Nodding `head_pitch` to its +45 deg limit therefore aims 75 deg down and the
# frame's lower edge reaches 96 deg -- past straight down. A guess of "axis along +x" understates
# how far this robot can see beneath itself by exactly that 30 deg, which is the whole question
# for objects on the floor.
#
#     guessed  (0.085,   0,       0.045)   axis +x
#     actual   (0.07453, 0.04711, 0.11500) axis 30 deg down, 7.0 cm higher, 4.7 cm off centre
#
# ROS convention, so in the CAMERA frame +z is the optical axis, +x is image-right and +y is
# image-DOWN. `CAM_ROT` maps camera-frame vectors into `head_pitch_link`.
CAM_LINK = "head_pitch_link"
CAM_OFFSET = np.array([0.07453, 0.04711, 0.11500])
CAM_QUAT_WXYZ = (0.35355339, -0.61237244, 0.61237244, -0.35355339)


def _cam_rot():
    from scipy.spatial.transform import Rotation as _R
    w, x, y, z = CAM_QUAT_WXYZ
    return _R.from_quat([x, y, z, w]).as_matrix()


CAM_ROT = _cam_rot()


def mujoco_camera_quat():
    """`CAM_ROT` in MuJoCo's camera convention, as wxyz -- for putting a real camera in the XML.

    MuJoCo cameras look along their own -z with +y up; the ROS optical frame looks along +z
    with +y down. So the two frames differ by diag(1, -1, -1), and that is the whole
    conversion. It matters because MuJoCo's FREE camera has no roll -- it is parameterised by
    azimuth and elevation with the world's up vector -- and `azimuth = atan2(fwd_y, fwd_x)`
    degenerates as the axis approaches vertical. With a 30 deg pre-tilt plus a 45 deg nod this
    camera reaches 75 deg down, close enough to that singularity that the rendered view
    visibly flipped part-way through a clip. A body-fixed camera has no such failure mode.
    """
    from scipy.spatial.transform import Rotation as _R
    q = _R.from_matrix(CAM_ROT @ np.diag([1.0, -1.0, -1.0])).as_quat()   # xyzw
    return (q[3], q[0], q[1], q[2])


def head_model(obj):
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    ad = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"head_{n}_joint")]
          for n in ("yaw", "pitch")}
    lim = {n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"head_{n}_joint")]
           for n in ("yaw", "pitch")}
    return m, mujoco.MjData(m), ad, lim, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, CAM_LINK)


def camera_frame(m, d, cam_body):
    """(optical centre, rotation camera->world). Columns are image-right, image-down, axis."""
    R_link = d.xmat[cam_body].reshape(3, 3)
    return d.xpos[cam_body] + R_link @ CAM_OFFSET, R_link @ CAM_ROT


def bearing(m, d, cam_body, target):
    """(azimuth, elevation, range) of `target` in the camera frame, degrees and metres.

    Both are zero on the optical axis. Azimuth is positive to image-right, elevation positive
    UP, which is the opposite sign to the camera's own +y -- worth stating, because the ROS
    convention has +y pointing down and reading `el` as if it were +y would flip every
    verdict about objects on the floor.
    """
    p, R = camera_frame(m, d, cam_body)
    v = R.T @ (target - p)          # camera frame: x right, y down, z forward
    rng = float(np.linalg.norm(v))
    fwd = max(v[2], 1e-9)
    az = np.degrees(np.arctan2(v[0], fwd))
    el = -np.degrees(np.arctan2(v[1], fwd))
    return az, el, rng


def in_image(m, d, cam_body, target, max_range=MAX_RANGE):
    """The projection test itself: is `target` inside the 640x480 frame and close enough?"""
    p, R = camera_frame(m, d, cam_body)
    v = R.T @ (target - p)
    if v[2] <= 0:
        return False
    return (abs(v[0] / v[2]) <= CX / FX and abs(v[1] / v[2]) <= CY / FY
            and np.linalg.norm(v) <= max_range)


def jacobian(m, d, ad, cam_body, qrow, target):
    """d(az, el)/d(yaw, pitch) by central difference -- avoids guessing sign conventions."""
    J = np.zeros((2, 2))
    h = np.radians(2.0)
    for c, n in enumerate(("yaw", "pitch")):
        out = []
        for s in (+1, -1):
            q = qrow.copy()
            q[ad[n]] += s * h
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            az, el, _ = bearing(m, d, cam_body, target)
            out.append(np.array([az, el]))
        J[:, c] = (out[0] - out[1]) / (2 * np.degrees(h))
    return J


def aim(m, d, ad, lim, cam_body, qrow, target, iters=8):
    """-> (yaw, pitch) in rad that centre `target`, clamped to the joint limits.

    Gauss-Newton with the Jacobian RE-EVALUATED every iteration, and the best iterate kept
    rather than the last. A single Jacobian taken at the starting pose is not enough and the
    failure is not subtle: yaw's effect on azimuth depends on pitch, so with the target 70 deg
    below the axis the first linearisation is wildly wrong. Checked against a 1-degree brute
    force grid on four clips, the constant-Jacobian version drove yaw to its +45 limit where
    the optimum was -3 to -24 deg, leaving 9-13 deg of azimuth error that did not need to be
    there. It did not change those clips' verdict -- elevation was 35 deg out either way --
    but it would misjudge any clip sitting near the edge of the cone.
    """
    y = float(qrow[ad["yaw"]])
    p = float(qrow[ad["pitch"]])
    q = qrow.copy()
    best = None
    for _ in range(iters):
        q[ad["yaw"]], q[ad["pitch"]] = y, p
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        az, el, _ = bearing(m, d, cam_body, target)
        # Normalised by the half-angles, so "inside the cone" is one comparison and a wide
        # frame is not traded against a short one.
        cost = max(abs(az) / HFOV_HALF, abs(el) / VFOV_HALF)
        if best is None or cost < best[0]:
            best = (cost, y, p)
        if cost < 1e-3:
            break
        J = jacobian(m, d, ad, cam_body, q, target)
        step = np.linalg.lstsq(J, np.array([-az, -el]), rcond=None)[0]
        dy, dp = np.radians(step)
        y = float(np.clip(y + dy, *lim["yaw"]))
        p = float(np.clip(p + dp, *lim["pitch"]))
    return best[1], best[2]


def process(npz, obj, write=False):
    m, d, ad, lim, cam_body = head_model(obj)
    z = np.load(npz)
    q = z["qpos"].copy()
    if m.nq != q.shape[1]:
        raise SystemExit(f"{os.path.basename(npz)}: nq={m.nq} vs qpos {q.shape[1]}")

    def inside(az, el, rng):
        return abs(az) <= HFOV_HALF and abs(el) <= VFOV_HALF and rng <= MAX_RANGE

    before, after, rngs = [], [], []
    first = {}
    for t in range(len(q)):
        target = q[t, OBJ_Q:OBJ_Q + 3]
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        az0, el0, rng = bearing(m, d, cam_body, target)
        before.append(inside(az0, el0, rng))
        rngs.append(rng)

        y, p = aim(m, d, ad, lim, cam_body, q[t], target)
        q[t, ad["yaw"]], q[t, ad["pitch"]] = y, p
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        az1, el1, r1 = bearing(m, d, cam_body, target)
        after.append(inside(az1, el1, r1))
        if t == 0:
            first = {"az_before": az0, "el_before": el0, "az_after": az1, "el_after": el1,
                     "range_m": rng, "in_fov_after": bool(inside(az1, el1, r1)),
                     "yaw_deg": float(np.degrees(y)), "pitch_deg": float(np.degrees(p))}

    if write:
        out = dict(z)
        out["qpos"] = q
        np.savez(npz, **out)
    return {"file": os.path.basename(npz), "frames": int(len(q)),
            "in_fov_before_pct": round(100 * float(np.mean(before)), 1),
            "in_fov_after_pct": round(100 * float(np.mean(after)), 1),
            "range_med_m": round(float(np.median(rngs)), 2),
            "range_max_m": round(float(np.max(rngs)), 2),
            "first": first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", default=[])
    ap.add_argument("--object")
    ap.add_argument("--dir", help="a data/hu_d04_tasks/<task> directory")
    ap.add_argument("--suffix", default="", help="only files ending <suffix>.npz")
    ap.add_argument("-n", type=int, default=0, help="cap how many files (0 = all)")
    ap.add_argument("--write", action="store_true",
                    help="rewrite head_yaw/head_pitch in place. Without it, measure only.")
    ap.add_argument("--json")
    args = ap.parse_args()

    jobs = []
    if args.npz:
        if not args.object:
            raise SystemExit("--npz needs --object")
        jobs = [(p, args.object) for p in args.npz]
    elif args.dir:
        # Object first from the task manifest, then from the filename. ParaHome stems are
        # `s105_3630_3810` -- sequence and window, no object name anywhere in them -- so
        # filename matching silently found nothing and skipped every t3/t4 ParaHome clip.
        by_stem = {}
        man = os.path.join(ROOT, "data/subsets", os.path.basename(args.dir.rstrip("/")),
                           "manifest.json")
        if os.path.exists(man):
            for corpus, recs in json.load(open(man))["sources"].items():
                for r in recs:
                    s = r["id"].replace("/", "__")
                    if corpus == "parahome":
                        s += "_%d_%d" % tuple(r["window"])
                    by_stem[s] = r["obj"]
        for p in sorted(glob.glob(os.path.join(args.dir, f"*{args.suffix}.npz"))):
            stem = os.path.basename(p)[:-4]
            base = stem[:-len(args.suffix)] if args.suffix and stem.endswith(args.suffix) \
                else stem
            obj = by_stem.get(base)
            if obj is None:
                for x in sorted(glob.glob(f"{PKG}/models/hu_d04/hu_d04_31dof_w_*.xml")):
                    cand = os.path.basename(x)[len("hu_d04_31dof_w_"):-4]
                    if cand in stem and (obj is None or len(cand) > len(obj)):
                        obj = cand
            if obj:
                jobs.append((p, obj))
        if args.n:
            jobs = jobs[:args.n]
    else:
        raise SystemExit("give --npz or --dir")

    rows = []
    print(f"{'file':40s}{'帧':>6s}{'FoV前':>8s}{'FoV后':>8s}{'距离中位':>9s}"
          f"{'首帧后':>8s}{'首帧偏角':>16s}")
    print("-" * 96)
    for p, obj in jobs:
        r = process(p, obj, write=args.write)
        rows.append(r)
        f = r["first"]
        print(f"{r['file'][:39]:40s}{r['frames']:6d}{r['in_fov_before_pct']:7.1f}%"
              f"{r['in_fov_after_pct']:7.1f}%{r['range_med_m']:9.2f}"
              f"{'  是' if f['in_fov_after'] else '  否':>8s}"
              f"   az {f['az_after']:+6.1f} el {f['el_after']:+6.1f}")
    if rows:
        b = np.median([r["in_fov_before_pct"] for r in rows])
        a = np.median([r["in_fov_after_pct"] for r in rows])
        g = 100 * np.mean([r["first"]["in_fov_after"] for r in rows])
        print(f"\n  {len(rows)} 条中位: FoV 内帧 {b:.1f}% -> {a:.1f}%   "
              f"首帧过闸 {g:.0f}%   距离中位 {np.median([r['range_med_m'] for r in rows]):.2f} m")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
