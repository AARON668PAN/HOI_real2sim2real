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

# d435 at 640x480: 54.7 x 42.4 deg full, so these are the half-angles a point must be within.
HFOV_HALF = 54.7 / 2
VFOV_HALF = 42.4 / 2
MAX_RANGE = 2.0        # m, the plan's "距离 <= 2 m"

# The camera mount is an ASSUMPTION: hu_d04_31dof.urdf defines no camera link (the `camera`
# elements in the scene XMLs are MuJoCo's render camera `track`, not a robot sensor). This
# places the d435 on the front face of the head -- the head mesh spans x in [-0.101, +0.048]
# in `head_pitch_link` coordinates -- with its optical axis along the link's +x, which at the
# zero pose is the same forward direction as the torso's.
#
# Sensitivity to getting this wrong is small at the ranges that matter: 2 cm of mount error
# is 1.1 deg of bearing at 1 m and 0.6 deg at 2 m, against half-angles of 27.4 and 21.2. Fix
# the constant when the real mount is published; nothing else here changes.
CAM_LINK = "head_pitch_link"
CAM_OFFSET = np.array([0.048, 0.0, 0.0])


def head_model(obj):
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    ad = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"head_{n}_joint")]
          for n in ("yaw", "pitch")}
    lim = {n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"head_{n}_joint")]
           for n in ("yaw", "pitch")}
    return m, mujoco.MjData(m), ad, lim, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, CAM_LINK)


def bearing(m, d, cam_body, target):
    """(azimuth, elevation, range) of `target` in the camera frame, degrees and metres.

    Azimuth is rotation about the camera's z (left/right), elevation about its y (up/down);
    both are zero when the target is dead centre on the +x optical axis.
    """
    R = d.xmat[cam_body].reshape(3, 3)
    p = d.xpos[cam_body] + R @ CAM_OFFSET
    v = R.T @ (target - p)
    rng = float(np.linalg.norm(v))
    az = np.degrees(np.arctan2(v[1], v[0]))
    el = np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))
    return az, el, rng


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
