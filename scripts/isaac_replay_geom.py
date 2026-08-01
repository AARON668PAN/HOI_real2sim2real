"""Render a retargeted trajectory in Isaac Sim as pure geometry -- no physics anywhere.

    python scripts/isaac_replay_geom.py --npz <clip> --object largebox --out out.mp4

Three attempts got here, and the first two failed the same way for the same reason.

1. Drive an Isaac articulation with set_joint_positions. rep.orchestrator.step() advances
   physics and the base is free, so the rendered pose drifted 12.98 deg / 1052 mm from
   the reference. Looked completely normal.
2. Skip the articulation, write each link's USD transform from MuJoCo. Correct under
   app.update() -- 0.00 mm down the whole leg chain -- and wrong under
   rep.orchestrator.step(), up to 383 mm at the ankles. Removing World was not enough:
   the URDF importer stamps PhysicsArticulationRootAPI and RigidBodyAPI onto the prims,
   so physics still runs during the capture step and overwrites what was written.

So the URDF import is gone too. Geometry comes from MuJoCo's own compiled meshes and is
posed with MuJoCo's own geom_xpos/geom_xmat -- the renderer draws exactly the arrays
MuJoCo evaluated, and there is no schema on the stage for anything to simulate.

Two properties fall out of this that are worth keeping:

  * The hierarchy is flat. Every mesh prim sits directly under /World/robot, so its local
    transform *is* its world transform. The parent-relative composition that scattered
    the robot into floating parts has nothing left to get wrong.
  * The object needs no special case. It is a geom like any other, so it is posed by the
    same loop rather than by hand-built code that can disagree with the robot's.
"""

import argparse
import glob
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--robot", default="hu_d04")
    ap.add_argument("--env", default=None,
                    help="an environment USD to place the motion in, e.g. "
                         "Isaac/Environments/Simple_Room/simple_room.usd (relative to the "
                         "Isaac asset root) or an absolute path/URL. Suppresses the plain "
                         "floor and dims the fill light, since a room brings its own.")
    ap.add_argument("--env-place", default="0,0.4,0", metavar="X,Y,YAW",
                    help="where to put the motion inside the environment: its XY centroid "
                         "is moved to (X, Y) and rotated YAW degrees about that point. "
                         "Retargeted clips carry the coordinates of wherever the human "
                         "happened to stand, which has nothing to do with the room, so "
                         "without this a clip lands in a wall as easily as on the floor.")
    ap.add_argument("--room-bounds", default="-4.2,4.2,-3.1,4.5", metavar="X0,X1,Y0,Y1",
                    help="free floor of the environment, used only to warn when the placed "
                         "motion leaves it. Nothing collides -- the room is scenery, MuJoCo "
                         "never sees it -- so walking through a wall is silent otherwise.")
    ap.add_argument("--env-timeout", type=float, default=300.0,
                    help="seconds to wait for environment assets to stream in")
    ap.add_argument("--zoom", type=float, default=1.0,
                    help=">1 pulls the camera back; the default frames the whole motion")
    ap.add_argument("--verify", action="store_true",
                    help="after each frame, compare the composed USD transform against "
                         "the MuJoCo geom it came from and report the worst")
    ap.add_argument("--report", default=None,
                    help="write the verification result as json, keyed by object. "
                         "Merged into an existing file so a batch accumulates one report. "
                         "Implies --verify -- an acceptance page should never be fed "
                         "numbers scraped out of a log.")
    args = ap.parse_args()
    if args.report:
        args.verify = True

    import numpy as np

    models = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models")
    mjcf = os.path.join(models, args.robot, f"{args.robot}_31dof_w_{args.object}.xml")
    for p in (args.npz, mjcf):
        if not os.path.exists(p):
            raise SystemExit(f"missing: {p}")

    d = np.load(args.npz)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    fps = float(d["fps"])

    if args.env and args.env_place:
        qpos = _place(qpos, args.env_place, np)
        lo_x, hi_x, lo_y, hi_y = (float(v) for v in args.room_bounds.split(","))
        pts = np.vstack([qpos[:, :2], qpos[:, -7:-5]])
        out_of = ((pts[:, 0] < lo_x) | (pts[:, 0] > hi_x) |
                  (pts[:, 1] < lo_y) | (pts[:, 1] > hi_y))
        if out_of.any():
            print(f"WARNING: {out_of.sum()} of {len(pts)} sampled points fall outside the "
                  f"free floor {args.room_bounds} -- the motion will pass through scenery. "
                  f"Adjust --env-place.", flush=True)
        else:
            print(f"placed inside the room: x[{pts[:, 0].min():.2f},{pts[:, 0].max():.2f}] "
                  f"y[{pts[:, 1].min():.2f},{pts[:, 1].max():.2f}]", flush=True)

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("omni.replicator.core")
    for _ in range(5):
        app.update()

    import mujoco
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    mj = mujoco.MjModel.from_xml_path(mjcf)
    md = mujoco.MjData(mj)
    if mj.nq != qpos.shape[1]:
        raise SystemExit(f"mjcf nq={mj.nq} but qpos is {qpos.shape[1]} wide")
    print(f"clip {os.path.basename(args.npz)}  frames {len(qpos)}  nq {mj.nq}", flush=True)

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/robot")

    # Meshes straight out of the compiled model. mesh_vert/mesh_face are exactly what
    # MuJoCo renders, so the geometry on screen cannot disagree with the geometry the
    # metrics were computed on.
    obj_geoms, made = [], 0
    for g in range(mj.ngeom):
        if mj.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        m = mj.geom_dataid[g]
        va, vn = mj.mesh_vertadr[m], mj.mesh_vertnum[m]
        fa, fn = mj.mesh_faceadr[m], mj.mesh_facenum[m]
        verts = mj.mesh_vert[va:va + vn].reshape(-1, 3)
        faces = mj.mesh_face[fa:fa + fn].reshape(-1, 3)
        body = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, mj.geom_bodyid[g]) or f"b{g}"
        prim_path = Sdf.Path(f"/World/robot/g{g}_{body}".replace("-", "_"))
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in verts.astype("float32").tolist()])
        mesh.CreateFaceVertexIndicesAttr(faces.astype("int32").ravel().tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        is_obj = body.startswith(args.object)
        mesh.CreateDisplayColorAttr(
            [Gf.Vec3f(0.85, 0.60, 0.28) if is_obj else Gf.Vec3f(0.82, 0.83, 0.85)])
        UsdGeom.Xformable(mesh).MakeMatrixXform()
        obj_geoms.append((g, prim_path))
        made += 1
    print(f"built {made} mesh geoms from the compiled model", flush=True)
    if made < 20:
        raise SystemExit("too few mesh geoms -- the MJCF is not what we expect")

    env_ref = None
    if args.env:
        from isaacsim.core.utils.stage import add_reference_to_stage
        env_ref = args.env
        if not (env_ref.startswith("/") or "://" in env_ref):
            from isaacsim.storage.native import get_assets_root_path
            base = get_assets_root_path()
            if not base:
                raise SystemExit("no Isaac asset root -- pass --env as an absolute path")
            env_ref = f"{base}/{args.env}"
        print(f"env: {env_ref}", flush=True)
        add_reference_to_stage(usd_path=env_ref, prim_path="/World/env")
        # Wait on the loader, not on a guessed number of ticks. Environment assets stream
        # in from NVIDIA's S3 over a ~3 Mbps link here, and a fixed 60 updates was enough
        # only once the cache was warm: in a five-clip batch the first two rendered
        # entirely black frames -- 53 frames in an 8 KB file -- while the later three were
        # fine. Nothing reported an error, and the clips were the right length.
        from isaacsim.core.utils.stage import is_stage_loading
        t_wait = time.time()
        while is_stage_loading() and time.time() - t_wait < args.env_timeout:
            app.update()
        for _ in range(20):          # a few more for texture/material resolution
            app.update()
        print(f"env loaded in {time.time() - t_wait:.1f}s"
              + (" (TIMED OUT -- frames may be incomplete)"
                 if is_stage_loading() else ""), flush=True)

    # A room brings its own floor and lighting. Adding ours on top double-lights the scene
    # and leaves a grey plane z-fighting with the room's floor at exactly z=0.
    if not args.env:
        floor = UsdGeom.Mesh.Define(stage, "/World/floor")
        E = 15.0
        floor.CreatePointsAttr([Gf.Vec3f(-E, -E, 0), Gf.Vec3f(E, -E, 0),
                                Gf.Vec3f(E, E, 0), Gf.Vec3f(-E, E, 0)])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.36, 0.42)])
    dome = UsdLux.DomeLight.Define(stage, "/World/light_dome")
    dome.CreateIntensityAttr(300.0 if args.env else 900.0)
    key = UsdLux.DistantLight.Define(stage, "/World/light_key")
    key.CreateIntensityAttr(900.0 if args.env else 3000.0)
    key.CreateAngleAttr(2.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 40.0))

    # Follow camera, at a fixed offset from the subject rather than a fixed point sized to
    # the whole trajectory. A static camera cannot serve both kinds of clip here: framed
    # for one that crosses four metres it makes a stationary clip a speck in the corner,
    # and framed for the stationary one the moving robot leaves shot. Distance is set by
    # the subject's own height, so every clip gets the same apparent size.
    #
    # The target is the midpoint of the pelvis and the object, so both stay in frame even
    # when the object is on the floor and the robot is upright.
    SUBJECT_H = 1.7                       # HU_D04 standing height, metres
    dist = 3.6 * args.zoom                # ~2x subject height reads as a full-body shot
    OFF = np.array([dist * 0.70, -dist * 0.70, dist * 0.42])
    # The object's free joint occupies the last 7 of qpos, so its position starts here.
    obj_slice = mj.nq - 7

    def look_target(q):
        """Midpoint of pelvis and object, at chest height.

        Aiming at the pelvis alone drops the object out of shot whenever it is on the
        floor; aiming at ground level crops the head. The midpoint keeps both.
        """
        p = 0.5 * (q[:3] + q[obj_slice:obj_slice + 3]) if obj_slice >= 7 else q[:3].copy()
        return np.array([p[0], p[1], 0.5 * SUBJECT_H])

    def look_at(eye, target):
        """World matrix for a USD camera at `eye` looking at `target`.

        USD cameras look down their local -Z with +Y up, and the matrix is row-vector, so
        the basis vectors go in as rows.
        """
        f = target - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return Gf.Matrix4d(
            float(r[0]), float(r[1]), float(r[2]), 0.0,
            float(u[0]), float(u[1]), float(u[2]), 0.0,
            float(-f[0]), float(-f[1]), float(-f[2]), 0.0,
            float(eye[0]), float(eye[1]), float(eye[2]), 1.0)

    cam_path = "/World/camera"
    ucam = UsdGeom.Camera.Define(stage, cam_path)
    # USD's default camera is a 50 mm lens on a 20.955 mm aperture -- about 23 degrees
    # horizontally, which is a telephoto. At the follow distance that frames roughly 1.5 m
    # of width and cuts the robot off. 24 mm gives ~47 degrees, so ~3.1 m is visible.
    ucam.CreateFocalLengthAttr(24.0)
    ucam.CreateHorizontalApertureAttr(20.955)
    ucam.CreateVerticalApertureAttr(20.955 * args.height / args.width)
    ucam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    UsdGeom.Xformable(stage.GetPrimAtPath(cam_path)).MakeMatrixXform()
    rp = rep.create.render_product(cam_path, (args.width, args.height))
    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=frames_dir, rgb=True)
    writer.attach([rp])

    idx = list(range(0, len(qpos), args.every))
    worst = 0.0
    for n, t in enumerate(idx):
        md.qpos[:] = qpos[t]
        mujoco.mj_forward(mj, md)
        tgt = look_target(qpos[t])
        eye = tgt + OFF
        if args.env:
            # Keep the camera inside the room. Outside it the lens points at the back of a
            # wall, which renders as a fully black frame with no error anywhere -- --zoom
            # 1.6 put it at y=-3.63 against a wall at y=-3.4 and produced a 53-frame clip
            # that encoded to 4 KB because every frame was identical black.
            lo_x, hi_x, lo_y, hi_y = (float(v) for v in args.room_bounds.split(","))
            eye = np.array([min(max(eye[0], lo_x + 0.3), hi_x - 0.3),
                            min(max(eye[1], lo_y + 0.3), hi_y - 0.3),
                            min(eye[2], 2.6)])
        UsdGeom.Xformable(stage.GetPrimAtPath(cam_path)).MakeMatrixXform().Set(
            look_at(eye, tgt))
        for g, path in obj_geoms:
            p = md.geom_xpos[g]
            # MuJoCo's xmat is row-major for column-vectors (world = R @ local); USD
            # composes row-vectors (world = local @ M), so the rotation goes in transposed.
            r = md.geom_xmat[g].reshape(3, 3).T
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(Gf.Matrix4d(
                float(r[0, 0]), float(r[0, 1]), float(r[0, 2]), 0.0,
                float(r[1, 0]), float(r[1, 1]), float(r[1, 2]), 0.0,
                float(r[2, 0]), float(r[2, 1]), float(r[2, 2]), 0.0,
                float(p[0]), float(p[1]), float(p[2]), 1.0))
        rep.orchestrator.step(rt_subframes=1)
        if args.verify:
            cache = UsdGeom.XformCache()
            for g, path in obj_geoms:
                m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
                got = np.array([m[3][0], m[3][1], m[3][2]])
                worst = max(worst, float(np.linalg.norm(got - md.geom_xpos[g])) * 1000.0)
        if n % 25 == 0:
            print(f"  frame {n}/{len(idx)}", flush=True)

    if args.verify:
        # Read back *after* the capture step, because that is the only state that proves
        # what was drawn. Checking before it is what let two earlier versions ship wrong.
        print(f"verify: worst geom offset {worst:.4f} mm across {len(idx)} rendered frames",
              flush=True)
    writer.detach()

    if args.report:
        import json
        prev = {}
        if os.path.exists(args.report):
            try:
                prev = json.load(open(args.report))
            except (OSError, ValueError):
                prev = {}
        prev.setdefault("per_object", {})[args.object] = {
            "usd_vs_mujoco_max_mm": round(worst, 6),
            "geoms_built": float(made),
            "frames_written": float(len(idx)),
            "frames_total": int(len(qpos)),
            "clip": os.path.basename(args.npz),
        }
        with open(args.report, "w") as f:
            json.dump(prev, f, indent=2)
        print(f"report -> {args.report}", flush=True)
    _encode(frames_dir, args.out, fps / max(args.every, 1))   # before close(): it exits
    app.close()


def _place(qpos, spec, np):
    """Move a clip's XY centroid to (x, y) and yaw it, base and object together.

    Applied to qpos before mj_forward rather than to the rendered prims, so MuJoCo's own
    forward kinematics produces the placed poses and the verification still compares like
    with like. Doing it on the USD side instead would move the geometry out from under
    the numbers that certify it.
    """
    x, y, yaw = (float(v) for v in spec.split(","))
    c = np.deg2rad(yaw)
    Rz = np.array([[np.cos(c), -np.sin(c), 0.0],
                   [np.sin(c), np.cos(c), 0.0],
                   [0.0, 0.0, 1.0]])
    qz = np.array([np.cos(c / 2), 0.0, 0.0, np.sin(c / 2)])      # scalar-first, about +Z

    def qmul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                         w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                         w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    out = qpos.copy()
    centre = np.array([qpos[:, 0].mean(), qpos[:, 1].mean(), 0.0])
    target = np.array([x, y, 0.0])
    for lo in (0, qpos.shape[1] - 7):          # base pose, then the object's
        out[:, lo:lo + 3] = (qpos[:, lo:lo + 3] - centre) @ Rz.T + target
        for i in range(len(out)):
            out[i, lo + 3:lo + 7] = qmul(qz, qpos[i, lo + 3:lo + 7])
    return out


def _encode(frames_dir, out, fps):
    import imageio.v2 as imageio
    pngs = sorted(glob.glob(os.path.join(frames_dir, "**", "*.png"), recursive=True))
    if not pngs:
        raise SystemExit(f"no frames under {frames_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with imageio.get_writer(out, fps=max(fps, 1.0), macro_block_size=None) as w:
        for p in pngs:
            w.append_data(imageio.imread(p))
    print(f"wrote {out}  ({len(pngs)} frames, {os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
