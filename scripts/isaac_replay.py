"""Replay a retargeted trajectory in Isaac Sim, headless, and write an mp4.

    python scripts/isaac_replay.py --npz data/hu_d04_retargeted/largebox/x_original.npz \
        --out /root/isaac_out/largebox.mp4 --every 2

Kinematic replay, exactly like the MuJoCo renderer: joint angles are written straight
onto the articulation and nothing is simulated. The retargeting output *is* the reference
motion, so stepping physics would only let the robot fall away from it.

Two things this file exists to get right:

Joint order. `qpos` is in MuJoCo order; the URDF lists the same 31 joints in a different
one (MuJoCo puts head yaw/pitch right after the waist, the URDF puts them last), and
Isaac Sim's articulation has a third order of its own. Every mapping here is built by
*name*, and a missing name is a hard failure. Indexing positionally would silently feed
the arms the head's angles -- the same trap already documented in coarsenet/fk.py.

Base layout. Our npz uses MuJoCo's freejoint convention [x, y, z, qw, qx, qy, qz].
Isaac's set_world_pose takes (position, orientation) with orientation scalar-first, so
the halves map across directly -- but the published OmniRetarget files store the reverse
and would put the pelvis underground. Anything read here comes from our own retargeting,
which is always MuJoCo-ordered.
"""

import argparse
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def robot_spec():
    """coarsenet/robots.py without dragging in the manip package -- it only imports os.

    The Isaac Sim env is Python 3.12 and has none of the training stack, so importing
    `manip.coarsenet.robots` the normal way is not an option. Loading the file directly
    keeps one definition of the joint list instead of a copy that drifts.
    """
    p = os.path.join(ROOT, "coarsenet", "robots.py")
    spec = importlib.util.spec_from_file_location("_r2sr_robots", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SPEC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True, help="mp4 path")
    ap.add_argument("--every", type=int, default=1, help="render every Nth frame")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=float, default=0.0, help="0 = take from the npz")
    ap.add_argument("--frames", type=int, default=0, help="0 = all")
    ap.add_argument("--urdf", default=None)
    ap.add_argument("--object", default=None,
                    help="object name, e.g. largebox; adds its mesh driven by the "
                         "trailing 7 dims of qpos")
    args = ap.parse_args()

    import numpy as np

    spec = robot_spec()
    urdf = args.urdf or os.path.join(
        ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
        spec["model_dir"], spec["urdf"])
    if not os.path.exists(urdf):
        raise SystemExit(f"urdf not found: {urdf}")

    d = np.load(args.npz)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    fps = args.fps or float(d["fps"])
    joint_names = list(spec["joint_names"])
    nj = len(joint_names)
    if qpos.shape[1] < 7 + nj:
        raise SystemExit(f"qpos has {qpos.shape[1]} dims, need at least {7 + nj}")
    if args.frames:
        qpos = qpos[: args.frames]
    print(f"clip {os.path.basename(args.npz)}  frames {len(qpos)}  fps {fps}  joints {nj}",
          flush=True)

    # -- Isaac Sim comes up before any omni/isaacsim.core import can work ---------
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.urdf")
    enable_extension("omni.replicator.core")
    for _ in range(5):
        app.update()

    import omni.replicator.core as rep
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # fix_base=False: the pelvis pose comes from qpos every frame, so the root has to be
    # free. With a fixed base the robot would play the motion while glued to the origin.
    cfg = URDFImporterConfig(
        urdf_path=urdf,
        merge_fixed_joints=False,
        fix_base=False,
        collision_from_visuals=False,
        allow_self_collision=False,
    )
    # import_urdf() converts and writes a .usda next to the URDF; it returns that *file*
    # path, not a prim path on the stage. Referencing it in is the missing step -- without
    # it SingleArticulation is handed a filesystem path and reports "prim path expression
    # is invalid", which reads like a naming bug rather than a missing stage operation.
    from isaacsim.core.utils.stage import add_reference_to_stage
    usd_out = URDFImporter(cfg).import_urdf()
    if not (isinstance(usd_out, str) and os.path.exists(usd_out)):
        raise SystemExit(f"import_urdf did not return a usable usd path: {usd_out!r}")
    prim_path = "/World/hu_d04"
    add_reference_to_stage(usd_path=usd_out, prim_path=prim_path)
    print(f"imported {os.path.basename(usd_out)} -> {prim_path}", flush=True)

    robot = SingleArticulation(prim_path=prim_path, name="hu_d04")
    world.scene.add(robot)
    world.reset()

    # -- name -> articulation dof index, never positional -------------------------
    dof_names = list(robot.dof_names)
    missing = [n for n in joint_names if n not in dof_names]
    if missing:
        raise SystemExit(f"joints missing from the articulation: {missing}\n"
                         f"  articulation has: {dof_names}")
    qpos_to_dof = np.array([dof_names.index(n) for n in joint_names], dtype=np.int64)
    print(f"dof map built: {len(dof_names)} dofs, "
          f"{'identity' if list(qpos_to_dof) == list(range(nj)) else 'PERMUTED'}", flush=True)

    # -- the object, if this clip has one -----------------------------------------
    # qpos is [base 7 | joints nj | object 7]. Anything past the joints is the object's
    # free pose, in the same MuJoCo layout as the base.
    obj_prim = None
    obj_slice = 7 + nj
    if qpos.shape[1] >= obj_slice + 7 and args.object:
        obj_mesh = os.path.join(
            ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
            args.object, f"{args.object}.obj")
        if os.path.exists(obj_mesh):
            obj_prim = _add_obj_mesh(obj_mesh, "/World/object")
            print(f"object {args.object} loaded from {os.path.basename(obj_mesh)}", flush=True)
        else:
            print(f"object mesh not found, robot only: {obj_mesh}", flush=True)

    # -- camera framed on the whole motion, so nothing walks out of shot ----------
    # Sized from the trajectory's own extent rather than a fixed distance: a clip that
    # crosses four metres and one that stays put need very different framing, and a
    # constant offset makes the second one a speck.
    # Frame everything that moves, not just the pelvis. Aiming at a fixed 0.85 m put the
    # object -- which spends the interesting part of these clips on the floor -- against
    # the bottom edge. Including its track in the centroid keeps both in shot.
    tracks = [qpos[:, :2]]
    if obj_prim is not None:
        tracks.append(qpos[:, obj_slice:obj_slice + 2])
    pts = np.vstack(tracks)
    centre = pts.mean(axis=0)
    extent = float(max(np.ptp(pts, axis=0).max(), 1.2))     # at least robot-sized
    d = 1.05 * extent + 1.7
    aim_z = 0.55 if obj_prim is not None else 0.85
    cam = rep.create.camera(
        position=(float(centre[0] + d * 0.78), float(centre[1] - d * 0.78), float(d * 0.40)),
        look_at=(float(centre[0]), float(centre[1]), aim_z))
    rp = rep.create.render_product(cam, (args.width, args.height))
    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=frames_dir, rgb=True)
    writer.attach([rp])

    # Fidelity self-check. rep.orchestrator.step() advances physics, so the pose that
    # actually gets rendered is not necessarily the pose that was set -- the articulation
    # is free-based and a step lets gravity and contacts move it. Measured on largebox,
    # the base drifted up to 837 mm in a single step. Reading the state back after the
    # step is the only way to know whether the frame on disk shows the reference motion
    # or a physics-perturbed version of it, so it is reported rather than assumed.
    idx = list(range(0, len(qpos), args.every))
    worst_joint_deg, worst_base_mm = 0.0, 0.0
    for n, t in enumerate(idx):
        q = qpos[t]
        want = _to_dof(q[7:7 + nj], qpos_to_dof, len(dof_names))
        robot.set_world_pose(position=q[0:3], orientation=q[3:7])   # both scalar-first
        robot.set_joint_positions(want)
        if obj_prim is not None:
            _set_prim_pose(obj_prim, q[obj_slice:obj_slice + 3], q[obj_slice + 3:obj_slice + 7])
        rep.orchestrator.step(rt_subframes=1)

        got = np.asarray(robot.get_joint_positions())
        base, _ = robot.get_world_pose()
        worst_joint_deg = max(worst_joint_deg,
                              float(np.abs(got - want).max()) * 180.0 / np.pi)
        worst_base_mm = max(worst_base_mm,
                            float(np.linalg.norm(np.asarray(base) - q[0:3])) * 1000.0)
        if n % 25 == 0:
            print(f"  frame {n}/{len(idx)}", flush=True)
    print(f"fidelity: joints <= {worst_joint_deg:.3f} deg, "
          f"base <= {worst_base_mm:.1f} mm off the reference", flush=True)

    # No wait_until_complete() here. That call waits on the orchestrator's *async* run
    # loop, which never starts when frames are driven synchronously with step() -- it
    # blocks forever after the last frame is already on disk. step() returning is itself
    # the completion signal for this style of capture.
    writer.detach()

    # Encode before app.close(). Kit tears the process down inside close(), so anything
    # after it simply does not run -- which is why the first attempt left 60 PNGs and no
    # mp4, and why isaac_smoke.py never printed its final line.
    _encode(frames_dir, args.out, fps / max(args.every, 1))
    app.close()


def _add_obj_mesh(obj_path, prim_path):
    """OBJ -> a UsdGeom.Mesh prim, built directly from the triangles.

    omni.kit.asset_converter exists and would also work, but it is an async task queue:
    the conversion has to be pumped and awaited, and a failure surfaces as a status code
    rather than an exception. trimesh is already in this env and gives the vertices and
    faces synchronously, so the mesh is either there or the call raises.
    """
    import trimesh
    from pxr import Gf, UsdGeom
    import omni.usd

    m = trimesh.load(obj_path, force="mesh")
    stage = omni.usd.get_context().get_stage()
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    # .tolist() first: Boost.Python will not accept numpy scalars, and Gf.Vec3f(*row) on
    # a numpy row raises ArgumentError rather than converting.
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in m.vertices.astype("float32").tolist()])
    mesh.CreateFaceVertexIndicesAttr(m.faces.astype("int32").ravel().tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(m.faces))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.55, 0.25)])
    UsdGeom.Xformable(mesh).AddTranslateOp()
    UsdGeom.Xformable(mesh).AddOrientOp()
    return mesh


def _set_prim_pose(mesh, pos, quat_wxyz):
    """Object pose for one frame. quat is scalar-first, as everywhere else here."""
    from pxr import Gf, UsdGeom

    ops = {op.GetOpName().split(":")[-1]: op for op in UsdGeom.Xformable(mesh).GetOrderedXformOps()}
    ops["translate"].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    ops["orient"].Set(Gf.Quatf(float(quat_wxyz[0]),
                               Gf.Vec3f(float(quat_wxyz[1]), float(quat_wxyz[2]),
                                        float(quat_wxyz[3]))))


def _to_dof(values, qpos_to_dof, ndof):
    """qpos-ordered angles -> articulation-ordered vector, by the name-built map."""
    import numpy as np
    out = np.zeros(ndof, dtype=np.float64)
    out[qpos_to_dof] = values
    return out


def _encode(frames_dir, out, fps):
    """PNG sequence -> mp4. imageio-ffmpeg ships its own binary; this box has no ffmpeg."""
    import glob

    import imageio.v2 as imageio
    pngs = sorted(glob.glob(os.path.join(frames_dir, "**", "*.png"), recursive=True))
    if not pngs:
        raise SystemExit(f"no frames written under {frames_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with imageio.get_writer(out, fps=max(fps, 1.0), macro_block_size=None) as w:
        for p in pngs:
            w.append_data(imageio.imread(p))
    print(f"wrote {out}  ({len(pngs)} frames, {os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
