"""Replay a retargeted trajectory in Isaac Sim with no physics at all.

    python scripts/isaac_replay_kin.py --npz <clip> --object largebox --out out.mp4

Why this exists instead of driving an articulation.

The obvious approach -- import the URDF, wrap it in a SingleArticulation, call
set_joint_positions per frame -- renders a physics-perturbed pose, not the reference.
rep.orchestrator.step() advances the simulation, the articulation is free-based, and
measured on largebox the result drifts up to 12.98 deg at the joints and 1052 mm at the
base. Nothing errors; the video just quietly shows a different motion. Turning physics
off does not help either: with the sim stopped the articulation stops writing to USD and
the pose freezes entirely.

So physics is bypassed. MuJoCo computes the pose -- the same engine, the same MJCF, the
same mj_forward that produced every other number in this project -- and each link's USD
transform is written directly. The robot is geometry being posed, not a body being
simulated, which is exactly what a kinematic replay of a reference trajectory is.

That also makes the object free: it is another body in the MJCF, so it comes along
without a separate mesh import or a hand-built pose.
"""

import argparse
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--robot", default="hu_d04")
    args = ap.parse_args()

    import numpy as np

    models = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models")
    mjcf = os.path.join(models, args.robot, f"{args.robot}_31dof_w_{args.object}.xml")
    for p in (args.npz, mjcf):
        if not os.path.exists(p):
            raise SystemExit(f"missing: {p}")

    d = np.load(args.npz)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    fps = float(d["fps"])

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.urdf")
    enable_extension("omni.replicator.core")
    for _ in range(5):
        app.update()

    import mujoco
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, UsdGeom, UsdLux

    mj = mujoco.MjModel.from_xml_path(mjcf)
    md = mujoco.MjData(mj)
    if mj.nq != qpos.shape[1]:
        raise SystemExit(f"mjcf nq={mj.nq} but qpos is {qpos.shape[1]} wide")
    print(f"clip {os.path.basename(args.npz)}  frames {len(qpos)}  nq {mj.nq}", flush=True)

    # The URDF is imported only to get link meshes onto the stage. No World, no
    # articulation wrapper, and the sim is never played, so nothing simulates.
    urdf = os.path.join(models, args.robot, f"{args.robot}_31dof.urdf")
    usd_out = URDFImporter(URDFImporterConfig(
        urdf_path=urdf, merge_fixed_joints=False, fix_base=True,
        collision_from_visuals=False, allow_self_collision=False)).import_urdf()
    add_reference_to_stage(usd_path=usd_out, prim_path="/World/hu_d04")
    stage = omni.usd.get_context().get_stage()

    # Lighting and floor, authored directly. The articulation version got these free from
    # World.add_default_ground_plane(), but World's ground plane comes with the physics
    # scene this file exists to avoid -- and without a light the RTX renderer happily
    # produces sixty entirely black frames and reports success.
    dome = UsdLux.DomeLight.Define(stage, "/World/light_dome")
    dome.CreateIntensityAttr(1200.0)
    key = UsdLux.DistantLight.Define(stage, "/World/light_key")
    key.CreateIntensityAttr(2500.0)
    key.CreateAngleAttr(1.5)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 0.0, 35.0))
    floor = UsdGeom.Mesh.Define(stage, "/World/floor")
    R_ = 12.0
    floor.CreatePointsAttr([Gf.Vec3f(-R_, -R_, 0), Gf.Vec3f(R_, -R_, 0),
                            Gf.Vec3f(R_, R_, 0), Gf.Vec3f(-R_, R_, 0)])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.22, 0.30, 0.38)])

    # Map MuJoCo body name -> its prim, and give each one a translate+orient op to drive.
    body_names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mj.nbody)]
    driven = {}
    for prim in stage.Traverse():
        n = prim.GetName()
        if n in body_names and n not in driven and prim.IsA(UsdGeom.Xformable):
            # MakeMatrixXform rather than AddTranslateOp/AddOrientOp: the importer already
            # authored xform ops on these prims, and ClearXformOpOrder only clears the
            # *order* -- the attributes stay, so adding an op of the same type raises.
            # A single matrix op also takes MuJoCo's xmat directly, with no quaternion
            # round-trip to get wrong.
            UsdGeom.Xformable(prim).MakeMatrixXform()
            driven[n] = prim.GetPath()
    print(f"driving {len(driven)}/{len(body_names)} bodies by name", flush=True)
    if len(driven) < 10:
        raise SystemExit("too few bodies matched -- the import hierarchy is not what we expect")

    # The object mesh comes from the MJCF's own asset, posed by the same loop.
    obj_obj = os.path.join(models, args.object, f"{args.object}.obj")
    obj_body = next((b for b in body_names if b and b.startswith(args.object)), None)
    if obj_body and os.path.exists(obj_obj) and obj_body not in driven:
        import trimesh
        m = trimesh.load(obj_obj, force="mesh")
        mesh = UsdGeom.Mesh.Define(stage, "/World/object")
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in m.vertices.astype("float32").tolist()])
        mesh.CreateFaceVertexIndicesAttr(m.faces.astype("int32").ravel().tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(m.faces))
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.55, 0.25)])
        UsdGeom.Xformable(mesh).MakeMatrixXform()
        driven[obj_body] = mesh.GetPath()
        print(f"object body {obj_body} added", flush=True)

    ids = {n: mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, n) for n in driven}

    xy = qpos[:, :2]
    centre = xy.mean(axis=0)
    extent = float(max(np.ptp(xy, axis=0).max(), 1.2))
    dist = 1.05 * extent + 1.7
    cam = rep.create.camera(
        position=(float(centre[0] + dist * 0.78), float(centre[1] - dist * 0.78),
                  float(dist * 0.40)),
        look_at=(float(centre[0]), float(centre[1]), 0.55))
    rp = rep.create.render_product(cam, (args.width, args.height))
    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=frames_dir, rgb=True)
    writer.attach([rp])

    def usd_matrix(pos, xmat):
        """MuJoCo world pose -> a USD Gf.Matrix4d.

        MuJoCo's xmat is row-major for the column-vector convention (world = R @ local);
        USD composes row-vectors (world = local @ M), so the rotation goes in transposed.
        Getting this backwards mirrors every limb and still looks like a robot.
        """
        r = xmat.reshape(3, 3).T
        return Gf.Matrix4d(
            float(r[0, 0]), float(r[0, 1]), float(r[0, 2]), 0.0,
            float(r[1, 0]), float(r[1, 1]), float(r[1, 2]), 0.0,
            float(r[2, 0]), float(r[2, 1]), float(r[2, 2]), 0.0,
            float(pos[0]), float(pos[1]), float(pos[2]), 1.0)

    # The importer nests link prims along the kinematic chain
    # (base_link/left_hip_pitch_link/left_hip_roll_link/...), so a prim's transform is
    # read relative to its parent. Writing world transforms onto them scatters the robot
    # into separate floating parts -- which renders without complaint. MuJoCo's
    # body_parentid gives the same tree, so the world poses are converted to local here.
    parent_of = {n: body_names[mj.body_parentid[ids[n]]] for n in driven}

    idx = list(range(0, len(qpos), args.every))
    for n, t in enumerate(idx):
        md.qpos[:] = qpos[t]
        mujoco.mj_forward(mj, md)
        world = {name: usd_matrix(md.xpos[ids[name]], md.xmat[ids[name]]) for name in driven}
        for name, path in driven.items():
            # MakeMatrixXform every frame, not a cached op. Replicator reloads the stage on
            # step(), which invalidates held handles and restores the importer's original
            # translate/orient ops -- so GetOrderedXformOps()[0] comes back as a GfVec3f
            # translate and rejects a matrix. MakeMatrixXform clears the order and hands
            # back the transform op regardless of what was there.
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            if not xf:
                continue
            par = parent_of[name]
            local = (world[name] * world[par].GetInverse()) if par in world else world[name]
            xf.MakeMatrixXform().Set(local)
        rep.orchestrator.step(rt_subframes=1)
        if n % 25 == 0:
            print(f"  frame {n}/{len(idx)}", flush=True)

    writer.detach()
    _encode(frames_dir, args.out, fps / max(args.every, 1))   # before app.close(): it exits
    app.close()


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
