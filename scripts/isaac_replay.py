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

    # -- camera framed on the motion, so the robot does not walk out of shot ------
    mid = qpos[len(qpos) // 2, :3]
    cam = rep.create.camera(position=(mid[0] + 3.2, mid[1] - 3.2, mid[2] + 1.9),
                            look_at=(float(mid[0]), float(mid[1]), 0.9))
    rp = rep.create.render_product(cam, (args.width, args.height))
    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=frames_dir, rgb=True)
    writer.attach([rp])

    idx = range(0, len(qpos), args.every)
    for n, t in enumerate(idx):
        q = qpos[t]
        robot.set_world_pose(position=q[0:3], orientation=q[3:7])   # both scalar-first
        robot.set_joint_positions(_to_dof(q[7:7 + nj], qpos_to_dof, len(dof_names)))
        rep.orchestrator.step(rt_subframes=1)
        if n % 25 == 0:
            print(f"  frame {n}/{len(list(idx))}", flush=True)

    rep.orchestrator.wait_until_complete()
    writer.detach()
    app.close()

    _encode(frames_dir, args.out, fps / max(args.every, 1))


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
