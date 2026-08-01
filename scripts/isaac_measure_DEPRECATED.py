"""Superseded -- the check now lives inside the renderer.

isaac_replay_geom.py --verify reads the composed USD transform back *after* the capture
step and reports the worst offset from the MuJoCo geom it came from. That is the only
placement that proves anything: this file measured under app.update() while the renderer
ran under rep.orchestrator.step(), reported 0.0000 mm, and the videos it blessed were
wrong by up to 383 mm at the ankles. Two different code paths, one of them measured.

Kept only as a record of that mistake. Do not add checks here -- put them where the
frames are actually produced.
"""

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJECTS = ["largebox", "tripod", "floorlamp", "woodchair", "suitcase"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--render-dir", default="/root/isaac_out")
    ap.add_argument("--robot", default="hu_d04")
    args = ap.parse_args()

    import numpy as np

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.urdf")
    for _ in range(5):
        app.update()

    import mujoco
    import omni.usd
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, UsdGeom

    models = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models")
    usd_out = URDFImporter(URDFImporterConfig(
        urdf_path=os.path.join(models, args.robot, f"{args.robot}_31dof.urdf"),
        merge_fixed_joints=False, fix_base=True,
        collision_from_visuals=False, allow_self_collision=False)).import_urdf()
    add_reference_to_stage(usd_path=usd_out, prim_path="/World/hu_d04")
    stage = omni.usd.get_context().get_stage()

    def usd_matrix(pos, xmat):
        r = xmat.reshape(3, 3).T
        return Gf.Matrix4d(
            float(r[0, 0]), float(r[0, 1]), float(r[0, 2]), 0.0,
            float(r[1, 0]), float(r[1, 1]), float(r[1, 2]), 0.0,
            float(r[2, 0]), float(r[2, 1]), float(r[2, 2]), 0.0,
            float(pos[0]), float(pos[1]), float(pos[2]), 1.0)

    out = {"per_object": {}, "mujoco_in_isaac_env": mujoco.__version__}
    for obj in OBJECTS:
        clips = sorted(glob.glob(os.path.join(ROOT, "data/hu_d04_retargeted", obj,
                                              "*_original.npz")))
        if not clips:
            continue
        qpos = np.asarray(np.load(clips[0])["qpos"], dtype=np.float64)
        mj = mujoco.MjModel.from_xml_path(
            os.path.join(models, args.robot, f"{args.robot}_31dof_w_{obj}.xml"))
        md = mujoco.MjData(mj)
        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mj.nbody)]

        driven = {}
        for prim in stage.Traverse():
            n = prim.GetName()
            if n in names and n not in driven and prim.IsA(UsdGeom.Xformable):
                driven[n] = prim.GetPath()
        ids = {n: mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, n) for n in driven}
        parent_of = {n: names[mj.body_parentid[ids[n]]] for n in driven}

        idx = np.linspace(0, len(qpos) - 1, min(args.frames, len(qpos))).astype(int)
        worst, worst_at, n_cmp = 0.0, "", 0
        for t in idx:
            md.qpos[:] = qpos[t]
            mujoco.mj_forward(mj, md)
            world = {n: usd_matrix(md.xpos[ids[n]], md.xmat[ids[n]]) for n in driven}
            for n, path in driven.items():
                p = parent_of[n]
                local = (world[n] * world[p].GetInverse()) if p in world else world[n]
                UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(local)
            app.update()
            cache = UsdGeom.XformCache()
            for n, path in driven.items():
                m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
                got = np.array([m[3][0], m[3][1], m[3][2]])
                e = float(np.linalg.norm(got - md.xpos[ids[n]])) * 1000.0
                n_cmp += 1
                if e > worst:
                    worst, worst_at = e, f"{n}@{t}"

        frames = len(glob.glob(os.path.join(args.render_dir, f"kin_{obj}_frames", "**", "*.png"),
                               recursive=True))
        out["per_object"][obj] = {
            "usd_vs_mujoco_max_mm": round(worst, 6),
            "bodies_driven": float(len(driven)),
            "frames_written": float(frames),
            "comparisons": n_cmp,
            "worst_at": worst_at,
            "clip": os.path.basename(clips[0]),
        }
        print(f"  {obj:11s} max {worst:.6f} mm  bodies {len(driven)}  frames {frames}", flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out, flush=True)
    app.close()


if __name__ == "__main__":
    main()
